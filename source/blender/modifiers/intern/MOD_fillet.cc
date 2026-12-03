/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup modifiers
 *
 * Fillet: adds a rolling ball fillet in the corner where the object meets a target object, so the
 * two can be joined with a Boolean union without a sharp crease.
 *
 * The fillet is the material that a ball of the given radius can't reach when it rolls along both
 * objects (the morphological closing of their union). It is computed on a sparse voxel grid along
 * the line where the objects meet:
 * - `a` and `b` are the signed distances to the object and the target.
 * - Ball centers are the points at least `radius` away from both: `E = {min(a, b) >= radius}`.
 * - A point is filled when it is farther than `radius` from every ball center.
 *
 * The fillet solid only contains points within `2 * radius` of both surfaces. It reaches into both
 * objects and, where it isn't visible, stays a small margin below their surfaces, so Boolean
 * operations never meet coincident surfaces. It is then merged into the object's mesh.
 *
 * Only voxels near both surfaces are evaluated: the fillet is near both, and the ball centers that
 * decide whether a point is filled are within `radius` of it, so leaving out ball centers farther
 * away doesn't change the result.
 */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <variant>

#include <fmt/format.h>
#include <xxhash.h>

#include "MEM_guardedalloc.h"

#include "BLI_array.hh"
#include "BLI_bounds.hh"
#include "BLI_kdopbvh.hh"
#include "BLI_listbase.hh"
#include "BLI_listbase_iterator.hh"
#include "BLI_map.hh"
#include "BLI_set.hh"
#include "BLI_math_base.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"
#include "BLI_vector.hh"

#include "BLT_translation.hh"

#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_screen_types.h"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_blender.hh"
#include "BKE_bvhutils.hh"
#include "BKE_callbacks.hh"
#include "BKE_collection.hh"
#include "BKE_geometry_set.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_mesh.hh"
#include "BKE_modifier.hh"
#include "BKE_volume_to_mesh.hh"

#include "DEG_depsgraph_build.hh"
#include "DEG_depsgraph_query.hh"

#include "GEO_join_geometries.hh"
#include "GEO_mesh_boolean.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_fillet.hh"
#include "MOD_modifiertypes.hh"
#include "MOD_ui_common.hh"

#ifdef WITH_OPENVDB
#  include <openvdb/openvdb.h>
#  include <openvdb/tools/LevelSetRebuild.h>
#  include <openvdb/tools/VolumeToMesh.h>
#endif

namespace blender {

static void init_data(ModifierData *md)
{
  FilletModifierData *fmd = reinterpret_cast<FilletModifierData *>(md);
  INIT_DEFAULT_STRUCT_AFTER(fmd, modifier);
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  FilletModifierData *fmd = reinterpret_cast<FilletModifierData *>(md);
  walk(user_data, ob, reinterpret_cast<ID **>(&fmd->object), IDWALK_CB_NOP);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  const FilletModifierData *fmd = reinterpret_cast<const FilletModifierData *>(md);
  return fmd->object == nullptr || fmd->object->type != OB_MESH || fmd->radius <= 0.0f;
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  FilletModifierData *fmd = reinterpret_cast<FilletModifierData *>(md);
  if (fmd->object == nullptr || fmd->object->type != OB_MESH) {
    return;
  }
  DEG_add_object_relation(ctx->node, fmd->object, DEG_OB_COMP_TRANSFORM, "Fillet Modifier");
  /* The target's mesh without its modifiers: the target usually joins this object with a Boolean
   * modifier, depending on its evaluated geometry would be a cycle. */
  DEG_add_object_data_geometry_relation(
      ctx->node, reinterpret_cast<ID *>(fmd->object->data), "Fillet Modifier");
  DEG_add_depends_on_transform_relation(ctx->node, "Fillet Modifier");
}

/* -------------------------------------------------------------------- */
/** \name Signed Distance to a Mesh
 * \{ */

class SurfaceDistance {
  bke::BVHTreeFromMesh bvh_;
  Span<float3> positions_;
  Span<int> corner_verts_;
  Span<int3> corner_tris_;
  Span<int> tri_faces_;
  Span<float3> vert_normals_;
  Span<float3> face_normals_;
  float4x4 world_to_local_;
  /** Approximation for non-uniform scale. */
  float local_to_world_scale_;

 public:
  SurfaceDistance(const Mesh &mesh, const float4x4 &object_to_world)
  {
    bvh_ = mesh.bvh_corner_tris();
    positions_ = mesh.vert_positions();
    corner_verts_ = mesh.corner_verts();
    corner_tris_ = mesh.corner_tris();
    tri_faces_ = mesh.corner_tri_faces();
    vert_normals_ = mesh.vert_normals();
    face_normals_ = mesh.face_normals();
    world_to_local_ = math::invert(object_to_world);
    local_to_world_scale_ = std::cbrt(std::abs(math::determinant(float3x3(object_to_world))));
    if (local_to_world_scale_ <= 0.0f) {
      local_to_world_scale_ = 1.0f;
    }
  }

  /** Whether the surface is within the distance (in world space). */
  bool is_near(const float3 &point_world, const float bound) const
  {
    return this->signed_distance(point_world, bound).has_value();
  }

  /**
   * Signed distance in world space (negative inside), or none when the surface is farther than
   * the bound.
   */
  std::optional<float> signed_distance(const float3 &point_world, const float bound) const
  {
    if (bvh_.tree == nullptr) {
      return std::nullopt;
    }
    const float3 point = math::transform_point(world_to_local_, point_world);
    BVHTreeNearest nearest;
    nearest.index = -1;
    nearest.dist_sq = math::square(bound / local_to_world_scale_);
    BLI_bvhtree_find_nearest(bvh_.tree,
                             point,
                             &nearest,
                             bvh_.nearest_callback,
                             const_cast<bke::BVHTreeFromMesh *>(&bvh_));
    if (nearest.index == -1) {
      return std::nullopt;
    }
    const float distance = std::sqrt(nearest.dist_sq) * local_to_world_scale_;

    /* The side is decided with the pseudo-normal of the closest feature (face, edge or vertex),
     * vertex normals are angle weighted. */
    const int3 &tri = corner_tris_[nearest.index];
    const int3 verts(corner_verts_[tri[0]], corner_verts_[tri[1]], corner_verts_[tri[2]]);
    const float3 closest(nearest.co);
    float3 weights;
    interp_weights_tri_v3(
        weights, positions_[verts[0]], positions_[verts[1]], positions_[verts[2]], closest);
    constexpr float eps = 1e-5f;
    float3 normal;
    if (weights[0] > 1.0f - eps) {
      normal = vert_normals_[verts[0]];
    }
    else if (weights[1] > 1.0f - eps) {
      normal = vert_normals_[verts[1]];
    }
    else if (weights[2] > 1.0f - eps) {
      normal = vert_normals_[verts[2]];
    }
    else if (weights[0] < eps) {
      normal = vert_normals_[verts[1]] + vert_normals_[verts[2]];
    }
    else if (weights[1] < eps) {
      normal = vert_normals_[verts[0]] + vert_normals_[verts[2]];
    }
    else if (weights[2] < eps) {
      normal = vert_normals_[verts[0]] + vert_normals_[verts[1]];
    }
    else {
      normal = face_normals_[tri_faces_[nearest.index]];
    }
    return math::dot(point - closest, normal) < 0.0f ? -distance : distance;
  }
};

/** \} */

/* -------------------------------------------------------------------- */
/** \name Fillet Computation
 * \{ */

/** Voxels are evaluated in blocks matching OpenVDB leaf nodes. */
constexpr int block_size = 8;
constexpr int block_voxels = block_size * block_size * block_size;
/** The search for blocks near both surfaces starts with cells of this many voxels. */
constexpr int top_cell_size = block_size * 16;

static int3 block_voxel_offset(const int offset)
{
  /* The voxel order of OpenVDB leaf nodes: z changes fastest. */
  return int3(offset >> 6, (offset >> 3) & 7, offset & 7);
}

static Bounds<float3> transform_bounds(const Bounds<float3> &bounds, const float4x4 &transform)
{
  Bounds<float3> result(math::transform_point(transform, bounds.min));
  for (const int i : IndexRange(8)) {
    const float3 corner((i & 1) ? bounds.max.x : bounds.min.x,
                        (i & 2) ? bounds.max.y : bounds.min.y,
                        (i & 4) ? bounds.max.z : bounds.min.z);
    const float3 point = math::transform_point(transform, corner);
    result.min = math::min(result.min, point);
    result.max = math::max(result.max, point);
  }
  return result;
}

struct FilletGrid {
  float3 origin;
  float voxel_size;
  /** Distance from the corner to points that matter: the fillet and the ball centers near it. */
  float relevant;
  /** Index space origins of the blocks near both surfaces. */
  Vector<int3> blocks;

  float3 position(const int3 &index) const
  {
    return origin + float3(index) * voxel_size;
  }
};

/**
 * Find the blocks of voxels where both surfaces are within `relevant` distance, by subdividing
 * cells that are near both.
 */
static void find_near_blocks(const SurfaceDistance &surface_a,
                             const SurfaceDistance &surface_b,
                             const float3 &size,
                             FilletGrid &grid)
{
  const int3 top_cells = int3(math::ceil(size / (grid.voxel_size * top_cell_size))) +
                         int3(1);
  const int64_t top_cells_num = int64_t(top_cells.x) * top_cells.y * top_cells.z;
  std::mutex mutex;
  grid.blocks.clear();
  threading::parallel_for(IndexRange(top_cells_num), 1, [&](const IndexRange range) {
    Vector<int3> blocks;
    auto classify = [&](auto &&self, const int3 &origin_index, const int cell_size) -> void {
      const float3 center = grid.position(origin_index) +
                            float3(0.5f * (cell_size - 1) * grid.voxel_size);
      const float cell_radius = 0.5f * (cell_size - 1) * grid.voxel_size * float(M_SQRT3);
      const float bound = cell_radius + grid.relevant;
      if (!surface_a.is_near(center, bound) || !surface_b.is_near(center, bound)) {
        return;
      }
      if (cell_size == block_size) {
        blocks.append(origin_index);
        return;
      }
      const int half = cell_size / 2;
      for (const int child : IndexRange(8)) {
        self(self,
             origin_index + int3((child & 1) ? half : 0,
                                 (child & 2) ? half : 0,
                                 (child & 4) ? half : 0),
             half);
      }
    };
    for (const int64_t i : range) {
      const int3 cell(int(i % top_cells.x),
                      int((i / top_cells.x) % top_cells.y),
                      int(i / (int64_t(top_cells.x) * top_cells.y)));
      classify(classify, cell * top_cell_size, top_cell_size);
    }
    if (!blocks.is_empty()) {
      std::scoped_lock lock(mutex);
      grid.blocks.extend(blocks);
    }
  });
}

struct FilletResult {
  /** The object's mesh with the fillet, or null to keep the input mesh. */
  Mesh *mesh = nullptr;
  std::string error;
  std::string warning;
};

#ifdef WITH_OPENVDB
static openvdb::FloatGrid::Ptr vdb_grid_from_blocks(const FilletGrid &grid,
                                                    const openvdb::math::Transform::Ptr &transform,
                                                    const Span<float> values,
                                                    const float background)
{
  openvdb::FloatGrid::Ptr vdb_grid = openvdb::FloatGrid::create(background);
  vdb_grid->setTransform(transform);
  openvdb::FloatTree &tree = vdb_grid->tree();
  for (const int64_t block : grid.blocks.index_range()) {
    const int3 &origin = grid.blocks[block];
    openvdb::FloatTree::LeafNodeType *leaf = tree.touchLeaf(
        openvdb::Coord(origin.x, origin.y, origin.z));
    for (const int offset : IndexRange(block_voxels)) {
      leaf->setValueOn(openvdb::Index(offset), values[block * block_voxels + offset]);
    }
  }
  return vdb_grid;
}
#endif

#ifdef WITH_OPENVDB
/**
 * Mesh the surface of a level set. Areas outside of the mask are simplified where they are flat,
 * the faces are smooth shaded.
 */
static Mesh *mesh_from_level_set(const openvdb::FloatGrid &grid,
                                 const openvdb::BoolTree::ConstPtr &keep_detail,
                                 const float adaptivity)
{
  openvdb::tools::VolumeToMesh mesher(0.0, adaptivity);
  mesher.setAdaptivityMask(keep_detail);
  mesher(grid);

  Vector<openvdb::Vec3s> verts(int64_t(mesher.pointListSize()));
  for (const int64_t i : verts.index_range()) {
    verts[i] = mesher.pointList()[i];
  }
  Vector<openvdb::Vec3I> tris;
  Vector<openvdb::Vec4I> quads;
  openvdb::tools::PolygonPoolList &pools = mesher.polygonPoolList();
  for (size_t pool_i = 0; pool_i < mesher.polygonPoolListSize(); pool_i++) {
    const openvdb::tools::PolygonPool &pool = pools[pool_i];
    for (size_t i = 0; i < pool.numQuads(); i++) {
      quads.append(pool.quad(i));
    }
    for (size_t i = 0; i < pool.numTriangles(); i++) {
      tris.append(pool.triangle(i));
    }
  }
  if (verts.is_empty()) {
    return nullptr;
  }
  Mesh *mesh = BKE_mesh_new_nomain(int(verts.size()),
                                   0,
                                   int(tris.size() + quads.size()),
                                   int(3 * tris.size() + 4 * quads.size()));
  bke::fill_mesh_from_openvdb_data(verts,
                                   tris,
                                   quads,
                                   0,
                                   0,
                                   0,
                                   mesh->vert_positions_for_write(),
                                   mesh->face_offsets_for_write(),
                                   mesh->corner_verts_for_write());
  bke::mesh_calc_edges(*mesh, false, false);
  return mesh;
}
#endif

static FilletResult compute_fillet(const Mesh &mesh,
                                   const float4x4 &object_to_world,
                                   const Mesh &target,
                                   const float4x4 &target_to_world,
                                   const float radius,
                                   const int resolution)
{
  FilletResult result;
#ifndef WITH_OPENVDB
  UNUSED_VARS(mesh, object_to_world, target, target_to_world, radius, resolution);
  result.error = "Built without OpenVDB";
  return result;
#else
  const std::optional<Bounds<float3>> mesh_bounds = mesh.bounds_min_max();
  const std::optional<Bounds<float3>> target_bounds = target.bounds_min_max();
  if (!mesh_bounds || !target_bounds || mesh.faces_num == 0 || target.faces_num == 0) {
    return result;
  }
  const Bounds<float3> bounds_a = transform_bounds(*mesh_bounds, object_to_world);
  const Bounds<float3> bounds_b = transform_bounds(*target_bounds, target_to_world);
  const SurfaceDistance surface_a(mesh, object_to_world);
  const SurfaceDistance surface_b(target, target_to_world);

  FilletGrid grid;
  float margin = 0.0f;
  float3 size;
  auto setup = [&](float voxel_size) {
    /* Every top level cell is tested against both surfaces: limit their number when the radius
     * is tiny compared to the objects, using bigger voxels. */
    constexpr double max_top_cells = 1'000'000.0;
    for (int iteration = 0; iteration < 8; iteration++) {
      grid.voxel_size = voxel_size;
      /* Where the fillet isn't visible, it stays this far inside the objects. */
      margin = 0.04f * radius + 0.5f * voxel_size;
      grid.relevant = 3.0f * radius + margin + 2.0f * voxel_size;
      const float3 min = math::max(bounds_a.min, bounds_b.min) - grid.relevant;
      const float3 max = math::min(bounds_a.max, bounds_b.max) + grid.relevant;
      grid.origin = min;
      size = max - min;
      if (math::reduce_min(size) <= 0.0f) {
        grid.blocks.clear();
        return;
      }
      const double top_cell = double(voxel_size) * top_cell_size;
      const double top_cells = double(size.x) * double(size.y) * double(size.z) /
                               (top_cell * top_cell * top_cell);
      if (top_cells <= max_top_cells) {
        break;
      }
      voxel_size *= float(std::cbrt(top_cells / max_top_cells)) * 1.01f;
    }
    find_near_blocks(surface_a, surface_b, size, grid);
  };
  const float requested_voxel_size = radius / resolution;
  setup(requested_voxel_size);
  constexpr int64_t max_voxels = 12'000'000;
  if (grid.blocks.size() * block_voxels > max_voxels) {
    const float scale = std::cbrt(float(grid.blocks.size() * block_voxels) / max_voxels) * 1.05f;
    setup(grid.voxel_size * scale);
  }
  if (grid.blocks.is_empty()) {
    result.warning = "The object doesn't touch the target";
    return result;
  }
  if (radius / grid.voxel_size < 2.0f) {
    result.error = "The radius is too small for the size of the objects";
    return result;
  }
  if (grid.voxel_size > requested_voxel_size * 1.001f) {
    result.warning = fmt::format("Resolution reduced to {:.1f} for the size of the fillet",
                                 radius / grid.voxel_size);
  }
  const float h = grid.voxel_size;
  const float near_dist = 2.0f * radius;

  /* For every voxel: `centers` is negative at ball centers, `near` is negative within
   * `near_dist` of both surfaces. Voxels far from the object are left out as ball centers, which
   * is fine because they are farther than `radius` from every point near both surfaces. */
  const int64_t voxels_num = grid.blocks.size() * block_voxels;
  Array<float> centers(voxels_num);
  Array<float> near_field(voxels_num);
  {
    const float cell_radius = 0.5f * (block_size - 1) * h * float(M_SQRT3);
    /* Every voxel of a block near both surfaces finds both within this distance. */
    const float bound = 2.0f * cell_radius + grid.relevant;
    threading::parallel_for(grid.blocks.index_range(), 4, [&](const IndexRange range) {
      for (const int64_t block : range) {
        for (const int offset : IndexRange(block_voxels)) {
          const int64_t i = block * block_voxels + offset;
          const float3 position = grid.position(grid.blocks[block] + block_voxel_offset(offset));
          const float a = surface_a.signed_distance(position, bound).value_or(bound);
          if (std::abs(a) > grid.relevant) {
            centers[i] = radius;
            near_field[i] = std::abs(a) - near_dist;
            continue;
          }
          const float b = surface_b.signed_distance(position, bound).value_or(bound);
          centers[i] = radius - std::min(a, b);
          near_field[i] = std::max(std::abs(a), std::abs(b)) - near_dist;
        }
      }
    });
  }

  openvdb::math::Transform::Ptr transform = openvdb::math::Transform::createLinearTransform(h);
  transform->postTranslate(openvdb::Vec3d(grid.origin.x, grid.origin.y, grid.origin.z));

  /* Distance to the nearest ball center. */
  openvdb::FloatGrid::Ptr center_distance;
  {
    openvdb::FloatGrid::Ptr centers_grid = vdb_grid_from_blocks(grid, transform, centers, radius);
    const float exterior_band = (radius + margin) / h + 3.0f;
    center_distance = openvdb::tools::levelSetRebuild(*centers_grid, 0.0f, exterior_band, 3.0f);
  }

  /* The fillet solid (negative inside): filled points near both objects. Its surface stays
   * detailed where it is visible (not inside either object), it is simplified elsewhere. */
  MutableSpan<float> fillet = centers;
  Array<bool> visible_blocks(grid.blocks.size(), false);
  Array<bool> visible(voxels_num);
  threading::parallel_for(grid.blocks.index_range(), 16, [&](const IndexRange range) {
    openvdb::FloatGrid::ConstAccessor accessor = center_distance->getConstAccessor();
    for (const int64_t block : range) {
      for (const int offset : IndexRange(block_voxels)) {
        const int64_t i = block * block_voxels + offset;
        const int3 index = grid.blocks[block] + block_voxel_offset(offset);
        const float to_center = accessor.getValue(openvdb::Coord(index.x, index.y, index.z));
        /* `centers` is `radius - min(a, b)`. */
        visible[i] = centers[i] <= radius + 0.5f * margin;
        visible_blocks[block] |= visible[i];
        fillet[i] = std::max(radius + margin - to_center, near_field[i]);
      }
    }
  });
  center_distance.reset();
  near_field = {};
  openvdb::BoolTree::Ptr keep_detail = std::make_shared<openvdb::BoolTree>(false);
  for (const int64_t block : grid.blocks.index_range()) {
    if (!visible_blocks[block]) {
      continue;
    }
    const int3 &origin = grid.blocks[block];
    openvdb::BoolTree::LeafNodeType *leaf = keep_detail->touchLeaf(
        openvdb::Coord(origin.x, origin.y, origin.z));
    for (const int offset : IndexRange(block_voxels)) {
      if (visible[block * block_voxels + offset]) {
        leaf->setValueOn(openvdb::Index(offset), true);
      }
    }
  }
  visible = {};

  Mesh *fillet_mesh = nullptr;
  {
    openvdb::FloatGrid::Ptr fillet_grid = vdb_grid_from_blocks(grid, transform, fillet, h);
    centers = {};
    fillet_mesh = mesh_from_level_set(*fillet_grid, keep_detail, 0.2f);
  }
  if (fillet_mesh == nullptr || fillet_mesh->faces_num == 0) {
    if (fillet_mesh) {
      BKE_id_free(nullptr, fillet_mesh);
    }
    result.warning = "The object doesn't touch the target";
    return result;
  }

  bke::mesh_transform(*fillet_mesh, math::invert(object_to_world), false);

  /* Make the normals point outward (in object space, which is mirrored for a negative scale). */
  {
    const Span<float3> positions = fillet_mesh->vert_positions();
    const OffsetIndices faces = fillet_mesh->faces();
    const Span<int> corner_verts = fillet_mesh->corner_verts();
    double volume = 0.0;
    for (const int face : faces.index_range()) {
      const IndexRange corners = faces[face];
      const float3 &p0 = positions[corner_verts[corners.first()]];
      for (const int corner : corners.drop_front(1).drop_back(1)) {
        const float3 &p1 = positions[corner_verts[corner]];
        const float3 &p2 = positions[corner_verts[corner + 1]];
        volume += double(math::dot(p0, math::cross(p1, p2)));
      }
    }
    if (volume < 0.0) {
      bke::mesh_flip_faces(*fillet_mesh, IndexMask(fillet_mesh->faces_num));
    }
  }

  const Mesh *meshes[2] = {&mesh, fillet_mesh};
  const float4x4 transforms[2] = {float4x4::identity(), float4x4::identity()};
  geometry::boolean::BooleanOpParameters params;
  params.boolean_mode = geometry::boolean::Operation::Union;
  params.no_nested_components = false;
  geometry::boolean::BooleanError error;
  Mesh *joined = geometry::boolean::mesh_boolean(Span<const Mesh *>(meshes, 2),
                                                 Span<float4x4>(transforms, 2),
                                                 {},
                                                 params,
                                                 geometry::boolean::Solver::Manifold,
                                                 nullptr,
                                                 &error);
  if (joined != nullptr && error.type == geometry::boolean::BooleanErrorType::NoError) {
    BKE_id_free(nullptr, fillet_mesh);
    result.mesh = joined;
    return result;
  }
  if (joined != nullptr) {
    BKE_id_free(nullptr, joined);
  }

  /* The object isn't a closed manifold: add the fillet as overlapping geometry instead. */
  bke::GeometrySet geometries[2] = {
      bke::GeometrySet::from_mesh(BKE_mesh_copy_for_eval(mesh)),
      bke::GeometrySet::from_mesh(fillet_mesh),
  };
  bke::GeometrySet combined = geometry::join_geometries(Span<bke::GeometrySet>(geometries, 2), {});
  result.mesh = combined.get_component_for_write<bke::MeshComponent>().release();
  result.warning = "The object isn't manifold, the fillet overlaps it instead of being merged";
  return result;
#endif
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Result Cache
 *
 * Unchanged inputs (e.g. when other objects change) reuse the last result.
 * \{ */

struct FilletCacheEntry {
  uint64_t hash = 0;
  /** Null when there is no fillet. */
  Mesh *mesh = nullptr;
  std::string error;
  std::string warning;

  ~FilletCacheEntry()
  {
    if (mesh) {
      BKE_id_free(nullptr, mesh);
    }
  }
};

struct FilletCache {
  std::mutex mutex;
  Map<std::pair<uint32_t, int>, std::unique_ptr<FilletCacheEntry>> entries;
  /** Session UIDs of objects that showed an outdated result during a transform. */
  Set<uint32_t> outdated_objects;
};

static FilletCache &fillet_cache()
{
  static FilletCache cache;
  return cache;
}

static uint64_t inputs_hash(const Mesh &mesh,
                            const float4x4 &object_to_world,
                            const Mesh &target,
                            const float4x4 &target_to_world,
                            const float radius,
                            const int resolution)
{
  XXH3_state_t *state = XXH3_createState();
  XXH3_64bits_reset(state);
  auto add = [&](const void *data, const size_t size) {
    if (size > 0) {
      XXH3_64bits_update(state, data, size);
    }
  };
  for (const Mesh *input : {&mesh, &target}) {
    add(input->vert_positions().data(), input->vert_positions().size_in_bytes());
    add(input->corner_verts().data(), input->corner_verts().size_in_bytes());
    add(input->face_offsets().data(), input->face_offsets().size_in_bytes());
  }
  /* All other data of the object's mesh is part of the result too (UVs, material indices,
   * sharp edges, vertex groups, ...). Edit mode selection and visibility don't matter. */
  for (const bke::Attribute &attr : mesh.attribute_storage.wrap()) {
    const StringRefNull name = attr.name();
    if (name.startswith(".select_") || name.startswith(".hide_") ||
        name.startswith(".uv_select"))
    {
      continue;
    }
    /* Names of anonymous attributes (left over from geometry nodes) change on every evaluation. */
    if (!bke::attribute_name_is_anonymous(name)) {
      add(name.c_str(), name.size());
    }
    const int8_t domain_and_type[2] = {int8_t(attr.domain()), int8_t(attr.data_type())};
    add(domain_and_type, sizeof(domain_and_type));
    const CPPType &type = bke::attribute_type_to_cpp_type(attr.data_type());
    if (const auto *array = std::get_if<bke::Attribute::ArrayData>(&attr.data())) {
      add(array->data, size_t(array->size) * type.size);
    }
    else if (const auto *single = std::get_if<bke::Attribute::SingleData>(&attr.data())) {
      add(single->value, type.size);
    }
  }
  for (const bDeformGroup &group : mesh.vertex_group_names) {
    add(group.name, strlen(group.name));
  }
  for (const MDeformVert &dvert : mesh.deform_verts()) {
    add(&dvert.totweight, sizeof(dvert.totweight));
    add(dvert.dw, sizeof(MDeformWeight) * size_t(dvert.totweight));
  }
  add(&object_to_world, sizeof(float4x4));
  add(&target_to_world, sizeof(float4x4));
  add(&radius, sizeof(radius));
  add(&resolution, sizeof(resolution));
  const uint64_t hash = XXH3_64bits_digest(state);
  XXH3_freeState(state);
  return hash;
}

void MOD_fillet_cache_clear()
{
  FilletCache &cache = fillet_cache();
  Map<std::pair<uint32_t, int>, std::unique_ptr<FilletCacheEntry>> entries;
  {
    std::scoped_lock lock(cache.mutex);
    entries = std::move(cache.entries);
    cache.entries.clear();
    cache.outdated_objects.clear();
  }
}

Vector<uint32_t> MOD_fillet_take_outdated_objects()
{
  FilletCache &cache = fillet_cache();
  std::scoped_lock lock(cache.mutex);
  Vector<uint32_t> objects(cache.outdated_objects.begin(), cache.outdated_objects.end());
  cache.outdated_objects.clear();
  return objects;
}

static void cache_clear_on_load(Main * /*bmain*/,
                                PointerRNA ** /*pointers*/,
                                const int /*pointers_num*/,
                                void * /*arg*/)
{
  MOD_fillet_cache_clear();
}

static void cache_clear_at_exit(void * /*user_data*/)
{
  MOD_fillet_cache_clear();
}

void MOD_fillet_cache_init()
{
  static bool initialized = false;
  if (initialized) {
    return;
  }
  initialized = true;
  static bCallbackFuncStore load_pre_callback = {
      nullptr, nullptr, cache_clear_on_load, nullptr, 0};
  BKE_callback_add(&load_pre_callback, BKE_CB_EVT_LOAD_PRE);
  BKE_blender_atexit_register(cache_clear_at_exit, nullptr);
}

/** \} */

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  FilletModifierData *fmd = reinterpret_cast<FilletModifierData *>(md);
  const Object *target = fmd->object;
  if (target == nullptr || target->type != OB_MESH || fmd->radius <= 0.0f) {
    return mesh;
  }
  /* The target's mesh without its modifiers, see #update_depsgraph. */
  const Object *target_orig = DEG_get_original(target);
  const Mesh *target_mesh = DEG_get_evaluated(
      ctx->depsgraph, reinterpret_cast<const Mesh *>(target_orig->data));
  if (target_mesh == nullptr) {
    return mesh;
  }
  const float4x4 &object_to_world = ctx->object->object_to_world();
  const float4x4 &target_to_world = target->object_to_world();
  const int resolution = std::max(fmd->resolution, 2);

  auto report = [&](const std::string &error, const std::string &warning) {
    if (!error.empty()) {
      BKE_modifier_set_error(ctx->object, md, "%s", error.c_str());
    }
    else if (!warning.empty()) {
      BKE_modifier_set_warning(ctx->object, md, "%s", warning.c_str());
    }
  };

  const uint64_t hash = inputs_hash(
      *mesh, object_to_world, *target_mesh, target_to_world, fmd->radius, resolution);
  /* Evaluated objects have no session UID of their own. */
  const std::pair<uint32_t, int> key(DEG_get_original(ctx->object)->id.session_uid,
                                     md->persistent_uid);
  /* One-off evaluations (e.g. exporting with some modifiers disabled) have other inputs than the
   * object in the depsgraph, they shouldn't replace its result. */
  const bool one_off = !(ctx->flag & MOD_APPLY_USECACHE);
  FilletCache &cache = fillet_cache();
  {
    std::scoped_lock lock(cache.mutex);
    const std::unique_ptr<FilletCacheEntry> *entry = cache.entries.lookup_ptr(key);
    if (entry && ((*entry)->hash == hash || (G.moving && !one_off))) {
      if ((*entry)->hash != hash) {
        /* Recomputing on every step of a transform would make it stutter: keep the last result
         * (it moves with the object) and update once the transform ends. */
        cache.outdated_objects.add(key.first);
      }
      report((*entry)->error, (*entry)->warning);
      if ((*entry)->mesh == nullptr) {
        return mesh;
      }
      /* The cached mesh has no materials, they belong to the depsgraph that computed it. */
      Mesh *result = BKE_mesh_copy_for_eval(*(*entry)->mesh);
      BLI_freelistN(&result->vertex_group_names);
      BKE_mesh_copy_parameters_for_eval(result, mesh);
      return result;
    }
  }

  FilletResult result = compute_fillet(
      *mesh, object_to_world, *target_mesh, target_to_world, fmd->radius, resolution);
  report(result.error, result.warning);
  if (one_off) {
    return result.mesh ? result.mesh : mesh;
  }

  auto entry = std::make_unique<FilletCacheEntry>();
  entry->hash = hash;
  if (result.mesh) {
    entry->mesh = BKE_mesh_copy_for_eval(*result.mesh);
    MEM_SAFE_DELETE(entry->mesh->mat);
    entry->mesh->totcol = 0;
  }
  entry->error = result.error;
  entry->warning = result.warning;
  std::unique_ptr<FilletCacheEntry> old_entry;
  {
    std::scoped_lock lock(cache.mutex);
    if (cache.entries.size() > 64) {
      cache.entries.clear();
    }
    std::unique_ptr<FilletCacheEntry> *existing = cache.entries.lookup_ptr(key);
    if (existing) {
      old_entry = std::move(*existing);
      *existing = std::move(entry);
    }
    else {
      cache.entries.add_new(key, std::move(entry));
    }
  }
  return result.mesh ? result.mesh : mesh;
}

/** Whether the target joins the object with a Boolean using the fragile "Float" solver. */
static bool target_uses_float_boolean(Object &ob, Object &target)
{
  for (ModifierData &md : target.modifiers) {
    if (md.type != eModifierType_Boolean || !(md.mode & eModifierMode_Realtime)) {
      continue;
    }
    BooleanModifierData &bmd = reinterpret_cast<BooleanModifierData &>(md);
    if (bmd.solver != eBooleanModifierSolver_Float) {
      continue;
    }
    if ((bmd.flag & eBooleanModifierFlag_Object) ? bmd.object == &ob :
                                                   (bmd.collection != nullptr &&
                                                    BKE_collection_has_object_recursive(
                                                        bmd.collection, &ob)))
    {
      return true;
    }
  }
  return false;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  layout.use_property_split_set(true);

  layout.prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "radius", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  layout.prop(ptr, "resolution", UI_ITEM_NONE, std::nullopt, ICON_NONE);

  modifier_error_message_draw(layout, ptr);

  Object *ob = reinterpret_cast<Object *>(ptr->owner_id);
  const FilletModifierData *fmd = static_cast<const FilletModifierData *>(ptr->data);
  if (ob && fmd->object && target_uses_float_boolean(*ob, *fmd->object)) {
    layout.label(IFACE_("Use the Manifold solver for the target's Boolean"), ICON_ERROR);
  }
}

static void panel_register(ARegionType *region_type)
{
  modifier_panel_register(region_type, eModifierType_Fillet, panel_draw);
}

ModifierTypeInfo modifierType_Fillet = {
    /*idname*/ "Fillet",
    /*name*/ N_("Fillet"),
    /*struct_name*/ "FilletModifierData",
    /*struct_size*/ sizeof(FilletModifierData),
    /*srna*/ &RNA_FilletModifier,
    /*type*/ ModifierTypeType::Constructive,
    /*flags*/ eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode,
    /*icon*/ ICON_MOD_BEVEL,

    /*copy_data*/ BKE_modifier_copydata_generic,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*init_data*/ init_data,
    /*required_data_mask*/ nullptr,
    /*free_data*/ nullptr,
    /*is_disabled*/ is_disabled,
    /*update_depsgraph*/ update_depsgraph,
    /*depends_on_time*/ nullptr,
    /*depends_on_normals*/ nullptr,
    /*foreach_ID_link*/ foreach_ID_link,
    /*foreach_tex_link*/ nullptr,
    /*free_runtime_data*/ nullptr,
    /*panel_register*/ panel_register,
    /*blend_write*/ nullptr,
    /*blend_read*/ nullptr,
    /*foreach_cache*/ nullptr,
    /*foreach_working_space_color*/ nullptr,
};

}  // namespace blender
