/* SPDX-FileCopyrightText: 2005 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup modifiers
 */

#include <algorithm>
#include <atomic>
#include <memory>
#include <mutex>
#include <optional>
#include <variant>

#include <fmt/format.h>
#include <xxhash.h>

#include "BLI_utildefines.hh"

#include "BLI_array.hh"
#include "BLI_implicit_sharing_ptr.hh"
#include "BLI_listbase.hh"
#include "BLI_map.hh"
#include "BLI_math_geom_c.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_matrix_c.hh"
#include "BLI_math_matrix_types.hh"
#include "BLI_set.hh"
#include "BLI_time.hh"
#include "BLI_vector.hh"
#include "BLI_vector_set.hh"

#include "BLT_translation.hh"

#include "DNA_customdata_types.h"
#include "DNA_layer_types.h"
#include "DNA_material_types.h"
#include "DNA_mesh_types.h"
#include "DNA_meshdata_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_screen_types.h"

#include "BKE_anonymous_attribute_id.hh"
#include "BKE_attribute.hh"
#include "BKE_attribute_storage.hh"
#include "BKE_blender.hh"
#include "BKE_callbacks.hh"
#include "BKE_collection.hh"
#include "BKE_customdata.hh"
#include "BKE_global.hh" /* only to check G.debug */
#include "BKE_lib_id.hh"
#include "BKE_lib_query.hh"
#include "BKE_main.hh"
#include "BKE_material.hh"
#include "BKE_mesh.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_modifier.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "UI_interface_layout.hh"
#include "UI_resources.hh"

#include "RNA_access.hh"
#include "RNA_prototypes.hh"

#include "MOD_boolean.hh"
#include "MOD_ui_common.hh"

#include "MEM_guardedalloc.h"

#include "GEO_mesh_boolean.hh"
#include "GEO_randomize.hh"

#include "bmesh.hh"
#include "tools/bmesh_intersect.hh"

// #define DEBUG_TIME

#ifdef DEBUG_TIME
#  include "BLI_timeit.hh"
#endif

namespace blender {

static void init_data(ModifierData *md)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);
  INIT_DEFAULT_STRUCT_AFTER(bmd, modifier);
}

static bool is_disabled(const Scene * /*scene*/, ModifierData *md, bool /*use_render_params*/)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);
  Collection *col = bmd->collection;

  if (bmd->flag & eBooleanModifierFlag_Object) {
    return !bmd->object || bmd->object->type != OB_MESH;
  }
  if (bmd->flag & eBooleanModifierFlag_Collection) {
    /* The Exact solver tolerates an empty collection. */
    return !col && bmd->solver != eBooleanModifierSolver_Mesh_Arr;
  }
  return false;
}

static void foreach_ID_link(ModifierData *md, Object *ob, IDWalkFunc walk, void *user_data)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);

  walk(user_data, ob, reinterpret_cast<ID **>(&bmd->collection), IDWALK_CB_USER);
  walk(user_data, ob, reinterpret_cast<ID **>(&bmd->object), IDWALK_CB_NOP);
}

static void update_depsgraph(ModifierData *md, const ModifierUpdateDepsgraphContext *ctx)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);
  if ((bmd->flag & eBooleanModifierFlag_Object) && bmd->object != nullptr) {
    DEG_add_object_relation(ctx->node, bmd->object, DEG_OB_COMP_TRANSFORM, "Boolean Modifier");
    DEG_add_object_relation(ctx->node, bmd->object, DEG_OB_COMP_GEOMETRY, "Boolean Modifier");
  }

  Collection *col = bmd->collection;

  if ((bmd->flag & eBooleanModifierFlag_Collection) && col != nullptr) {
    DEG_add_collection_geometry_relation(ctx->node, col, "Boolean Modifier");
  }
  /* We need own transformation as well. */
  DEG_add_depends_on_transform_relation(ctx->node, "Boolean Modifier");
}

/* -------------------------------------------------------------------- */
/** \name Boolean Inputs
 *
 * Everything needed to compute a boolean, captured from the depsgraph evaluation so that the
 * computation does not access depsgraph data and can run on another thread. Meshes are copies
 * which share their arrays with the evaluated data (implicit sharing), so capturing is cheap.
 * \{ */

struct MeshFree {
  void operator()(Mesh *mesh) const
  {
    BKE_id_free(nullptr, mesh);
  }
};
using MeshOwner = std::unique_ptr<Mesh, MeshFree>;

struct BooleanOperandInput {
  MeshOwner mesh;
  float4x4 object_to_world;
  int totcol = 0;
  /** Index based material slot remapping, has at least one element. */
  Array<short> material_remap;
  /** Remapping into #BooleanInputs::transfer_materials for the "Transfer" material mode. */
  Array<short> transfer_remap;
  std::string name;
};

struct BooleanInputs {
  MeshOwner mesh;
  float4x4 object_to_world;
  float4x4 world_to_object;
  std::string name;
  Vector<BooleanOperandInput> operands;
  bool use_collection = false;
  BooleanModifierOp operation = eBooleanModifierOp_Difference;
  BooleanModifierSolver solver = eBooleanModifierSolver_Float;
  BooleanModifierMaterialMode material_mode = eBooleanModifierMaterialMode_Index;
  BooleanModifierFlag flag = {};
  BooleanModifierBMeshFlag bm_flag = {};
  float double_threshold = 0.0f;
  bool debug = false;
  /** Result materials for the "Transfer" material mode. */
  Vector<Material *> transfer_materials;

  bool use_transfer_materials() const
  {
    return this->solver != eBooleanModifierSolver_Float &&
           this->material_mode == eBooleanModifierMaterialMode_Transfer;
  }
};

/** Copy of a mesh that may be used on another thread and outlive edit-mode. */
static Mesh *mesh_snapshot(const Mesh &mesh)
{
  Mesh *copy = BKE_mesh_copy_for_eval(mesh);
  copy->runtime->edit_mesh.reset();
  return copy;
}

static BooleanModifierSolver effective_solver(const BooleanModifierData &bmd)
{
#ifdef WITH_GMP
  return bmd.solver;
#else
  UNUSED_VARS(bmd);
  return eBooleanModifierSolver_Float;
#endif
}

/* Get a mapping from material slot numbers in the source geometry to slot numbers in the result
 * geometry. The material is added to the result geometry if it doesn't already use it. */
static Array<short> get_material_remap_transfer(Object &object,
                                                const Mesh &mesh,
                                                VectorSet<Material *> &materials)
{
  const int material_num = mesh.totcol;
  Array<short> map(material_num);
  for (const int i : IndexRange(material_num)) {
    Material *material = BKE_object_material_get_eval(&object, i + 1);
    map[i] = material ? materials.index_of_or_add(material) : -1;
  }
  return map;
}

/**
 * Capture the inputs of the boolean.
 * \return false when the boolean leaves the input mesh unchanged.
 */
static bool gather_inputs(const BooleanModifierData &bmd,
                          const ModifierEvalContext &ctx,
                          const Mesh &mesh,
                          BooleanInputs &r_in)
{
  Object *object = ctx.object;

  r_in.solver = effective_solver(bmd);
  r_in.operation = bmd.operation;
  r_in.material_mode = BooleanModifierMaterialMode(bmd.material_mode);
  r_in.flag = bmd.flag;
  r_in.bm_flag = bmd.bm_flag;
  r_in.double_threshold = bmd.double_threshold;
  r_in.debug = (G.debug & G_DEBUG) != 0;
  r_in.use_collection = (bmd.flag & eBooleanModifierFlag_Collection) != 0;
  r_in.object_to_world = object->object_to_world();
  r_in.world_to_object = object->world_to_object();
  r_in.name = BKE_id_name(object->id);
  r_in.mesh.reset(mesh_snapshot(mesh));

  const bool use_transfer = r_in.use_transfer_materials();
  VectorSet<Material *> materials;
  if (use_transfer) {
    if (mesh.totcol == 0) {
      /* Necessary for faces using the default material when there are no material slots. */
      materials.add(nullptr);
    }
    else {
      materials.add_multiple({mesh.mat, mesh.totcol});
    }
  }

  auto add_operand = [&](Object &operand_ob) {
    Mesh *operand_mesh = BKE_modifier_get_evaluated_mesh_from_evaluated_object(&operand_ob);
    if (!operand_mesh) {
      return false;
    }
    /* XXX This is utterly non-optimal, we may go from a bmesh to a mesh back to a bmesh!
     * But for 2.90 better not try to be smart here. */
    BKE_mesh_wrapper_ensure_mdata(operand_mesh);

    BooleanOperandInput operand;
    operand.mesh.reset(mesh_snapshot(*operand_mesh));
    operand.object_to_world = operand_ob.object_to_world();
    operand.totcol = operand_ob.totcol;
    operand.material_remap = Array<short>(std::max<int>(operand_ob.totcol, 1), 0);
    if (operand_ob.totcol > 0) {
      BKE_object_material_remap_calc(object, &operand_ob, operand.material_remap.data());
    }
    if (use_transfer) {
      operand.transfer_remap = get_material_remap_transfer(operand_ob, *operand_mesh, materials);
    }
    operand.name = BKE_id_name(operand_ob.id);
    r_in.operands.append(std::move(operand));
    return true;
  };

  if (bmd.flag & eBooleanModifierFlag_Object) {
    if (bmd.object == nullptr || !add_operand(*bmd.object)) {
      return false;
    }
  }
  else if (bmd.flag & eBooleanModifierFlag_Collection) {
    if (bmd.collection) {
      FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (bmd.collection, operand_ob) {
        if (operand_ob->type == OB_MESH && operand_ob != object) {
          add_operand(*operand_ob);
        }
      }
      FOREACH_COLLECTION_OBJECT_RECURSIVE_END;
    }
    /* The float solver leaves the mesh unchanged without operands, the other solvers still
     * resolve self intersections. */
    if (r_in.operands.is_empty() && r_in.solver == eBooleanModifierSolver_Float) {
      return false;
    }
  }

  if (use_transfer) {
    r_in.transfer_materials.extend(materials.as_span());
  }
  return true;
}

/**
 * Give a result the parameters (materials, names, edit-mesh, ...) of the current input mesh,
 * as the boolean result would have when computed from this input.
 */
static void result_params_update(Mesh &result, const Mesh &input, const BooleanInputs &in)
{
  BLI_freelistN(&result.vertex_group_names);
  BKE_mesh_copy_parameters_for_eval(&result, &input);
  if (in.use_transfer_materials()) {
    MEM_SAFE_DELETE(result.mat);
    result.mat = MEM_new_array_uninitialized<Material *>(size_t(in.transfer_materials.size()),
                                                         __func__);
    result.totcol = in.transfer_materials.size();
    MutableSpan(result.mat, result.totcol).copy_from(in.transfer_materials);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Boolean Computation
 *
 * These functions only use #BooleanInputs and are safe to call from any thread.
 * \{ */

/**
 * Cases that don't need a real boolean, for the float solver with an object operand.
 * \return the input mesh when it is unchanged, a new mesh, or nothing when a real boolean is
 * needed.
 */
static std::optional<Mesh *> quick_boolean(Mesh &mesh, const BooleanInputs &in)
{
  const BooleanOperandInput &operand = in.operands.first();
  if (mesh.faces_num != 0 && operand.mesh->faces_num != 0) {
    return std::nullopt;
  }

  switch (in.operation) {
    case eBooleanModifierOp_Intersect:
      return BKE_mesh_new_nomain(0, 0, 0, 0);

    case eBooleanModifierOp_Union: {
      if (mesh.faces_num != 0) {
        return &mesh;
      }
      Mesh *result = id_cast<Mesh *>(
          BKE_id_copy_ex(nullptr, &operand.mesh->id, nullptr, LIB_ID_COPY_LOCALIZE));

      float imat[4][4];
      float omat[4][4];
      invert_m4_m4(imat, in.object_to_world.ptr());
      mul_m4_m4m4(omat, imat, operand.object_to_world.ptr());

      MutableSpan<float3> positions = result->vert_positions_for_write();
      for (const int i : positions.index_range()) {
        mul_m4_v3(omat, positions[i]);
      }

      result->tag_positions_changed();
      return result;
    }

    case eBooleanModifierOp_Difference:
      return &mesh;
  }
  return std::nullopt;
}

/* has no meaning for faces, do this so we can tell which face is which */
#define BM_FACE_TAG BM_ELEM_SELECT_UV

/**
 * Compare selected/unselected.
 */
static int bm_face_isect_pair(BMFace *f, void * /*user_data*/)
{
  return BM_elem_flag_test(f, BM_FACE_TAG) ? 1 : 0;
}

static bool BMD_error_messages(const Object *ob, ModifierData *md)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);
  Collection *col = bmd->collection;

  bool error_returns_result = false;

  const bool operand_collection = (bmd->flag & eBooleanModifierFlag_Collection) != 0;
  const bool use_exact = bmd->solver == eBooleanModifierSolver_Mesh_Arr;
  const bool use_manifold = bmd->solver == eBooleanModifierSolver_Manifold;
  const bool operation_intersect = bmd->operation == eBooleanModifierOp_Intersect;

#ifndef WITH_GMP
  /* If compiled without GMP, return a error. */
  if (use_exact) {
    BKE_modifier_set_error(ob, md, "Compiled without GMP, using \"float\" solver");
    error_returns_result = false;
  }
#endif

  /* If intersect is selected using "float" solver, return a error. */
  if (operand_collection && operation_intersect && !(use_exact || use_manifold)) {
    BKE_modifier_set_error(ob, md, "Cannot execute, intersect only available using exact solver");
    error_returns_result = true;
  }

  /* If the selected collection is empty and using "float" solver, return a error. */
  if (operand_collection) {
    if (!use_exact && BKE_collection_is_empty(col)) {
      BKE_modifier_set_error(ob, md, "Cannot execute, non-exact solver and empty collection");
      error_returns_result = true;
    }

    /* If the selected collection contain non mesh objects, return a error. */
    if (col) {
      FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (col, operand_ob) {
        if (operand_ob->type != OB_MESH) {
          BKE_modifier_set_error(
              ob, md, "Cannot execute, the selected collection contains non mesh objects");
          error_returns_result = true;
        }
      }
      FOREACH_COLLECTION_OBJECT_RECURSIVE_END;
    }
  }

  return error_returns_result;
}

static BMesh *BMD_mesh_bm_create(const Mesh *mesh,
                                 const float4x4 &object_to_world,
                                 const Mesh *mesh_operand_ob,
                                 const float4x4 &operand_to_world,
                                 bool *r_is_flip)
{
#ifdef DEBUG_TIME
  SCOPED_TIMER(__func__);
#endif

  *r_is_flip = (is_negative_m4(object_to_world.ptr()) != is_negative_m4(operand_to_world.ptr()));

  const BMAllocTemplate allocsize = BMALLOC_TEMPLATE_FROM_ME(mesh, mesh_operand_ob);

  BMeshCreateParams bmesh_create_params{};
  BMesh *bm = BM_mesh_create(&allocsize, &bmesh_create_params);

  /* Keep `mesh` first, needed so active layers are set based on `mesh` not `mesh_operand_ob`,
   * otherwise the wrong active render layer is used, see #92384.
   *
   * NOTE: while initializing customer data layers the is not essential,
   * it avoids the overhead of having to re-allocate #BMHeader.data when the 2nd mesh is added
   * (if it contains additional custom-data layers). */
  const Mesh *mesh_array[2] = {mesh, mesh_operand_ob};
  BM_mesh_copy_init_customdata_from_mesh_array(bm, mesh_array, ARRAY_SIZE(mesh_array), &allocsize);

  BMeshFromMeshParams bmesh_from_mesh_params{};
  bmesh_from_mesh_params.calc_face_normal = true;
  bmesh_from_mesh_params.calc_vert_normal = true;
  BM_mesh_bm_from_me(bm, mesh_operand_ob, &bmesh_from_mesh_params);

  if (*r_is_flip) [[unlikely]] {
    const int cd_loop_mdisp_offset = CustomData_get_offset(&bm->ldata, CD_MDISPS);
    BMIter iter;
    BMFace *efa;
    BM_ITER_MESH (efa, &iter, bm, BM_FACES_OF_MESH) {
      BM_face_normal_flip_ex(bm, efa, cd_loop_mdisp_offset, true);
    }
  }

  BM_mesh_bm_from_me(bm, mesh, &bmesh_from_mesh_params);

  return bm;
}

static void BMD_mesh_intersection(BMesh *bm,
                                  const BooleanInputs &in,
                                  const BooleanOperandInput &operand,
                                  bool is_flip)
{
#ifdef DEBUG_TIME
  SCOPED_TIMER(__func__);
#endif

  /* Main BMesh intersection setup. */
  /* Create tessellation & intersect. */
  const int looptris_tot = poly_to_tri_count(bm->totface, bm->totloop);
  Array<std::array<BMLoop *, 3>> looptris(looptris_tot);
  BM_mesh_calc_tessellation_beauty(bm, looptris);

  /* postpone this until after tessellating
   * so we can use the original normals before the vertex are moved */
  {
    BMIter iter;
    int i;
    const int i_verts_end = operand.mesh->verts_num;
    const int i_faces_end = operand.mesh->faces_num;

    float imat[4][4];
    float omat[4][4];
    invert_m4_m4(imat, in.object_to_world.ptr());
    mul_m4_m4m4(omat, imat, operand.object_to_world.ptr());

    BMVert *eve;
    i = 0;
    BM_ITER_MESH (eve, &iter, bm, BM_VERTS_OF_MESH) {
      mul_m4_v3(omat, eve->co);
      if (++i == i_verts_end) {
        break;
      }
    }

    /* we need face normals because of 'BM_face_split_edgenet'
     * we could calculate on the fly too (before calling split). */
    float nmat[3][3];
    copy_m3_m4(nmat, omat);
    invert_m3(nmat);

    if (is_flip) [[unlikely]] {
      negate_m3(nmat);
    }

    BMFace *efa;
    i = 0;
    BM_ITER_MESH (efa, &iter, bm, BM_FACES_OF_MESH) {
      mul_transposed_m3_v3(nmat, efa->no);
      normalize_v3(efa->no);

      /* Temp tag to test which side split faces are from. */
      BM_elem_flag_enable(efa, BM_FACE_TAG);

      /* remap material */
      if (efa->mat_nr < operand.totcol) [[likely]] {
        efa->mat_nr = operand.material_remap[efa->mat_nr];
      }
      else {
        efa->mat_nr = 0;
      }

      if (++i == i_faces_end) {
        break;
      }
    }
  }

  /* not needed, but normals for 'dm' will be invalid,
   * currently this is ok for 'BM_mesh_intersect' */
  // BM_mesh_normals_update(bm);

  bool use_separate = false;
  bool use_dissolve = true;
  bool use_island_connect = true;

  /* change for testing */
  if (in.debug) {
    use_separate = (in.bm_flag & eBooleanModifierBMeshFlag_BMesh_Separate) != 0;
    use_dissolve = (in.bm_flag & eBooleanModifierBMeshFlag_BMesh_NoDissolve) == 0;
    use_island_connect = (in.bm_flag & eBooleanModifierBMeshFlag_BMesh_NoConnectRegions) == 0;
  }

  BM_mesh_intersect(bm,
                    looptris,
                    bm_face_isect_pair,
                    nullptr,
                    false,
                    use_separate,
                    use_dissolve,
                    use_island_connect,
                    false,
                    false,
                    in.operation,
                    in.double_threshold);
}

#ifdef WITH_GMP

static Mesh *compute_boolean_non_float(const BooleanInputs &in, std::string &r_error)
{
#  ifdef DEBUG_TIME
  SCOPED_TIMER(__func__);
#  endif

  Vector<const Mesh *> meshes;
  Vector<float4x4> transforms;
  Vector<Array<short>> material_remaps;
  Vector<const char *> object_names;

  meshes.append(in.mesh.get());
  transforms.append(float4x4::identity());
  material_remaps.append({});
  object_names.append(in.name.c_str());

  for (const BooleanOperandInput &operand : in.operands) {
    meshes.append(operand.mesh.get());
    transforms.append(in.world_to_object * operand.object_to_world);
    object_names.append(operand.name.c_str());
    material_remaps.append(in.use_transfer_materials() ? operand.transfer_remap :
                                                         operand.material_remap);
  }

  const geometry::boolean::Solver solver = in.solver == eBooleanModifierSolver_Mesh_Arr ?
                                               geometry::boolean::Solver::MeshArr :
                                               geometry::boolean::Solver::Manifold;
  const bool use_self = (in.flag & eBooleanModifierFlag_Self) != 0;
  const bool hole_tolerant = (in.flag & eBooleanModifierFlag_HoleTolerant) != 0;
  geometry::boolean::BooleanOpParameters op_params;
  op_params.boolean_mode = geometry::boolean::Operation(in.operation);
  op_params.no_self_intersections = !use_self;
  op_params.watertight = !hole_tolerant;
  op_params.no_nested_components = false;
  geometry::boolean::BooleanError error;
  Mesh *result = geometry::boolean::mesh_boolean(
      meshes, transforms, material_remaps, op_params, solver, nullptr, &error);

  if (error.type != geometry::boolean::BooleanErrorType::NoError) {
    if (error.type == geometry::boolean::BooleanErrorType::NonManifold) {
      if (!error.non_manifold_mesh_indices.is_empty()) {
        std::string names;
        for (const auto index : error.non_manifold_mesh_indices) {
          if (!names.empty()) {
            names += ", ";
          }
          names += fmt::format("'{}'", object_names[index]);
        }
        r_error = fmt::format("Cannot execute, object(s) {} have non-manifold geometry", names);
      }
      else {
        r_error = "Cannot execute, non-manifold inputs";
      }
    }
    else if (error.type == geometry::boolean::BooleanErrorType::UnknownError) {
      r_error = "Cannot execute, unknown error";
    }
    return result;
  }

  if (result) {
    if (in.use_transfer_materials()) {
      MEM_SAFE_DELETE(result->mat);
      result->mat = MEM_new_array_uninitialized<Material *>(
          size_t(in.transfer_materials.size()), __func__);
      result->totcol = in.transfer_materials.size();
      MutableSpan(result->mat, result->totcol).copy_from(in.transfer_materials);
    }

    geometry::debug_randomize_mesh_order(result);
  }

  return result;
}

#endif

/**
 * Compute the boolean. Safe to call from any thread.
 * \return the new mesh, or null when the input is unchanged (\a r_error may be set).
 */
static Mesh *compute_boolean(const BooleanInputs &in, std::string &r_error)
{
#ifdef WITH_GMP
  if (in.solver != eBooleanModifierSolver_Float) {
    return compute_boolean_non_float(in, r_error);
  }
#endif

#ifdef DEBUG_TIME
  SCOPED_TIMER(__func__);
#endif

  if (!in.use_collection) {
    if (std::optional<Mesh *> quick = quick_boolean(*in.mesh, in)) {
      return *quick == in.mesh.get() ? nullptr : *quick;
    }
  }

  Mesh *result = nullptr;
  for (const BooleanOperandInput &operand : in.operands) {
    const Mesh *current = result ? result : in.mesh.get();
    bool is_flip;
    BMesh *bm = BMD_mesh_bm_create(
        current, in.object_to_world, operand.mesh.get(), operand.object_to_world, &is_flip);

    BMD_mesh_intersection(bm, in, operand, is_flip);

    if (result == nullptr) {
      result = BKE_mesh_from_bmesh_for_eval_nomain(bm, nullptr, in.mesh.get());
    }
    else {
      /* Needed for multiple objects to work. */
      BMeshToMeshParams bmesh_to_mesh_params{};
      bmesh_to_mesh_params.calc_object_remap = false;
      BM_mesh_bm_to_me(nullptr, bm, result, &bmesh_to_mesh_params);
    }
    BM_mesh_free(bm);

    if (result == nullptr) {
      r_error = "Cannot execute boolean operation";
      return nullptr;
    }
  }

  if (result) {
    geometry::debug_randomize_mesh_order(result);
  }
  return result;
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Input Signature
 *
 * Identifies the inputs of a boolean, to detect whether a cached result is still valid.
 *
 * Arrays are first compared by identity: a signature holds a reference to the implicitly shared
 * arrays it was built from, so the same array pointer guarantees unchanged data (shared data is
 * immutable). Only when the identity differs the content hashes are compared.
 * \{ */

class Hasher {
  XXH3_state_t *state_;

 public:
  Hasher() : state_(XXH3_createState())
  {
    XXH3_64bits_reset(state_);
  }
  ~Hasher()
  {
    XXH3_freeState(state_);
  }
  Hasher(const Hasher &) = delete;
  Hasher &operator=(const Hasher &) = delete;

  void add(const void *data, const size_t size)
  {
    if (data && size) {
      XXH3_64bits_update(state_, data, size);
    }
  }
  template<typename T> void add_value(const T &value)
  {
    static_assert(std::is_trivially_copyable_v<T>);
    this->add(&value, sizeof(T));
  }
  void add_string(const StringRef str)
  {
    this->add_value(int64_t(str.size()));
    this->add(str.data(), size_t(str.size()));
  }
  uint64_t digest() const
  {
    return XXH3_64bits_digest(state_);
  }
};

enum class LayerHashKind : int8_t {
  /** Plain data, hashed byte by byte. */
  Bytes,
  /** #MDeformVert, the weights are stored in separate arrays. */
  DeformVerts,
  /** Data containing pointers that is not compared (multi-resolution data). */
  Ignored,
};

struct LayerSignature {
  /** Name, domain and type. */
  uint64_t id_hash = 0;
  const void *data = nullptr;
  /** Keeps the data alive, so the pointer can not be reused for other data. */
  ImplicitSharingPtr<> sharing;
  int64_t num = 0;
  int64_t elem_size = 0;
  LayerHashKind kind = LayerHashKind::Bytes;
  /**
   * Mapping to original elements (e.g. for selection in the viewport). It doesn't change the
   * geometry and is ignored when a render evaluation reuses a viewport result.
   */
  bool mapping_only = false;
  bool hashed = false;
  uint64_t content_hash = 0;
};

struct MeshSignature {
  uint64_t meta_hash = 0;
  Vector<LayerSignature> layers;
};

struct InputSignature {
  uint64_t settings_hash = 0;
  MeshSignature mesh;
  Vector<MeshSignature> operands;
  Vector<float4x4> transforms;
};

static void layer_hash_ensure(LayerSignature &layer)
{
  if (layer.hashed) {
    return;
  }
  switch (layer.kind) {
    case LayerHashKind::Bytes:
      layer.content_hash = layer.data ? XXH3_64bits(layer.data,
                                                    size_t(layer.num * layer.elem_size)) :
                                        0;
      break;
    case LayerHashKind::DeformVerts: {
      Hasher hasher;
      if (layer.data) {
        const Span<MDeformVert> dverts(static_cast<const MDeformVert *>(layer.data), layer.num);
        for (const MDeformVert &dvert : dverts) {
          hasher.add_value(dvert.totweight);
          hasher.add(dvert.dw, sizeof(MDeformWeight) * size_t(std::max(dvert.totweight, 0)));
        }
      }
      layer.content_hash = hasher.digest();
      break;
    }
    case LayerHashKind::Ignored:
      layer.content_hash = 0;
      break;
  }
  layer.hashed = true;
}

static LayerSignature layer_signature(const uint64_t id_hash,
                                      const void *data,
                                      const int64_t num,
                                      const int64_t elem_size,
                                      const ImplicitSharingInfo *sharing,
                                      const LayerHashKind kind)
{
  LayerSignature layer;
  layer.id_hash = id_hash;
  layer.data = data;
  layer.num = num;
  layer.elem_size = elem_size;
  layer.kind = kind;
  if (sharing) {
    sharing->add_user();
    layer.sharing = ImplicitSharingPtr<>(sharing);
  }
  else {
    /* Without shared ownership the data may change or be freed later, hash it right away. */
    layer_hash_ensure(layer);
    layer.data = nullptr;
  }
  return layer;
}

static MeshSignature mesh_signature(const Mesh &mesh)
{
  MeshSignature sig;
  {
    Hasher hasher;
    hasher.add_value(mesh.verts_num);
    hasher.add_value(mesh.edges_num);
    hasher.add_value(mesh.faces_num);
    hasher.add_value(mesh.corners_num);
    for (const bDeformGroup &group : mesh.vertex_group_names) {
      hasher.add_string(group.name);
    }
    sig.meta_hash = hasher.digest();
  }

  for (const bke::Attribute &attr : mesh.attribute_storage.wrap()) {
    const StringRefNull name = attr.name();
    if (name.startswith(".select_") || name.startswith(".hide_") ||
        name.startswith(".uv_select"))
    {
      /* Selection and visibility in edit mode don't change the geometry. */
      continue;
    }
    const CPPType &type = bke::attribute_type_to_cpp_type(attr.data_type());
    Hasher id;
    if (bke::attribute_name_is_anonymous(name)) {
      /* Names of anonymous attributes (left over from geometry nodes) are generated for every
       * evaluation. */
      id.add_string(".a_");
    }
    else {
      id.add_string(name);
    }
    id.add_value(attr.domain());
    id.add_value(attr.data_type());
    if (const auto *array = std::get_if<bke::Attribute::ArrayData>(&attr.data())) {
      sig.layers.append(layer_signature(id.digest(),
                                        array->data,
                                        array->size,
                                        type.size,
                                        array->sharing_info.get(),
                                        LayerHashKind::Bytes));
    }
    else if (const auto *single = std::get_if<bke::Attribute::SingleData>(&attr.data())) {
      sig.layers.append(layer_signature(id.digest() ^ 1,
                                        single->value,
                                        1,
                                        type.size,
                                        single->sharing_info.get(),
                                        LayerHashKind::Bytes));
    }
  }

  auto add_custom_data = [&](const CustomData &data, const int64_t num, const int domain) {
    for (const CustomDataLayer &layer : Span(data.layers, data.totlayer)) {
      const eCustomDataType type = eCustomDataType(layer.type);
      LayerHashKind kind = LayerHashKind::Bytes;
      if (type == CD_MDEFORMVERT) {
        kind = LayerHashKind::DeformVerts;
      }
      else if (ELEM(type, CD_MDISPS, CD_GRID_PAINT_MASK)) {
        kind = LayerHashKind::Ignored;
      }
      Hasher id;
      id.add_string(layer.name);
      id.add_value(domain);
      id.add_value(type);
      sig.layers.append(layer_signature(
          id.digest(), layer.data, num, CustomData_sizeof(type), layer.sharing_info, kind));
      sig.layers.last().mapping_only = ELEM(
          type, CD_ORIGINDEX, CD_ORIGSPACE, CD_ORIGSPACE_MLOOP);
    }
  };
  add_custom_data(mesh.vert_data, mesh.verts_num, 0);
  add_custom_data(mesh.edge_data, mesh.edges_num, 1);
  add_custom_data(mesh.face_data, mesh.faces_num, 2);
  add_custom_data(mesh.corner_data, mesh.corners_num, 3);

  if (mesh.faces_num > 0) {
    sig.layers.append(layer_signature(0xFACE0FF5E7,
                                      mesh.face_offset_indices,
                                      mesh.faces_num + 1,
                                      sizeof(int),
                                      mesh.runtime->face_offsets_sharing_info,
                                      LayerHashKind::Bytes));
  }

  /* The order of attributes can differ between evaluations (e.g. when geometry nodes realize
   * instances), it doesn't matter for the result. */
  std::stable_sort(sig.layers.begin(),
                   sig.layers.end(),
                   [](const LayerSignature &a, const LayerSignature &b) {
                     return a.id_hash < b.id_hash;
                   });
  return sig;
}

static uint32_t material_session_uid(const Material *material)
{
  if (material == nullptr) {
    return 0;
  }
  return DEG_get_original_id(&material->id)->session_uid;
}

static InputSignature input_signature(const BooleanInputs &in)
{
  InputSignature sig;
  {
    Hasher hasher;
    hasher.add_value(in.operation);
    hasher.add_value(in.solver);
    hasher.add_value(in.material_mode);
    hasher.add_value(in.flag);
    hasher.add_value(in.debug);
    if (in.debug) {
      hasher.add_value(in.bm_flag);
    }
    if (in.solver == eBooleanModifierSolver_Float) {
      hasher.add_value(in.double_threshold);
    }
    hasher.add_value(int64_t(in.operands.size()));
    for (const BooleanOperandInput &operand : in.operands) {
      hasher.add_value(operand.totcol);
      hasher.add(operand.material_remap.data(), operand.material_remap.as_span().size_in_bytes());
      hasher.add(operand.transfer_remap.data(), operand.transfer_remap.as_span().size_in_bytes());
    }
    for (const Material *material : in.transfer_materials) {
      hasher.add_value(material_session_uid(material));
    }
    for (const Material *material : Span(in.mesh->mat, in.mesh->totcol)) {
      hasher.add_value(material_session_uid(material));
    }
    sig.settings_hash = hasher.digest();
  }

  sig.mesh = mesh_signature(*in.mesh);
  for (const BooleanOperandInput &operand : in.operands) {
    sig.operands.append(mesh_signature(*operand.mesh));
    sig.transforms.append(in.world_to_object * operand.object_to_world);
  }
  return sig;
}

static void signature_hash_ensure(InputSignature &sig)
{
  for (LayerSignature &layer : sig.mesh.layers) {
    layer_hash_ensure(layer);
  }
  for (MeshSignature &operand : sig.operands) {
    for (LayerSignature &layer : operand.layers) {
      layer_hash_ensure(layer);
    }
  }
}

static bool layer_equal(const LayerSignature &stored, LayerSignature &current)
{
  if (stored.id_hash != current.id_hash || stored.num != current.num ||
      stored.elem_size != current.elem_size || stored.kind != current.kind)
  {
    return false;
  }
  if (current.kind == LayerHashKind::Ignored) {
    return true;
  }
  if (current.sharing && current.sharing == stored.sharing && current.data == stored.data) {
    return true;
  }
  layer_hash_ensure(current);
  return stored.hashed && stored.content_hash == current.content_hash;
}

static bool mesh_signature_equal(const MeshSignature &stored,
                                 MeshSignature &current,
                                 const bool ignore_mapping = false)
{
  if (stored.meta_hash != current.meta_hash) {
    return false;
  }
  if (!ignore_mapping) {
    if (stored.layers.size() != current.layers.size()) {
      return false;
    }
    for (const int i : stored.layers.index_range()) {
      if (!layer_equal(stored.layers[i], current.layers[i])) {
        return false;
      }
    }
    return true;
  }
  int64_t i = 0;
  int64_t j = 0;
  while (true) {
    while (i < stored.layers.size() && stored.layers[i].mapping_only) {
      i++;
    }
    while (j < current.layers.size() && current.layers[j].mapping_only) {
      j++;
    }
    if (i == stored.layers.size() || j == current.layers.size()) {
      return i == stored.layers.size() && j == current.layers.size();
    }
    if (!layer_equal(stored.layers[i], current.layers[j])) {
      return false;
    }
    i++;
    j++;
  }
}

static bool transform_equal(const float4x4 &a, const float4x4 &b)
{
  /* Allow for floating point noise, e.g. from moving a parent of both objects. */
  const float *a_values = a.base_ptr();
  const float *b_values = b.base_ptr();
  for (const int i : IndexRange(16)) {
    const float tolerance = 1e-6f * std::max(1.0f, std::abs(a_values[i]));
    if (std::abs(a_values[i] - b_values[i]) > tolerance) {
      return false;
    }
  }
  return true;
}

static bool signature_equal(const InputSignature &stored,
                            InputSignature &current,
                            const bool ignore_mapping = false)
{
  if (stored.settings_hash != current.settings_hash ||
      stored.operands.size() != current.operands.size())
  {
    return false;
  }
  for (const int i : stored.transforms.index_range()) {
    if (!transform_equal(stored.transforms[i], current.transforms[i])) {
      return false;
    }
  }
  if (!mesh_signature_equal(stored.mesh, current.mesh, ignore_mapping)) {
    return false;
  }
  for (const int i : stored.operands.index_range()) {
    if (!mesh_signature_equal(stored.operands[i], current.operands[i], ignore_mapping)) {
      return false;
    }
  }
  return true;
}

/** After a match, take over the identity of the current data to make the next check cheap. */
static void signature_adopt_identity(InputSignature &stored, InputSignature &current)
{
  auto adopt = [](MeshSignature &dst, MeshSignature &src) {
    for (const int i : dst.layers.index_range()) {
      if (src.layers[i].sharing) {
        dst.layers[i].data = src.layers[i].data;
        dst.layers[i].sharing = std::move(src.layers[i].sharing);
      }
    }
  };
  adopt(stored.mesh, current.mesh);
  for (const int i : stored.operands.index_range()) {
    adopt(stored.operands[i], current.operands[i]);
  }
}

/** \} */

/* -------------------------------------------------------------------- */
/** \name Result Cache
 * \{ */

struct BooleanCacheKey {
  uint32_t object_uid = 0;
  int modifier_uid = 0;
  bool render = false;

  uint64_t hash() const
  {
    return get_default_hash(object_uid, modifier_uid, render);
  }
  friend bool operator==(const BooleanCacheKey &a, const BooleanCacheKey &b)
  {
    return a.object_uid == b.object_uid && a.modifier_uid == b.modifier_uid &&
           a.render == b.render;
  }
};

struct BooleanCacheEntry {
  /** Result without edit-mesh and materials, those come from the current input. */
  MeshOwner result;
  /** Inputs that produced #result. */
  InputSignature signature;
  /** Value of #BooleanCacheState::generation when the result was last confirmed. */
  uint64_t generation = 0;
  /** Sequence number of the inputs of #result, older results never replace newer ones. */
  uint64_t result_seq = 0;
  std::string error;
  std::string label;
  /** The last evaluation used #result although the inputs changed. */
  bool stale = false;
  /** Needs to be recomputed, but booleans it depends on are not finished yet. */
  bool waiting = false;
  int queued = 0;
  int running = 0;
  /**
   * A background result was stored and its object was tagged, but it was not evaluated yet.
   * Only used for progress reporting, the booleans depending on it are queued after that.
   */
  bool awaiting_eval = false;
  double awaiting_since = 0.0;
  /** Computed by a queued or running task right after the boolean before it in the stack. */
  int segment_pending = 0;

  bool busy() const
  {
    return waiting || queued > 0 || running > 0 || segment_pending > 0;
  }
};

/** A boolean computed by a task after the previous boolean in the same modifier stack. */
struct BooleanSegmentItem {
  BooleanCacheKey key;
  /** Without the mesh, that is the result of the previous boolean. */
  BooleanInputs inputs;
  std::string label;
  /** Only valid while the task is created. */
  const BooleanModifierData *bmd = nullptr;
};

struct BooleanAsyncTask {
  BooleanCacheKey key;
  uint64_t generation = 0;
  uint64_t seq = 0;
  uint64_t epoch = 0;
  InputSignature signature;
  BooleanInputs inputs;
  /** Label of the boolean that is currently computed. */
  std::string label;
  /**
   * Following booleans of the stack, computed one after the other with the result of the
   * previous one. The object only has to be re-evaluated once when all of them are done.
   */
  Vector<BooleanSegmentItem> segment;
};

struct BooleanCacheState {
  std::mutex mutex;
  Map<BooleanCacheKey, std::unique_ptr<BooleanCacheEntry>> entries;
  /** Tasks that did not start yet, owned. */
  Vector<BooleanAsyncTask *> queue;
  Vector<std::string> running_labels;
  Set<uint32_t> finished_objects;
  uint64_t generation = 1;
  uint64_t seq = 0;
  /** Incremented when the cache is cleared, invalidates running tasks. */
  uint64_t epoch = 0;
  /** Time a queued task was last replaced by newer inputs, which happens while dragging. */
  double last_replace_time = 0.0;
  int done = 0;
  std::atomic<bool> force_sync = false;
};

static BooleanCacheState &cache_state()
{
  /* Intentionally never destructed: it is cleared explicitly on exit. */
  static BooleanCacheState *state = new BooleanCacheState();
  return *state;
}

enum class EvalPolicy {
  /** Compute immediately. */
  Sync,
  /** Compute in the background, keep showing the last result. */
  Async,
  /** Keep the last result until recalculation is requested. */
  Frozen,
};

static bool in_edit_mode(const Depsgraph &depsgraph)
{
  const ViewLayer *view_layer = DEG_get_input_view_layer(&depsgraph);
  if (view_layer == nullptr || view_layer->basact == nullptr) {
    return false;
  }
  const Object *active = view_layer->basact->object;
  return active && (active->mode & OB_MODE_EDIT);
}

static EvalPolicy eval_policy(const ModifierEvalContext &ctx)
{
  if (G.background || cache_state().force_sync.load()) {
    return EvalPolicy::Sync;
  }
  if (ctx.flag & MOD_APPLY_RENDER) {
    return EvalPolicy::Sync;
  }
  const Depsgraph *depsgraph = ctx.depsgraph;
  /* Results of other depsgraphs (exporters, scripts, ...) must be correct immediately. Only the
   * active depsgraph is updated when a background result is ready. */
  if (depsgraph == nullptr || DEG_get_mode(depsgraph) == DAG_EVAL_RENDER ||
      !DEG_is_active(depsgraph))
  {
    return EvalPolicy::Sync;
  }
  const Scene *scene = DEG_get_input_scene(depsgraph);
  if (scene == nullptr) {
    return EvalPolicy::Sync;
  }
  switch (eSceneBooleanUpdateMode(scene->boolean_update_mode)) {
    case SCE_BOOLEAN_UPDATE_LIVE:
      return EvalPolicy::Sync;
    case SCE_BOOLEAN_UPDATE_MANUAL:
      return EvalPolicy::Frozen;
    case SCE_BOOLEAN_UPDATE_BACKGROUND:
      break;
  }
  if (in_edit_mode(*depsgraph)) {
    /* Don't start computing while editing, changes are picked up after leaving edit mode. */
    return EvalPolicy::Frozen;
  }
  return EvalPolicy::Async;
}

static BooleanCacheKey cache_key(const Object &ob_orig, const ModifierData &md, const bool render)
{
  return {ob_orig.id.session_uid, md.persistent_uid, render};
}

static BooleanCacheKey cache_key(const ModifierEvalContext &ctx, const ModifierData &md)
{
  const bool render = (ctx.flag & MOD_APPLY_RENDER) ||
                      (ctx.depsgraph && DEG_get_mode(ctx.depsgraph) == DAG_EVAL_RENDER);
  return cache_key(*DEG_get_original(ctx.object), md, render);
}

/** Copy of a result that can be stored in the cache. */
static Mesh *result_for_cache(const Mesh &result)
{
  Mesh *copy = mesh_snapshot(result);
  MEM_SAFE_DELETE(copy->mat);
  copy->totcol = 0;
  return copy;
}

static int64_t queued_task_index(const BooleanCacheState &state, const BooleanCacheKey &key)
{
  for (const int64_t i : state.queue.index_range()) {
    if (state.queue[i]->key == key) {
      return i;
    }
  }
  return -1;
}

static void segment_item_release_locked(BooleanCacheState &state, const BooleanCacheKey &key)
{
  if (std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(key)) {
    (*entry)->segment_pending = std::max((*entry)->segment_pending - 1, 0);
  }
}

static void queued_task_remove(BooleanCacheState &state,
                               const BooleanCacheKey &key,
                               BooleanCacheEntry &entry)
{
  const int64_t index = queued_task_index(state, key);
  if (index != -1) {
    for (const BooleanSegmentItem &item : state.queue[index]->segment) {
      segment_item_release_locked(state, item.key);
    }
    MEM_delete(state.queue[index]);
    state.queue.remove(index);
  }
  entry.queued = 0;
}

static void task_submit(BooleanCacheState &state,
                        const BooleanCacheKey &key,
                        BooleanCacheEntry &entry,
                        InputSignature &&signature,
                        BooleanInputs &&inputs,
                        Vector<BooleanSegmentItem> &&segment)
{
  /* Only the newest inputs matter, replace a task that did not start yet. */
  const int64_t index = queued_task_index(state, key);
  BooleanAsyncTask *task = index == -1 ? nullptr : state.queue[index];
  if (task == nullptr) {
    task = MEM_new<BooleanAsyncTask>(__func__);
    state.queue.append(task);
  }
  else {
    for (const BooleanSegmentItem &item : task->segment) {
      segment_item_release_locked(state, item.key);
    }
    state.last_replace_time = BLI_time_now_seconds();
  }
  for (BooleanSegmentItem &item : segment) {
    BooleanCacheEntry &item_entry = *state.entries.lookup_or_add_cb(
        item.key, []() { return std::make_unique<BooleanCacheEntry>(); });
    /* A task computing it on its own would use outdated inputs. */
    queued_task_remove(state, item.key, item_entry);
    item_entry.segment_pending++;
    item_entry.waiting = false;
    item.bmd = nullptr;
  }
  entry.queued = 1;
  task->key = key;
  task->generation = state.generation;
  task->seq = ++state.seq;
  task->epoch = state.epoch;
  task->signature = std::move(signature);
  task->inputs = std::move(inputs);
  task->label = entry.label;
  task->segment = std::move(segment);
}

static bool booleans_busy_recursive(const BooleanCacheState &state,
                                    const Object &ob,
                                    const ModifierData *stop_at,
                                    bool render,
                                    Set<const Object *> &visited,
                                    int depth);

/** Booleans that produce the operands of  bmd (directly or indirectly) are busy. */
static bool operands_busy(const BooleanCacheState &state,
                          const Object &host,
                          const BooleanModifierData &bmd,
                          const bool render,
                          Set<const Object *> &visited,
                          const int depth)
{
  if ((bmd.flag & eBooleanModifierFlag_Object) && bmd.object) {
    if (visited.add(bmd.object) &&
        booleans_busy_recursive(state, *bmd.object, nullptr, render, visited, depth))
    {
      return true;
    }
  }
  else if ((bmd.flag & eBooleanModifierFlag_Collection) && bmd.collection) {
    bool busy = false;
    FOREACH_COLLECTION_OBJECT_RECURSIVE_BEGIN (bmd.collection, operand_ob) {
      if (!busy && operand_ob != &host && visited.add(operand_ob)) {
        busy = booleans_busy_recursive(state, *operand_ob, nullptr, render, visited, depth);
      }
    }
    FOREACH_COLLECTION_OBJECT_RECURSIVE_END;
    return busy;
  }
  return false;
}

/**
 * A boolean of the object (before  stop_at), or a boolean producing one of their inputs, is
 * being recomputed.
 */
static bool booleans_busy_recursive(const BooleanCacheState &state,
                                    const Object &ob,
                                    const ModifierData *stop_at,
                                    const bool render,
                                    Set<const Object *> &visited,
                                    const int depth)
{
  if (depth > 32) {
    return false;
  }
  const Object &ob_orig = *DEG_get_original(&ob);
  for (const ModifierData &md : ob.modifiers) {
    if (&md == stop_at) {
      break;
    }
    if (md.type != eModifierType_Boolean || !(md.mode & eModifierMode_Realtime)) {
      continue;
    }
    const std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(
        cache_key(ob_orig, md, render));
    if (entry && (*entry)->busy()) {
      return true;
    }
    const BooleanModifierData &bmd = reinterpret_cast<const BooleanModifierData &>(md);
    if (operands_busy(state, ob, bmd, render, visited, depth + 1)) {
      return true;
    }
  }
  return false;
}

/**
 * Booleans this one depends on are still being recomputed: earlier in the stack, of the operands,
 * or further upstream.
 */
static bool upstream_busy(const BooleanCacheState &state,
                          const ModifierEvalContext &ctx,
                          const BooleanModifierData &bmd,
                          const bool render)
{
  Set<const Object *> visited;
  if (booleans_busy_recursive(state, *ctx.object, &bmd.modifier, render, visited, 0)) {
    return true;
  }
  return operands_busy(state, *ctx.object, bmd, render, visited, 0);
}

/**
 * The booleans directly following  bmd in the stack, which are computed together with it so
 * that the object only has to be re-evaluated once. Their operands are captured now.
 */
static Vector<BooleanSegmentItem> gather_segment(const BooleanModifierData &bmd,
                                                 const ModifierEvalContext &ctx,
                                                 const Mesh &mesh,
                                                 const BooleanCacheKey &key)
{
  Vector<BooleanSegmentItem> segment;
  const Scene *scene = DEG_get_evaluated_scene(ctx.depsgraph);
  const int required_mode = eModifierMode_Realtime |
                            ((ctx.object->mode & OB_MODE_EDIT) ? eModifierMode_Editmode : 0);
  const Object &ob_orig = *DEG_get_original(ctx.object);
  for (ModifierData *md = bmd.modifier.next; md; md = md->next) {
    if (!BKE_modifier_is_enabled(scene, md, required_mode)) {
      /* Skipped by the modifier stack as well. */
      continue;
    }
    if (md->type != eModifierType_Boolean) {
      break;
    }
    const BooleanModifierData &next = reinterpret_cast<const BooleanModifierData &>(*md);
    if (!(next.flag & eBooleanModifierFlag_Object)) {
      break;
    }
    BooleanSegmentItem item;
    if (!gather_inputs(next, ctx, mesh, item.inputs)) {
      break;
    }
    item.inputs.mesh.reset();
    item.key = cache_key(ob_orig, *md, key.render);
    item.label = fmt::format("{} > {}", BKE_id_name(ctx.object->id), md->name);
    item.bmd = &next;
    segment.append(std::move(item));
  }
  return segment;
}

/** Stop the segment before a boolean whose operands are still being recomputed. */
static void segment_trim_busy_locked(const BooleanCacheState &state,
                                     const ModifierEvalContext &ctx,
                                     const bool render,
                                     Vector<BooleanSegmentItem> &segment)
{
  for (const int64_t i : segment.index_range()) {
    Set<const Object *> visited;
    if (operands_busy(state, *ctx.object, *segment[i].bmd, render, visited, 0)) {
      segment.resize(i);
      return;
    }
  }
}

/** Turn a copy of a cached result into the modifier result for the current input. */
static Mesh *cached_result_finish(Mesh *result,
                                  const Mesh &input,
                                  const BooleanInputs &in,
                                  const ModifierEvalContext &ctx,
                                  ModifierData &md,
                                  const std::string &error)
{
  result_params_update(*result, input, in);
  if (!error.empty()) {
    BKE_modifier_set_error(ctx.object, &md, "%s", error.c_str());
  }
  return result;
}

static Mesh *evaluate_with_cache(BooleanModifierData &bmd,
                                 const ModifierEvalContext &ctx,
                                 Mesh &mesh,
                                 BooleanInputs &in)
{
  BooleanCacheState &state = cache_state();
  const EvalPolicy policy = eval_policy(ctx);
  const BooleanCacheKey key = cache_key(ctx, bmd.modifier);
  InputSignature signature = input_signature(in);

  if (!(ctx.flag & MOD_APPLY_USECACHE)) {
    /* One-off evaluations outside of the depsgraph (e.g. converting, or exporting an object with
     * some modifiers disabled) need the result right away. Their inputs usually differ from the
     * depsgraph's evaluation of the object: reuse a matching result, but leave the cache alone. */
    {
      std::unique_lock lock(state.mutex);
      if (const std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(key)) {
        if ((*entry)->result && signature_equal((*entry)->signature, signature)) {
          Mesh *result = BKE_mesh_copy_for_eval(*(*entry)->result);
          const std::string error = (*entry)->error;
          lock.unlock();
          return cached_result_finish(result, mesh, in, ctx, bmd.modifier, error);
        }
      }
    }
    std::string error;
    Mesh *result = compute_boolean(in, error);
    if (!error.empty()) {
      BKE_modifier_set_error(ctx.object, &bmd.modifier, "%s", error.c_str());
    }
    if (result == nullptr) {
      return &mesh;
    }
    result_params_update(*result, mesh, in);
    return result;
  }

  uint64_t generation;
  uint64_t seq;
  {
    std::unique_lock lock(state.mutex);
    BooleanCacheEntry &entry = *state.entries.lookup_or_add_cb(
        key, []() { return std::make_unique<BooleanCacheEntry>(); });
    entry.label = fmt::format("{} > {}", BKE_id_name(ctx.object->id), bmd.modifier.name);
    entry.awaiting_eval = false;

    if (entry.result && signature_equal(entry.signature, signature)) {
      /* The inputs did not change. */
      signature_adopt_identity(entry.signature, signature);
      entry.stale = false;
      entry.waiting = false;
      /* While booleans this one depends on are recomputed, its inputs may still change as part
       * of the same recalculation. Only consider it up to date afterwards, otherwise Manual mode
       * would freeze it before the recalculation reaches it. */
      if (policy != EvalPolicy::Frozen || !upstream_busy(state, ctx, bmd, key.render)) {
        entry.generation = state.generation;
      }
      queued_task_remove(state, key, entry);
      Mesh *result = BKE_mesh_copy_for_eval(*entry.result);
      const std::string error = entry.error;
      lock.unlock();
      return cached_result_finish(result, mesh, in, ctx, bmd.modifier, error);
    }

    if (key.render) {
      /* Final renders and exports usually have the same inputs as the viewport, reuse its result
       * when the inputs match. */
      const BooleanCacheKey viewport_key{key.object_uid, key.modifier_uid, false};
      const std::unique_ptr<BooleanCacheEntry> *viewport = state.entries.lookup_ptr(viewport_key);
      if (viewport && (*viewport)->result &&
          signature_equal((*viewport)->signature, signature, true))
      {
        signature_hash_ensure(signature);
        entry.result.reset(BKE_mesh_copy_for_eval(*(*viewport)->result));
        entry.signature = std::move(signature);
        entry.error = (*viewport)->error;
        entry.generation = state.generation;
        entry.result_seq = ++state.seq;
        entry.stale = false;
        entry.waiting = false;
        Mesh *result = BKE_mesh_copy_for_eval(*entry.result);
        const std::string error = entry.error;
        lock.unlock();
        return cached_result_finish(result, mesh, in, ctx, bmd.modifier, error);
      }
    }

    if (policy != EvalPolicy::Sync) {
      const bool frozen = policy == EvalPolicy::Frozen && entry.result &&
                          entry.generation >= state.generation;
      bool submit = false;
      if (frozen) {
        entry.waiting = false;
      }
      else if (upstream_busy(state, ctx, bmd, key.render)) {
        /* Computing now would use outdated inputs, this is evaluated again when the booleans it
         * depends on are finished. */
        entry.waiting = true;
        queued_task_remove(state, key, entry);
      }
      else {
        entry.waiting = false;
        submit = true;
      }
      entry.stale = entry.result != nullptr;
      Mesh *result = entry.result ? BKE_mesh_copy_for_eval(*entry.result) : nullptr;
      const std::string error = entry.error;
      lock.unlock();

      if (submit) {
        /* Gather the following booleans without holding the lock. */
        Vector<BooleanSegmentItem> segment = gather_segment(bmd, ctx, mesh, key);
        /* Keep the parameters needed for the result before the inputs are moved to the task. */
        BooleanInputs result_params;
        result_params.solver = in.solver;
        result_params.material_mode = in.material_mode;
        result_params.transfer_materials = in.transfer_materials;
        {
          std::scoped_lock submit_lock(state.mutex);
          if (std::unique_ptr<BooleanCacheEntry> *entry_ptr = state.entries.lookup_ptr(key)) {
            segment_trim_busy_locked(state, ctx, key.render, segment);
            task_submit(state,
                        key,
                        **entry_ptr,
                        std::move(signature),
                        std::move(in),
                        std::move(segment));
          }
        }
        in = std::move(result_params);
      }

      if (result == nullptr) {
        /* Nothing to show yet, use the input until the result is ready. */
        return &mesh;
      }
      return cached_result_finish(result, mesh, in, ctx, bmd.modifier, error);
    }

    queued_task_remove(state, key, entry);
    generation = state.generation;
    seq = ++state.seq;
  }

  /* Synchronous evaluation. */
  std::string error;
  Mesh *result = compute_boolean(in, error);
  signature_hash_ensure(signature);
  MeshOwner cached(result_for_cache(result ? *result : *in.mesh));
  {
    std::scoped_lock lock(state.mutex);
    if (std::unique_ptr<BooleanCacheEntry> *entry_ptr = state.entries.lookup_ptr(key)) {
      BooleanCacheEntry &entry = **entry_ptr;
      if (seq > entry.result_seq) {
        entry.result = std::move(cached);
        entry.signature = std::move(signature);
        entry.generation = generation;
        entry.result_seq = seq;
        entry.error = error;
        entry.stale = false;
        entry.waiting = false;
      }
    }
  }

  if (!error.empty()) {
    BKE_modifier_set_error(ctx.object, &bmd.modifier, "%s", error.c_str());
  }
  if (result == nullptr) {
    return &mesh;
  }
  result_params_update(*result, mesh, in);
  return result;
}

/** \} */

static Mesh *modify_mesh(ModifierData *md, const ModifierEvalContext *ctx, Mesh *mesh)
{
  BooleanModifierData *bmd = reinterpret_cast<BooleanModifierData *>(md);

  /* Return result for certain errors. */
  if (BMD_error_messages(ctx->object, md)) {
    return mesh;
  }

  BooleanInputs in;
  if (!gather_inputs(*bmd, *ctx, *mesh, in)) {
    return mesh;
  }

  if (in.solver == eBooleanModifierSolver_Float && !in.use_collection) {
    if (std::optional<Mesh *> quick = quick_boolean(*mesh, in)) {
      return *quick;
    }
  }

  if (ctx->flag & (MOD_APPLY_TO_ORIGINAL | MOD_APPLY_ORCO)) {
    /* One-off evaluations with different inputs, don't involve the cache. */
    std::string error;
    Mesh *result = compute_boolean(in, error);
    if (!error.empty()) {
      BKE_modifier_set_error(ctx->object, md, "%s", error.c_str());
    }
    if (result == nullptr) {
      return mesh;
    }
    result_params_update(*result, *mesh, in);
    return result;
  }

  return evaluate_with_cache(*bmd, *ctx, *mesh, in);
}

/* -------------------------------------------------------------------- */
/** \name Public API
 * \{ */

static void cache_clear_on_load(Main * /*bmain*/,
                                PointerRNA ** /*pointers*/,
                                const int /*pointers_num*/,
                                void * /*arg*/)
{
  MOD_boolean_cache_clear();
}

static void cache_clear_at_exit(void * /*user_data*/)
{
  MOD_boolean_cache_clear();
}

void MOD_boolean_cache_init()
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

void MOD_boolean_cache_clear()
{
  BooleanCacheState &state = cache_state();
  Map<BooleanCacheKey, std::unique_ptr<BooleanCacheEntry>> entries;
  Vector<BooleanAsyncTask *> queue;
  {
    std::scoped_lock lock(state.mutex);
    state.epoch++;
    entries = std::move(state.entries);
    queue = std::move(state.queue);
    state.entries.clear();
    state.queue.clear_and_shrink();
    state.running_labels.clear_and_shrink();
    state.finished_objects.clear();
    state.done = 0;
  }
  /* Free outside of the lock. */
  for (BooleanAsyncTask *task : queue) {
    MEM_delete(task);
  }
}

static bool object_has_boolean(const Object &ob)
{
  for (const ModifierData &md : ob.modifiers) {
    if (md.type == eModifierType_Boolean) {
      return true;
    }
  }
  return false;
}

void MOD_boolean_tag_all(Main &bmain)
{
  for (Object &ob : bmain.objects) {
    if (object_has_boolean(ob)) {
      DEG_id_tag_update(&ob.id, ID_RECALC_GEOMETRY);
    }
  }
}

void MOD_boolean_recalculate_request(Main &bmain)
{
  BooleanCacheState &state = cache_state();
  Set<uint32_t> object_uids;
  for (const Object &ob : bmain.objects) {
    object_uids.add(ob.id.session_uid);
  }
  Vector<std::unique_ptr<BooleanCacheEntry>> removed;
  {
    std::scoped_lock lock(state.mutex);
    state.generation++;
    /* Drop results of objects that were deleted. */
    state.entries.remove_if([&](auto item) {
      if (object_uids.contains(item.key.object_uid) || item.value->busy()) {
        return false;
      }
      removed.append(std::move(item.value));
      return true;
    });
  }
  removed.clear();
  MOD_boolean_tag_all(bmain);
}

void MOD_boolean_force_sync_set(const bool force_sync)
{
  cache_state().force_sync.store(force_sync);
}

static const BooleanCacheEntry *entry_find(const BooleanCacheState &state,
                                           const Object &ob,
                                           const ModifierData &md)
{
  const std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(
      cache_key(ob, md, false));
  return entry ? entry->get() : nullptr;
}

int MOD_boolean_stale_count(const Scene &scene)
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  if (state.entries.is_empty()) {
    return 0;
  }
  int count = 0;
  FOREACH_SCENE_OBJECT_BEGIN (const_cast<Scene *>(&scene), ob) {
    for (const ModifierData &md : ob->modifiers) {
      if (md.type != eModifierType_Boolean || !(md.mode & eModifierMode_Realtime)) {
        continue;
      }
      const BooleanCacheEntry *entry = entry_find(state, *ob, md);
      if (entry && entry->stale && !entry->busy()) {
        count++;
      }
    }
  }
  FOREACH_SCENE_OBJECT_END;
  return count;
}

bool MOD_boolean_is_stale(const Object &ob, const ModifierData &md)
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  const BooleanCacheEntry *entry = entry_find(state, ob, md);
  return entry && entry->stale && !entry->busy();
}

bool MOD_boolean_is_busy(const Object &ob, const ModifierData &md)
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  const BooleanCacheEntry *entry = entry_find(state, ob, md);
  return entry && entry->busy();
}

BooleanAsyncStatus MOD_boolean_async_status()
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  const double now = BLI_time_now_seconds();
  BooleanAsyncStatus status;
  for (const std::unique_ptr<BooleanCacheEntry> &entry : state.entries.values()) {
    const bool awaiting = entry->awaiting_eval && now - entry->awaiting_since < 2.0;
    status.busy += (entry->busy() || awaiting) ? 1 : 0;
  }
  if (status.busy == 0) {
    state.done = 0;
  }
  status.done = state.done;
  status.total = status.done + status.busy;
  if (!state.running_labels.is_empty()) {
    status.current = state.running_labels.last();
  }
  return status;
}

bool MOD_boolean_async_has_queued()
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  return !state.queue.is_empty();
}

double MOD_boolean_async_seconds_since_replace()
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  return BLI_time_now_seconds() - state.last_replace_time;
}

Vector<BooleanAsyncTask *> MOD_boolean_async_take(const int max_tasks)
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  Vector<BooleanAsyncTask *> tasks;
  while (!state.queue.is_empty() && tasks.size() < max_tasks) {
    BooleanAsyncTask *task = state.queue.first();
    state.queue.remove(0);
    if (std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(task->key)) {
      (*entry)->queued = 0;
      (*entry)->running++;
    }
    state.running_labels.append(task->label);
    tasks.append(task);
  }
  return tasks;
}

static void task_finish_locked(BooleanCacheState &state, const BooleanAsyncTask &task)
{
  if (task.epoch != state.epoch) {
    /* The task was abandoned, its counters were reset already. */
    return;
  }
  if (std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(task.key)) {
    (*entry)->running = std::max((*entry)->running - 1, 0);
  }
  const int64_t label_index = state.running_labels.first_index_of_try(task.label);
  if (label_index != -1) {
    state.running_labels.remove(label_index);
  }
}

/** Store a result computed by a task. 
eturn true when it was stored. */
static bool task_result_store_locked(BooleanCacheState &state,
                                     const BooleanAsyncTask &task,
                                     const BooleanCacheKey &key,
                                     MeshOwner &result,
                                     InputSignature &signature,
                                     const std::string &error)
{
  if (task.epoch != state.epoch) {
    return false;
  }
  state.done++;
  std::unique_ptr<BooleanCacheEntry> *entry_ptr = state.entries.lookup_ptr(key);
  if (entry_ptr == nullptr || task.seq <= (*entry_ptr)->result_seq) {
    /* A result for newer inputs exists already. */
    return false;
  }
  BooleanCacheEntry &entry = **entry_ptr;
  entry.result = std::move(result);
  entry.signature = std::move(signature);
  entry.generation = task.generation;
  entry.result_seq = task.seq;
  entry.error = error;
  entry.awaiting_eval = true;
  entry.awaiting_since = BLI_time_now_seconds();
  return true;
}

/** Compute a boolean, return the result as it is stored in the cache. */
static MeshOwner task_compute(const BooleanInputs &inputs, std::string &r_error)
{
  Mesh *result = compute_boolean(inputs, r_error);
  MeshOwner cached(result_for_cache(result ? *result : *inputs.mesh));
  if (result) {
    BKE_id_free(nullptr, result);
  }
  return cached;
}

void MOD_boolean_async_run(BooleanAsyncTask *task)
{
  BooleanCacheState &state = cache_state();

  /* The signature keeps the input arrays alive, hashing them here keeps the cost off the
   * main thread. */
  signature_hash_ensure(task->signature);
  std::string error;
  MeshOwner cached = task_compute(task->inputs, error);
  /* The input of the next boolean in the stack. */
  MeshOwner previous(BKE_mesh_copy_for_eval(*cached));

  bool any_stored;
  {
    std::scoped_lock lock(state.mutex);
    any_stored = task_result_store_locked(
        state, *task, task->key, cached, task->signature, error);
  }

  const BooleanInputs *previous_inputs = &task->inputs;
  for (BooleanSegmentItem &item : task->segment) {
    {
      std::scoped_lock lock(state.mutex);
      if (task->epoch != state.epoch) {
        break;
      }
      const int64_t label_index = state.running_labels.first_index_of_try(task->label);
      if (label_index != -1) {
        state.running_labels[label_index] = item.label;
      }
      task->label = item.label;
    }

    /* Give the input the parameters it has when the depsgraph evaluates the stack, so that its
     * signature matches. */
    Mesh *input = BKE_mesh_copy_for_eval(*previous);
    result_params_update(*input, *previous_inputs->mesh, *previous_inputs);
    input->runtime->edit_mesh.reset();
    item.inputs.mesh.reset(input);

    InputSignature signature = input_signature(item.inputs);
    signature_hash_ensure(signature);
    std::string item_error;
    MeshOwner item_cached = task_compute(item.inputs, item_error);
    previous.reset(BKE_mesh_copy_for_eval(*item_cached));

    {
      std::scoped_lock lock(state.mutex);
      if (task->epoch == state.epoch) {
        segment_item_release_locked(state, item.key);
      }
      any_stored |= task_result_store_locked(
          state, *task, item.key, item_cached, signature, item_error);
    }
    previous_inputs = &item.inputs;
  }

  {
    std::scoped_lock lock(state.mutex);
    if (any_stored && task->epoch == state.epoch) {
      state.finished_objects.add(task->key.object_uid);
    }
    task_finish_locked(state, *task);
  }
  /* Free inputs and outdated results outside of the lock. */
  previous.reset();
  MEM_delete(task);
}

void MOD_boolean_async_discard(BooleanAsyncTask *task)
{
  BooleanCacheState &state = cache_state();
  {
    std::scoped_lock lock(state.mutex);
    if (task->epoch == state.epoch) {
      for (const BooleanSegmentItem &item : task->segment) {
        segment_item_release_locked(state, item.key);
      }
    }
    task_finish_locked(state, *task);
    if (std::unique_ptr<BooleanCacheEntry> *entry = state.entries.lookup_ptr(task->key)) {
      (*entry)->stale = (*entry)->result != nullptr;
    }
  }
  MEM_delete(task);
}

Vector<uint32_t> MOD_boolean_async_take_finished_objects()
{
  BooleanCacheState &state = cache_state();
  std::scoped_lock lock(state.mutex);
  Vector<uint32_t> uids;
  for (const uint32_t uid : state.finished_objects) {
    uids.append(uid);
  }
  state.finished_objects.clear();
  return uids;
}

/**
 * Drop queued work and reset all progress state. Running tasks finish, but their results are
 * ignored and segments stop at the next boolean.
 */
static void async_reset(const bool mark_stale)
{
  BooleanCacheState &state = cache_state();
  Vector<BooleanAsyncTask *> queue;
  {
    std::scoped_lock lock(state.mutex);
    state.epoch++;
    state.running_labels.clear();
    queue = std::move(state.queue);
    state.queue.clear();
    for (std::unique_ptr<BooleanCacheEntry> &entry : state.entries.values()) {
      if (mark_stale && entry->busy()) {
        /* The last result stays visible, but it is out of date. */
        entry->stale = entry->result != nullptr;
      }
      entry->waiting = false;
      entry->queued = 0;
      entry->running = 0;
      entry->segment_pending = 0;
      entry->awaiting_eval = false;
    }
    state.done = 0;
  }
  for (BooleanAsyncTask *task : queue) {
    MEM_delete(task);
  }
}

void MOD_boolean_async_abandon()
{
  async_reset(false);
}

void MOD_boolean_async_cancel()
{
  async_reset(true);
}

/** \} */

static void required_data_mask(ModifierData * /*md*/, CustomData_MeshMasks *r_cddata_masks)
{
  r_cddata_masks->vmask |= CD_MASK_MDEFORMVERT;
  r_cddata_masks->fmask |= CD_MASK_MTFACE;
}

static void panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  layout.prop(ptr, "operation", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  layout.use_property_split_set(true);

  layout.prop(ptr, "operand_type", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  if (RNA_enum_get(ptr, "operand_type") == eBooleanModifierFlag_Object) {
    layout.prop(ptr, "object", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  else {
    layout.prop(ptr, "collection", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  layout.prop(ptr, "solver", ui::ITEM_R_EXPAND, std::nullopt, ICON_NONE);

  modifier_error_message_draw(layout, ptr);

  const Object *ob = reinterpret_cast<const Object *>(ptr->owner_id);
  const ModifierData *md = static_cast<const ModifierData *>(ptr->data);
  if (ob && md) {
    if (MOD_boolean_is_busy(*ob, *md)) {
      layout.label(IFACE_("Updating in the background..."), ICON_TIME);
    }
    else if (MOD_boolean_is_stale(*ob, *md)) {
      ui::Layout &row = layout.row(true);
      row.label(IFACE_("Result is out of date"), ICON_ERROR);
      row.op("OBJECT_OT_booleans_recalculate", IFACE_("Recalculate"), ICON_FILE_REFRESH);
    }
  }
}

static void solver_options_panel_draw(const bContext * /*C*/, Panel *panel)
{
  ui::Layout &layout = *panel->layout;
  PointerRNA *ptr = modifier_panel_get_property_pointers(panel, nullptr);

  const bool use_exact = RNA_enum_get(ptr, "solver") == eBooleanModifierSolver_Mesh_Arr;
  const bool use_manifold = RNA_enum_get(ptr, "solver") == eBooleanModifierSolver_Manifold;

  layout.use_property_split_set(true);

  ui::Layout &col = layout.column(true);
  if (use_exact) {
    col.prop(ptr, "material_mode", UI_ITEM_NONE, IFACE_("Materials"), ICON_NONE);
    /* When operand is collection, we always use_self. */
    if (RNA_enum_get(ptr, "operand_type") == eBooleanModifierFlag_Object) {
      col.prop(ptr, "use_self", UI_ITEM_NONE, std::nullopt, ICON_NONE);
    }
    col.prop(ptr, "use_hole_tolerant", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
  else if (use_manifold) {
    col.prop(ptr, "material_mode", UI_ITEM_NONE, IFACE_("Materials"), ICON_NONE);
  }
  else {
    col.prop(ptr, "double_threshold", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }

  if (G.debug) {
    col.prop(ptr, "debug_options", UI_ITEM_NONE, std::nullopt, ICON_NONE);
  }
}

static void panel_register(ARegionType *region_type)
{
  PanelType *panel = modifier_panel_register(region_type, eModifierType_Boolean, panel_draw);
  modifier_subpanel_register(
      region_type, "solver_options", "Solver Options", nullptr, solver_options_panel_draw, panel);
}

ModifierTypeInfo modifierType_Boolean = {
    /*idname*/ "Boolean",
    /*name*/ N_("Boolean"),
    /*struct_name*/ "BooleanModifierData",
    /*struct_size*/ sizeof(BooleanModifierData),
    /*srna*/ &RNA_BooleanModifier,
    /*type*/ ModifierTypeType::Nonconstructive,
    /*flags*/
    (eModifierTypeFlag_AcceptsMesh | eModifierTypeFlag_SupportsEditmode),
    /*icon*/ ICON_MOD_BOOLEAN,

    /*copy_data*/ BKE_modifier_copydata_generic,

    /*deform_verts*/ nullptr,
    /*deform_matrices*/ nullptr,
    /*deform_verts_EM*/ nullptr,
    /*deform_matrices_EM*/ nullptr,
    /*modify_mesh*/ modify_mesh,
    /*modify_geometry_set*/ nullptr,

    /*init_data*/ init_data,
    /*required_data_mask*/ required_data_mask,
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
