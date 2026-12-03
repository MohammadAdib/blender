/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup stl
 */

#include <memory>

#include "BKE_context.hh"
#include "BKE_customdata.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_mesh_runtime.hh"
#include "BKE_mesh_wrapper.hh"
#include "BKE_object.hh"
#include "BKE_object_types.hh"
#include "BKE_report.hh"
#include "BKE_scene.hh"

#include "BLI_listbase_iterator.hh"
#include "BLI_string.hh"
#include "BLI_string_utils.hh"

#include "DEG_depsgraph.hh"
#include "DEG_depsgraph_query.hh"

#include "DNA_layer_types.h"
#include "DNA_mesh_types.h"
#include "DNA_modifier_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"

#include "ED_util.hh"

#include "BLI_math_matrix_c.hh"
#include "BLI_math_rotation_c.hh"
#include "BLI_math_vector.hh"
#include "BLI_math_vector_types.hh"

#include "IO_mesh_utils.hh"
#include "IO_stl.hh"

#include "stl_data.hh"
#include "stl_export.hh"
#include "stl_export_writer.hh"

#include "CLG_log.h"

namespace blender {

static CLG_LogRef LOG = {"io.stl"};

namespace io::stl {

static std::unique_ptr<FileWriter> open_writer(const char *filepath,
                                               const STLExportParams &export_params)
{
  try {
    return std::make_unique<FileWriter>(filepath, export_params.ascii_format);
  }
  catch (const std::runtime_error &ex) {
    CLOG_ERROR(&LOG, "Error: %s", ex.what());
    BKE_reportf(export_params.reports, RPT_ERROR, "STL Export: Cannot open file '%s'", filepath);
    return nullptr;
  }
}

/**
 * Evaluate the object's modifier stack again, without its Mirror modifiers. Other objects (e.g.
 * boolean operands) keep their evaluated geometry, including their mirror modifiers.
 * \return null when the object has no enabled Mirror modifier.
 */
static Mesh *mesh_without_mirror_modifiers(Depsgraph *depsgraph, Object *obj_eval)
{
  constexpr ModifierMode enabled_modes = ModifierMode(eModifierMode_Realtime |
                                                      eModifierMode_Render);
  Vector<std::pair<ModifierData *, ModifierMode>> disabled;
  for (ModifierData &md : obj_eval->modifiers) {
    if (md.type == eModifierType_Mirror && (md.mode & enabled_modes)) {
      disabled.append({&md, md.mode});
      md.mode = ModifierMode(md.mode & ~enabled_modes);
    }
  }
  if (disabled.is_empty()) {
    return nullptr;
  }
  /* Evaluate from the original mesh data: the evaluated object's data is the final result. */
  Object object_for_eval = dna::shallow_copy(*obj_eval);
  bke::ObjectRuntime runtime = *obj_eval->runtime;
  object_for_eval.runtime = &runtime;
  if (runtime.data_orig != nullptr) {
    object_for_eval.data = runtime.data_orig;
  }
  const Scene *scene_eval = DEG_get_evaluated_scene(depsgraph);
  Mesh *mesh = bke::mesh_create_eval_final(
      depsgraph, scene_eval, &object_for_eval, &CD_MASK_MESH);
  for (const auto &[md, mode] : disabled) {
    md->mode = mode;
  }
  return mesh;
}

static void write_object(FileWriter &writer,
                         Depsgraph *depsgraph,
                         Object *obj_eval,
                         float scene_unit_scale,
                         const STLExportParams &export_params)
{
  MeshCoerceForExport coerce;
  const Mesh *mesh = mesh_coerce_for_export_setup(
      coerce, depsgraph, obj_eval, export_params.apply_modifiers);

  Mesh *mesh_unmirrored = nullptr;
  if (export_params.apply_modifiers && export_params.ignore_mirror) {
    mesh_unmirrored = mesh_without_mirror_modifiers(depsgraph, obj_eval);
    if (mesh_unmirrored) {
      /* A Subdivision Surface modifier at the end of the stack is only applied on request. The
       * subdivided mesh is owned by the unmirrored mesh. */
      mesh = BKE_mesh_wrapper_ensure_subdivision(mesh_unmirrored);
    }
  }

  /* Ensure data exists if currently in edit mode. */
  BKE_mesh_wrapper_ensure_mdata(const_cast<Mesh *>(mesh));

  /* Calculate transform. */
  float global_scale = export_params.global_scale * scene_unit_scale;
  float axes_transform[3][3];
  unit_m3(axes_transform);
  float xform[4][4];
  /* +Y-forward and +Z-up are the default Blender axis settings. */
  mat3_from_axis_conversion(
      export_params.forward_axis, export_params.up_axis, IO_AXIS_Y, IO_AXIS_Z, axes_transform);
  mul_m4_m3m4(xform, axes_transform, obj_eval->object_to_world().ptr());
  /* mul_m4_m3m4 does not transform last row of obmat, i.e. location data. */
  mul_v3_m3v3(xform[3], axes_transform, obj_eval->object_to_world().location());
  xform[3][3] = obj_eval->object_to_world()[3][3];

  const bool mirrored = is_negative_m4(xform);

  /* Write triangles. */
  const Span<float3> positions = mesh->vert_positions();
  const Span<int> corner_verts = mesh->corner_verts();
  for (const int3 &tri : mesh->corner_tris()) {
    PackedTriangle data{};
    for (int i = 0; i < 3; i++) {
      /* Reverse face order for mirrored objects. */
      int idx = mirrored ? 2 - i : i;
      float3 pos = positions[corner_verts[tri[idx]]];
      mul_m4_v3(xform, pos);
      pos *= global_scale;
      data.vertices[i] = pos;
    }
    data.normal = math::normal_tri(data.vertices[0], data.vertices[1], data.vertices[2]);
    writer.write_triangle(data);
  }

  if (mesh_unmirrored) {
    BKE_id_free(nullptr, mesh_unmirrored);
  }

  if (export_params.r_exported_objects) {
    export_params.r_exported_objects->append(DEG_get_original(obj_eval));
  }
}

void export_frame(Depsgraph *depsgraph,
                  float scene_unit_scale,
                  const STLExportParams &export_params)
{
  /* Explicitly given objects, each to its own file. */
  if (!export_params.object_files.is_empty()) {
    for (const auto &[object, filepath] : export_params.object_files) {
      Object *obj_eval = DEG_get_evaluated(depsgraph, object);
      if (obj_eval == nullptr || obj_eval->type != OB_MESH) {
        continue;
      }
      if (!DEG_is_evaluated(obj_eval) || BKE_object_get_evaluated_mesh(obj_eval) == nullptr) {
        /* Hidden or not in the view layer: don't replace the file with an empty one. */
        BKE_reportf(export_params.reports,
                    RPT_WARNING,
                    "STL Export: '%s' is not visible, skipped",
                    object->id.name + 2);
        continue;
      }
      std::unique_ptr<FileWriter> writer = open_writer(filepath.c_str(), export_params);
      if (!writer) {
        return;
      }
      write_object(*writer, depsgraph, obj_eval, scene_unit_scale, export_params);
    }
    return;
  }

  std::unique_ptr<FileWriter> writer;

  /* If not exporting in batch, create single writer for all objects. */
  if (!export_params.use_batch) {
    writer = open_writer(export_params.filepath, export_params);
    if (!writer) {
      return;
    }
  }

  DEGObjectIterSettings deg_iter_settings{};
  deg_iter_settings.depsgraph = depsgraph;
  deg_iter_settings.flags = DEG_ITER_OBJECT_FLAG_LINKED_DIRECTLY |
                            DEG_ITER_OBJECT_FLAG_LINKED_VIA_SET | DEG_ITER_OBJECT_FLAG_VISIBLE |
                            DEG_ITER_OBJECT_FLAG_DUPLI;

  DEG_OBJECT_ITER_BEGIN (&deg_iter_settings, object) {
    if (object->type != OB_MESH) {
      continue;
    }

    if (export_params.export_selected_objects && !(object->base_flag & BASE_SELECTED)) {
      continue;
    }

    /* If exporting in batch, create writer for each iteration over objects. */
    if (export_params.use_batch) {
      /* Get object name by skipping initial "OB" prefix. */
      char object_name[sizeof(object->id.name) - 2];
      STRNCPY(object_name, object->id.name + 2);
      BLI_path_make_safe_filename(object_name);
      /* Replace spaces with underscores. */
      BLI_string_replace_char(object_name, ' ', '_');

      /* Include object name in the exported file name. */
      char filepath[FILE_MAX];
      STRNCPY(filepath, export_params.filepath);
      /* When basename is just ".stl", regular path functions would
       * treat it as a hidden file called ".stl". Remove the extension
       * before trying to add a suffix. */
      const char *basename = BLI_path_basename(filepath);
      if (basename != nullptr && BLI_strcasecmp(basename, ".stl") == 0) {
        *const_cast<char *>(basename) = '\0';
      }

      BLI_path_suffix(filepath, FILE_MAX, object_name, "");
      /* Make sure we have `.stl` extension (case insensitive). */
      if (!BLI_path_extension_check(filepath, ".stl")) {
        BLI_path_extension_ensure(filepath, FILE_MAX, ".stl");
      }

      writer = open_writer(filepath, export_params);
      if (!writer) {
        return;
      }
    }

    Object *obj_eval = DEG_get_evaluated(depsgraph, object);
    write_object(*writer, depsgraph, obj_eval, scene_unit_scale, export_params);
  }
  DEG_OBJECT_ITER_END;
}

void exporter_main(bContext *C, const STLExportParams &export_params)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  ViewLayer *view_layer = CTX_data_view_layer(C);

  if (ED_editors_flush_edits(bmain)) {
    /* Edit mode changes were written to the original meshes without updating their evaluated
     * copies, which are exported without modifiers and evaluated again for Ignore Mirror. */
    for (Object &ob : bmain->objects) {
      if (ob.type == OB_MESH && (ob.mode & OB_MODE_EDIT)) {
        DEG_id_tag_update(static_cast<ID *>(ob.data), ID_RECALC_GEOMETRY_ALL_MODES);
      }
    }
  }

  Depsgraph *depsgraph = nullptr;
  bool owns_depsgraph = false;
  if (export_params.collection[0] || export_params.evaluation_mode == DAG_EVAL_RENDER) {
    depsgraph = DEG_graph_new(bmain, scene, view_layer, export_params.evaluation_mode);
    owns_depsgraph = true;

    if (export_params.collection[0]) {
      Collection *collection = reinterpret_cast<Collection *>(
          BKE_libblock_find_name(bmain, ID_GR, export_params.collection));
      if (!collection) {
        BKE_reportf(export_params.reports,
                    RPT_ERROR,
                    "STL Export: Unable to find collection '%s'",
                    export_params.collection);

        DEG_graph_free(depsgraph);
        return;
      }

      DEG_graph_build_from_collection(depsgraph, collection);
    }
    else {
      DEG_graph_build_from_view_layer(depsgraph);
    }
    BKE_scene_graph_update_tagged(depsgraph, bmain);
  }
  else {
    /* Objects as they appear in the viewport: its depsgraph is evaluated already, reusing it
     * avoids evaluating every modifier (e.g. many booleans) again. */
    depsgraph = CTX_data_ensure_evaluated_depsgraph(C);
  }

  float scene_unit_scale = 1.0f;
  if ((scene->unit.system != USER_UNIT_NONE) && export_params.use_scene_unit) {
    scene_unit_scale = scene->unit.scale_length;
  }

  export_frame(depsgraph, scene_unit_scale, export_params);

  if (owns_depsgraph) {
    DEG_graph_free(depsgraph);
  }
}

}  // namespace io::stl
}  // namespace blender
