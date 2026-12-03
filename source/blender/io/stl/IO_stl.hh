/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup stl
 */

#pragma once

#include <string>
#include <utility>

#include "BLI_path_utils.hh"
#include "BLI_vector.hh"

#include "DEG_depsgraph.hh"

#include "DNA_ID.h"

#include "IO_orientation.hh"

namespace blender {

struct Mesh;
struct Object;
struct bContext;
struct ReportList;

struct STLImportParams {
  /** Full path to the source STL file to import. */
  char filepath[FILE_MAX] = "";
  eIOAxis forward_axis = IO_AXIS_Y;
  eIOAxis up_axis = IO_AXIS_Z;
  bool use_facet_normal = false;
  bool use_scene_unit = false;
  float global_scale = 1.0f;
  bool use_mesh_validate = true;

  ReportList *reports = nullptr;
};

struct STLExportParams {
  /** Full path to the to-be-saved STL file. */
  char filepath[FILE_MAX] = "";
  eIOAxis forward_axis = IO_AXIS_Y;
  eIOAxis up_axis = IO_AXIS_Z;
  float global_scale = 1.0f;
  bool export_selected_objects = false;
  bool use_scene_unit = false;
  bool apply_modifiers = true;
  /** Don't apply the Mirror modifiers of exported objects (other modifiers are applied). */
  bool ignore_mirror = false;
  eEvaluationMode evaluation_mode = DAG_EVAL_VIEWPORT;
  bool ascii_format = false;
  bool use_batch = false;
  char collection[MAX_ID_NAME - 2] = "";
  /**
   * When not empty, export these (original) objects, each to its own file, instead of the
   * objects of the scene or collection.
   */
  Vector<std::pair<Object *, std::string>> object_files;
  /** Optionally filled with the (original) objects that were exported. */
  Vector<Object *> *r_exported_objects = nullptr;

  ReportList *reports = nullptr;
};

void STL_import(bContext *C, const STLImportParams *import_params);
void STL_export(bContext *C, const STLExportParams *export_params);

Mesh *STL_import_mesh(const STLImportParams *import_params);

}  // namespace blender
