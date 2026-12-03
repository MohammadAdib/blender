/* SPDX-FileCopyrightText: 2019 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

/** \file
 * \ingroup bke
 */

#include <optional>

#include "BLI_bounds_types.hh"
#include "BLI_math_matrix_types.hh"

namespace blender {

struct Main;
struct Mesh;
struct MirrorModifierData;
struct Object;

/** Runtime data of an evaluated Mirror modifier (#ModifierData::runtime). */
struct MirrorModifierRuntime {
  /** Bounds of the mesh the modifier received, e.g. to draw the bounds of each mirrored copy. */
  std::optional<Bounds<float3>> input_bounds;
};

Mesh *BKE_mesh_mirror_bisect_on_mirror_plane_for_modifier(MirrorModifierData *mmd,
                                                          const Mesh *mesh,
                                                          int axis,
                                                          const float plane_co[3],
                                                          float plane_no[3]);

void BKE_mesh_mirror_apply_mirror_on_axis(Main *bmain, Mesh *mesh, int axis, float dist);

/**
 * World space matrix of the space the mirror modifier mirrors in: the world origin for "Global",
 * the mirror object, or none to mirror in the object's own space.
 */
std::optional<float4x4> BKE_mesh_mirror_modifier_space(const MirrorModifierData &mmd);

/**
 * \warning This should _not_ be used to modify original meshes since
 * it doesn't handle shape-keys, use #BKE_mesh_mirror_apply_mirror_on_axis instead.
 */
Mesh *BKE_mesh_mirror_apply_mirror_on_axis_for_modifier(MirrorModifierData *mmd,
                                                        Object *ob,
                                                        const Mesh *mesh,
                                                        int axis,
                                                        bool use_correct_order_on_merge,
                                                        int **r_vert_merge_map,
                                                        int *r_vert_merge_map_len);

}  // namespace blender
