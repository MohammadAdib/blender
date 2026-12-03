/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup modifiers
 */

#pragma once

#include "BLI_vector.hh"

namespace blender {

/** Free cached fillet results when loading files and on exit. */
void MOD_fillet_cache_init();
void MOD_fillet_cache_clear();

/**
 * Objects whose fillet showed an outdated result during a transform (recomputing on every step
 * would make it stutter). They need a geometry update once the transform ends.
 */
Vector<uint32_t> MOD_fillet_take_outdated_objects();

}  // namespace blender
