/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup modifiers
 *
 * Result cache and asynchronous evaluation for the Boolean modifier.
 *
 * Every Boolean modifier remembers its last result together with a signature of its inputs
 * (input mesh, operand meshes, relative transforms, settings). When the inputs are unchanged the
 * cached result is reused instead of recomputing the boolean.
 *
 * Depending on #Scene::boolean_update_mode, booleans whose inputs did change are either computed
 * immediately (blocking, like stock Blender), computed in a background job while the last result
 * stays visible, or kept as they are until explicitly recalculated.
 *
 * Final renders, "Apply", non-active depsgraphs and background mode always compute synchronously.
 */

#pragma once

#include <string>

#include "BLI_vector.hh"

namespace blender {

struct Main;
struct ModifierData;
struct Object;
struct Scene;

/** Register file-load and exit handlers that free the cache. Call once from the main thread. */
void MOD_boolean_cache_init();

/** Free all cached results and pending work. */
void MOD_boolean_cache_clear();

/**
 * Request that every out-of-date Boolean modifier is recomputed (also in Manual mode),
 * drop cache entries of objects that no longer exist and tag all objects using booleans.
 */
void MOD_boolean_recalculate_request(Main &bmain);

/** Tag every object that has a Boolean modifier for a geometry update. */
void MOD_boolean_tag_all(Main &bmain);

/** While enabled, all Boolean modifiers are evaluated synchronously, ignoring the update mode. */
void MOD_boolean_force_sync_set(bool force_sync);

/** Number of Boolean modifiers in the scene that show an out-of-date result and are idle. */
int MOD_boolean_stale_count(const Scene &scene);

/** The modifier shows an out-of-date result (it is not being recomputed). */
bool MOD_boolean_is_stale(const Object &ob, const ModifierData &md);
/** The modifier is queued, being computed or waiting for booleans it depends on. */
bool MOD_boolean_is_busy(const Object &ob, const ModifierData &md);

/* -------------------------------------------------------------------- */
/** \name Background Evaluation
 *
 * Used by the job that computes booleans off the main thread.
 * \{ */

struct BooleanAsyncTask;

struct BooleanAsyncStatus {
  /** Booleans computed since the queue was last idle. */
  int done = 0;
  /** `done` plus queued, running and waiting booleans. */
  int total = 0;
  /** Booleans that are queued, being computed or waiting for booleans they depend on. */
  int busy = 0;
  /** Label of a boolean that is currently being computed ("Object > Modifier"). */
  std::string current;
};

BooleanAsyncStatus MOD_boolean_async_status();

/** There is queued work (waiting entries are not counted, they are not runnable yet). */
bool MOD_boolean_async_has_queued();
/**
 * Seconds since a queued task was last replaced by newer inputs. That happens while the user
 * drags, computing is postponed until the inputs settle.
 */
double MOD_boolean_async_seconds_since_replace();

/** Take up to `max_tasks` queued tasks, marking them as running. */
Vector<BooleanAsyncTask *> MOD_boolean_async_take(int max_tasks);
/** Compute the task and store its result in the cache. Thread-safe, frees the task. */
void MOD_boolean_async_run(BooleanAsyncTask *task);
/** Return a taken task without running it (e.g. when the job is stopped). Frees the task. */
void MOD_boolean_async_discard(BooleanAsyncTask *task);

/** Session UIDs of original objects whose booleans finished since the last call. */
Vector<uint32_t> MOD_boolean_async_take_finished_objects();

/**
 * Stop updating: drop all queued work and ignore the results of running tasks. The last results
 * stay visible and are marked as out of date.
 */
void MOD_boolean_async_cancel();
/**
 * Drop all queued work and ignore the results of running tasks, used before computing everything
 * synchronously.
 */
void MOD_boolean_async_abandon();

/** \} */

}  // namespace blender
