/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup edobj
 *
 * Background evaluation of Boolean modifiers: a job computes queued booleans off the main
 * thread, finished results are swapped in by tagging their objects for a (cheap) re-evaluation.
 */

#include <algorithm>

#include "BLI_lazy_threading.hh"
#include "BLI_string.hh"
#include "BLI_task.hh"
#include "BLI_threads.hh"
#include "BLI_time.hh"
#include "BLI_timer.hh"

#include "DNA_layer_types.h"
#include "DNA_object_types.h"
#include "DNA_scene_types.h"
#include "DNA_windowmanager_types.h"

#include "BKE_context.hh"
#include "BKE_global.hh"
#include "BKE_lib_id.hh"
#include "BKE_main.hh"
#include "BKE_report.hh"

#include "DEG_depsgraph.hh"

#include "RNA_access.hh"

#include "MOD_boolean.hh"
#include "MOD_fillet.hh"

#include "ED_object.hh"
#include "ED_screen.hh"

#include "WM_api.hh"
#include "WM_types.hh"

#include "MEM_guardedalloc.h"

#include "object_intern.hh"

namespace blender::ed::object {

/** Only its address is used, as owner of the job and timer identifier. */
static const char boolean_job_owner = 0;

/** Wait this long after the inputs last changed while dragging, before computing. */
static constexpr double boolean_settle_time = 0.15;
/**
 * Keep the job alive this long without work: finishing a boolean often queues the booleans that
 * depend on it, after the main thread updated the depsgraph.
 */
static constexpr double boolean_job_linger_time = 1.0;
static constexpr double boolean_timer_interval = 0.1;

static void boolean_results_publish()
{
  Main *bmain = G_MAIN;
  const Vector<uint32_t> object_uids = MOD_boolean_async_take_finished_objects();
  if (bmain == nullptr || object_uids.is_empty()) {
    return;
  }
  for (const uint32_t uid : object_uids) {
    if (ID *id = BKE_libblock_find_session_uid(bmain, ID_OB, uid)) {
      DEG_id_tag_update(id, ID_RECALC_GEOMETRY);
    }
  }
  WM_main_add_notifier(NC_OBJECT | ND_MODIFIER, nullptr);
}

/**
 * Run  function in a task arena of its own with low priority:
 * - The main thread never executes boolean work while it waits for its own parallel tasks (e.g.
 *   depsgraph evaluation or drawing). With a shared arena it can pick up such a task and be stuck
 *   computing a boolean, freezing the interface.
 * - Threads prefer the work of the interface over computing booleans.
 */
template<typename Fn> static void boolean_arena_execute(const int workers_num, const Fn &function)
{
#ifdef WITH_TBB
  static tbb::task_arena arena(workers_num, 1, tbb::task_arena::priority::low);
  lazy_threading::send_hint();
  lazy_threading::ReceiverIsolation isolation;
  arena.execute(function);
#else
  UNUSED_VARS(workers_num);
  function();
#endif
}

static void boolean_job_startjob(void * /*customdata*/, wmJobWorkerStatus *worker_status)
{
  /* Booleans can use a lot of memory, don't compute too many at once. Also leave threads for the
   * interface. */
  const int workers_num = std::clamp(BLI_system_thread_count() / 2, 1, 8);

  double idle_start = BLI_time_now_seconds();
  while (!worker_status->stop) {
    if (!MOD_boolean_async_has_queued()) {
      if (BLI_time_now_seconds() - idle_start > boolean_job_linger_time) {
        break;
      }
      BLI_time_sleep_ms(10);
      continue;
    }
    if (MOD_boolean_async_seconds_since_replace() < boolean_settle_time) {
      BLI_time_sleep_ms(10);
      continue;
    }
    /* Each worker takes the next task when done, so a slow boolean doesn't hold up others. */
    boolean_arena_execute(workers_num, [&]() {
      threading::parallel_for(IndexRange(workers_num), 1, [&](const IndexRange range) {
        for ([[maybe_unused]] const int64_t worker : range) {
          while (!worker_status->stop &&
                 MOD_boolean_async_seconds_since_replace() >= boolean_settle_time)
          {
            Vector<BooleanAsyncTask *> tasks = MOD_boolean_async_take(1);
            if (tasks.is_empty()) {
              break;
            }
            MOD_boolean_async_run(tasks.first());

            const BooleanAsyncStatus status = MOD_boolean_async_status();
            worker_status->progress = status.total > 0 ?
                                          float(status.done) / float(status.total) :
                                          1.0f;
            worker_status->do_update = true;
          }
        }
      });
    });
    idle_start = BLI_time_now_seconds();
  }

  if (worker_status->stop) {
    /* Canceled by the user: keep the last results, they are marked as out of date. */
    MOD_boolean_async_cancel();
  }
}

static void boolean_job_update(void * /*customdata*/)
{
  boolean_results_publish();
}

static void boolean_job_endjob(void * /*customdata*/)
{
  boolean_results_publish();
  WM_main_add_notifier(NC_OBJECT | ND_MODIFIER, nullptr);
}

static bool boolean_job_exists(wmWindowManager *wm)
{
  return WM_jobs_customdata_from_type(wm, &boolean_job_owner, WM_JOB_TYPE_BOOLEAN_ASYNC) !=
         nullptr;
}

/** The job keeps no data of its own, but needs custom-data to be found again. */
struct BooleanJobData {
  char unused = 0;
};

static void boolean_job_free(void *customdata)
{
  MEM_delete(static_cast<BooleanJobData *>(customdata));
}

static void boolean_job_start(wmWindowManager *wm)
{
  wmWindow *win = wm->windows.first();
  wmJob *wm_job = WM_jobs_get(
      wm, win, &boolean_job_owner, "Booleans", WM_JOB_PROGRESS, WM_JOB_TYPE_BOOLEAN_ASYNC);
  WM_jobs_customdata_set(wm_job, MEM_new<BooleanJobData>(__func__), boolean_job_free);
  WM_jobs_timer(wm_job, 0.1, NC_SPACE | ND_SPACE_VIEW3D, NC_SPACE | ND_SPACE_VIEW3D);
  WM_jobs_callbacks(wm_job, boolean_job_startjob, nullptr, boolean_job_update, boolean_job_endjob);
  WM_jobs_start(wm, wm_job);
}

static bool any_window_in_edit_mode(wmWindowManager &wm)
{
  for (wmWindow &win : wm.windows) {
    const ViewLayer *view_layer = WM_window_get_active_view_layer(&win);
    if (view_layer && view_layer->basact && view_layer->basact->object &&
        (view_layer->basact->object->mode & OB_MODE_EDIT))
    {
      return true;
    }
  }
  return false;
}

static double boolean_async_timer(uintptr_t /*uuid*/, void * /*user_data*/)
{
  Main *bmain = G_MAIN;
  wmWindowManager *wm = bmain ? bmain->wm.first() : nullptr;
  if (wm == nullptr || wm->windows.first() == nullptr) {
    return boolean_timer_interval;
  }
  /* Results of a job that already ended. */
  boolean_results_publish();

  /* Fillets keep their last result during transforms, update them when the transform ends. */
  if (G.moving == 0) {
    const Vector<uint32_t> outdated = MOD_fillet_take_outdated_objects();
    for (const uint32_t uid : outdated) {
      if (ID *id = BKE_libblock_find_session_uid(bmain, ID_OB, uid)) {
        DEG_id_tag_update(id, ID_RECALC_GEOMETRY);
      }
    }
    if (!outdated.is_empty()) {
      WM_main_add_notifier(NC_OBJECT | ND_MODIFIER, nullptr);
    }
  }

  /* Booleans don't update automatically in edit mode, catch up when leaving it. */
  static bool was_in_edit_mode = false;
  const bool in_edit_mode = any_window_in_edit_mode(*wm);
  if (was_in_edit_mode && !in_edit_mode) {
    MOD_boolean_tag_all(*bmain);
    WM_main_add_notifier(NC_SPACE | ND_SPACE_VIEW3D, nullptr);
  }
  was_in_edit_mode = in_edit_mode;

  if (MOD_boolean_async_has_queued() && !boolean_job_exists(wm)) {
    boolean_job_start(wm);
  }
  return boolean_timer_interval;
}

void booleans_async_init()
{
  MOD_boolean_cache_init();
  MOD_fillet_cache_init();
  const uintptr_t uuid = uintptr_t(&boolean_job_owner);
  if (!BLI_timer_is_registered(uuid)) {
    BLI_timer_register(uuid, boolean_async_timer, nullptr, nullptr, boolean_timer_interval, true);
  }
}

bool booleans_operator_needs_up_to_date(wmOperator *op)
{
  const char *idname = op->type->idname;
  if (idname == nullptr) {
    return false;
  }
  if (BLI_strcasestr(idname, "export")) {
    /* Exporters that evaluate in a depsgraph of their own compute booleans synchronously there,
     * finishing the viewport's booleans first would only duplicate that work. */
    if (STR_ELEM(idname,
                 "WM_OT_ply_export",
                 "WM_OT_usd_export",
                 "WM_OT_alembic_export"))
    {
      return false;
    }
    if (op->ptr) {
      for (const char *prop_name : {"evaluation_mode", "export_eval_mode"}) {
        PropertyRNA *prop = RNA_struct_find_property(op->ptr, prop_name);
        if (prop && RNA_property_type(prop) == PROP_ENUM &&
            RNA_property_enum_get(op->ptr, prop) == DAG_EVAL_RENDER)
        {
          /* Render evaluation always uses a depsgraph of its own. */
          return false;
        }
      }
    }
    return true;
  }
  return STR_ELEM(idname,
                  "OBJECT_OT_modifier_apply",
                  "OBJECT_OT_convert",
                  "OBJECT_OT_duplicates_make_real",
                  "MESH_OT_print3d_export");
}

void booleans_ensure_up_to_date(bContext *C)
{
  if (G.background) {
    /* Booleans are always computed synchronously. */
    return;
  }
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);
  wmWindowManager *wm = CTX_wm_manager(C);
  if (bmain == nullptr || scene == nullptr || wm == nullptr) {
    return;
  }
  if (MOD_boolean_async_status().busy == 0 && MOD_boolean_stale_count(*scene) == 0) {
    return;
  }

  WM_cursor_wait(true);
  /* Everything is computed below, running booleans use outdated inputs. Their results are
   * ignored, so there is no need to wait for them. */
  MOD_boolean_async_abandon();

  MOD_boolean_force_sync_set(true);
  MOD_boolean_tag_all(*bmain);
  CTX_data_ensure_evaluated_depsgraph(C);
  MOD_boolean_force_sync_set(false);

  /* Everything is up to date now. */
  MOD_boolean_async_take_finished_objects();
  WM_main_add_notifier(NC_OBJECT | ND_MODIFIER, nullptr);
  WM_main_add_notifier(NC_SPACE | ND_SPACE_VIEW3D, nullptr);
  WM_cursor_wait(false);
}

/* -------------------------------------------------------------------- */
/** \name Recalculate Booleans Operator
 * \{ */

static wmOperatorStatus booleans_recalculate_exec(bContext *C, wmOperator *op)
{
  Main *bmain = CTX_data_main(C);
  Scene *scene = CTX_data_scene(C);

  MOD_boolean_recalculate_request(*bmain);

  if (G.background || scene->boolean_update_mode == SCE_BOOLEAN_UPDATE_LIVE) {
    /* Computed during evaluation, do it now to report the time. */
    WM_cursor_wait(true);
    const double start = BLI_time_now_seconds();
    CTX_data_ensure_evaluated_depsgraph(C);
    WM_cursor_wait(false);
    BKE_reportf(op->reports,
                RPT_INFO,
                "Booleans recalculated in %.2f s",
                BLI_time_now_seconds() - start);
  }

  WM_event_add_notifier(C, NC_OBJECT | ND_MODIFIER, nullptr);
  WM_event_add_notifier(C, NC_SPACE | ND_SPACE_VIEW3D, nullptr);
  return OPERATOR_FINISHED;
}

void OBJECT_OT_booleans_recalculate(wmOperatorType *ot)
{
  ot->name = "Recalculate Booleans";
  ot->description =
      "Recompute Boolean modifiers whose inputs changed (in the background, unless Boolean "
      "Updates is set to Live)";
  ot->idname = "OBJECT_OT_booleans_recalculate";

  ot->exec = booleans_recalculate_exec;
  ot->poll = ED_operator_scene;

  ot->flag = OPTYPE_REGISTER;
}

/** \} */

}  // namespace blender::ed::object
