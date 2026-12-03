/** @file mark_sweep.c
 *  @brief Sweep classification after one canonical marking pass (see mark_sweep.h). */
#include <datamunge/algorithms/mark_sweep.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Sweeps @p marks; @p trace (may be NULL) receives the steps. */
static datamunge_status sweep(const char* marks, size_t count, const datamunge_algorithms_ObjectLivenessWork* marking,
                              datamunge_algorithms_MarkSweepTrace* trace, size_t quota,
                              datamunge_algorithms_MarkSweepAnalysis* out) {
  if (count) {
    out->marked = (char*)datamunge_alloc(count);
    out->live = (int*)datamunge_alloc(count * sizeof(int));
    out->freed = (int*)datamunge_alloc(count * sizeof(int));
    if (!out->marked || !out->live || !out->freed) return oom();
    memcpy(out->marked, marks, count);
    if (trace) {
      trace->sweep = (datamunge_algorithms_MarkSweepStep*)datamunge_alloc(count * sizeof(datamunge_algorithms_MarkSweepStep));
      if (!trace->sweep) return oom();
    }
  }
  out->marked_size = count;
  out->work.marking = *marking;
  for (size_t i = 0; i < count; ++i) {
    const bool live = marks[i] != 0;
    const size_t before_live = out->live_count, before_freed = out->freed_count;
    ++out->work.scanned;
    if (live) {
      out->live[out->live_count++] = (int)i;
      ++out->work.live;
    } else {
      out->freed[out->freed_count++] = (int)i;
      ++out->work.reclaimed;
    }
    if (trace) {
      if (trace->captured_entries == SIZE_MAX || (quota && trace->captured_entries >= quota))
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Mark sweep: capture quota");
      ++trace->captured_entries;
      datamunge_algorithms_MarkSweepStep* s = &trace->sweep[trace->sweep_count++];
      s->object = (int)i;
      s->live = live;
      s->live_before = before_live;
      s->freed_before = before_freed;
      s->live_after = out->live_count;
      s->freed_after = out->freed_count;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MarkSweepAnalysis_free(datamunge_algorithms_MarkSweepAnalysis* a) {
  if (!a) return;
  datamunge_free(a->marked);
  datamunge_free(a->live);
  datamunge_free(a->freed);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_MarkSweepTrace_free(datamunge_algorithms_MarkSweepTrace* t) {
  if (!t) return;
  datamunge_algorithms_ObjectLivenessTrace_free(&t->marking);
  datamunge_free(t->sweep);
  datamunge_algorithms_MarkSweepAnalysis_free(&t->analysis);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_mark_sweep_analyze(const datamunge_algorithms_ObjectGraph* graph,
                                                         datamunge_algorithms_MarkSweepAnalysis* out) {
  datamunge_algorithms_ObjectLivenessAnalysis marking;
  memset(&marking, 0, sizeof marking);
  datamunge_algorithms_MarkSweepAnalysis a;
  memset(&a, 0, sizeof a);
  datamunge_status st = datamunge_algorithms_object_liveness_analyze(graph, &marking);
  if (st == DATAMUNGE_OK) st = sweep(marking.marked, marking.marked_size, &marking.work, NULL, 0, &a);
  datamunge_algorithms_ObjectLivenessAnalysis_free(&marking);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MarkSweepAnalysis_free(&a);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mark_sweep_trace(const datamunge_algorithms_ObjectGraph* graph, size_t max_entries,
                                                       datamunge_algorithms_MarkSweepTrace* out) {
  datamunge_algorithms_MarkSweepTrace t;
  memset(&t, 0, sizeof t);
  datamunge_status st = datamunge_algorithms_object_liveness_trace(graph, max_entries, &t.marking);
  if (st == DATAMUNGE_OK) {
    t.captured_entries = t.marking.captured_entries;
    st = sweep(t.marking.analysis.marked, t.marking.analysis.marked_size, &t.marking.analysis.work, &t, max_entries,
               &t.analysis);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MarkSweepTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_mark_sweep_demo_graph(datamunge_algorithms_ObjectGraph* out) {
  static const int r0[] = {1}, r1[] = {2}, r3[] = {4}, r4[] = {3}, r6[] = {7};
  static const datamunge_algorithms_ObjectGraphRow rows[8] = {{r0, 1}, {r1, 1}, {NULL, 0}, {r3, 1},
                                                              {r4, 1}, {NULL, 0}, {r6, 1}, {NULL, 0}};
  static const int roots[] = {0};
  out->num_objects = 8;
  out->refs = rows;
  out->row_count = 8;
  out->roots = roots;
  out->root_count = 1;
  out->sizes = NULL;
  out->size_count = 0;
}
