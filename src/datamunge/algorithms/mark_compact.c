/** @file mark_compact.c
 *  @brief Stable unit-slot forwarding and field/root rewrites after one marking pass
 *         (see mark_compact.h). */
#include <datamunge/algorithms/mark_compact.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <string.h>

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static datamunge_status admit(datamunge_algorithms_MarkCompactTrace* trace, size_t quota) {
  if (!trace) return DATAMUNGE_OK;
  if (trace->captured_entries == SIZE_MAX || (quota && trace->captured_entries >= quota))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Mark compact: capture quota");
  ++trace->captured_entries;
  return DATAMUNGE_OK;
}

static void* alloc_n(size_t count, size_t elem) {
  if (count > SIZE_MAX / elem) return NULL;
  return datamunge_alloc(count ? count * elem : 1);
}

static datamunge_status compact(const datamunge_algorithms_ObjectGraph* graph, const char* marks, size_t count,
                                const datamunge_algorithms_ObjectLivenessWork* marking,
                                datamunge_algorithms_MarkCompactTrace* trace, size_t quota,
                                datamunge_algorithms_MarkCompactAnalysis* out) {
  out->work.marking = *marking;
  out->marked = (char*)alloc_n(count, 1);
  out->new_address = (int*)alloc_n(count, sizeof(int));
  out->order = (int*)alloc_n(count, sizeof(int));
  out->ref_offsets = (size_t*)alloc_n(count + 1, sizeof(size_t));
  out->relocated_roots = (int*)alloc_n(graph->root_count, sizeof(int));
  if (!out->marked || !out->new_address || !out->order || !out->ref_offsets || !out->relocated_roots) return oom();
  if (count) memcpy(out->marked, marks, count);
  out->marked_size = count;
  if (trace) {
    trace->forwarding = (datamunge_algorithms_MarkCompactForward*)alloc_n(count, sizeof(datamunge_algorithms_MarkCompactForward));
    trace->roots = (datamunge_algorithms_MarkCompactRoot*)alloc_n(graph->root_count, sizeof(datamunge_algorithms_MarkCompactRoot));
    if (!trace->forwarding || !trace->roots) return oom();
  }
  for (size_t i = 0; i < count; ++i) out->new_address[i] = -1;
  for (size_t i = 0; i < count; ++i) {
    const size_t before = out->order_count;
    const bool live = marks[i] != 0;
    ++out->work.scanned;
    if (live) {
      out->new_address[i] = (int)before;
      out->order[out->order_count++] = (int)i;
      ++out->work.forwarded;
    }
    if (trace) {
      DATAMUNGE_TRY(admit(trace, quota));
      datamunge_algorithms_MarkCompactForward* f = &trace->forwarding[trace->forwarding_count++];
      f->object = (int)i;
      f->live = live;
      f->next_before = before;
      f->assigned = out->new_address[i];
      f->next_after = out->order_count;
    }
  }
  size_t total = 0;
  for (size_t k = 0; k < out->order_count; ++k) total += graph->refs[out->order[k]].count;
  out->refs = (int*)alloc_n(total, sizeof(int));
  if (!out->refs) return oom();
  if (trace) {
    trace->references = (datamunge_algorithms_MarkCompactReference*)alloc_n(total, sizeof(datamunge_algorithms_MarkCompactReference));
    if (!trace->references) return oom();
  }
  size_t written = 0;
  for (size_t k = 0; k < out->order_count; ++k) {
    const int owner = out->order[k];
    const datamunge_algorithms_ObjectGraphRow* row = &graph->refs[owner];
    out->ref_offsets[k] = written;
    for (size_t field = 0; field < row->count; ++field) {
      const int target = row->ids[field];
      ++out->work.references;
      const int translated = out->new_address[target];
      if (translated < 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Mark compact: live owner referenced unreachable target");
      out->refs[written++] = translated;
      ++out->work.rewritten;
      if (trace) {
        DATAMUNGE_TRY(admit(trace, quota));
        datamunge_algorithms_MarkCompactReference* r = &trace->references[trace->reference_count++];
        r->owner_old = owner;
        r->owner_new = out->new_address[owner];
        r->field = field;
        r->target_old = target;
        r->target_new = translated;
      }
    }
  }
  out->ref_offsets[out->order_count] = written;
  for (size_t slot = 0; slot < graph->root_count; ++slot) {
    const int old = graph->roots[slot], translated = out->new_address[old];
    if (translated < 0) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Mark compact: original root was not marked");
    out->relocated_roots[out->root_count++] = translated;
    ++out->work.roots;
    if (trace) {
      DATAMUNGE_TRY(admit(trace, quota));
      datamunge_algorithms_MarkCompactRoot* r = &trace->roots[trace->root_count++];
      r->slot = slot;
      r->old_id = old;
      r->new_slot = translated;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MarkCompactAnalysis_free(datamunge_algorithms_MarkCompactAnalysis* a) {
  if (!a) return;
  datamunge_free(a->marked);
  datamunge_free(a->new_address);
  datamunge_free(a->order);
  datamunge_free(a->ref_offsets);
  datamunge_free(a->refs);
  datamunge_free(a->relocated_roots);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_MarkCompactTrace_free(datamunge_algorithms_MarkCompactTrace* t) {
  if (!t) return;
  datamunge_algorithms_ObjectLivenessTrace_free(&t->marking);
  datamunge_free(t->forwarding);
  datamunge_free(t->references);
  datamunge_free(t->roots);
  datamunge_algorithms_MarkCompactAnalysis_free(&t->analysis);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_mark_compact_analyze(const datamunge_algorithms_ObjectGraph* graph,
                                                           datamunge_algorithms_MarkCompactAnalysis* out) {
  datamunge_algorithms_ObjectLivenessAnalysis marking;
  memset(&marking, 0, sizeof marking);
  datamunge_algorithms_MarkCompactAnalysis a;
  memset(&a, 0, sizeof a);
  datamunge_status st = datamunge_algorithms_object_liveness_analyze(graph, &marking);
  if (st == DATAMUNGE_OK) st = compact(graph, marking.marked, marking.marked_size, &marking.work, NULL, 0, &a);
  datamunge_algorithms_ObjectLivenessAnalysis_free(&marking);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MarkCompactAnalysis_free(&a);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_mark_compact_trace(const datamunge_algorithms_ObjectGraph* graph,
                                                         size_t max_entries, datamunge_algorithms_MarkCompactTrace* out) {
  datamunge_algorithms_MarkCompactTrace t;
  memset(&t, 0, sizeof t);
  datamunge_status st = datamunge_algorithms_object_liveness_trace(graph, max_entries, &t.marking);
  if (st == DATAMUNGE_OK) {
    t.captured_entries = t.marking.captured_entries;
    st = compact(graph, t.marking.analysis.marked, t.marking.analysis.marked_size, &t.marking.analysis.work, &t,
                 max_entries, &t.analysis);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_MarkCompactTrace_free(&t);
    memset(out, 0, sizeof *out);
    return st;
  }
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_mark_compact_demo_graph(datamunge_algorithms_ObjectGraph* out) {
  static const int r0[] = {2}, r2[] = {4}, r4[] = {6}, r6[] = {8};
  static const datamunge_algorithms_ObjectGraphRow rows[10] = {{r0, 1},   {NULL, 0}, {r2, 1},   {NULL, 0}, {r4, 1},
                                                               {NULL, 0}, {r6, 1},   {NULL, 0}, {NULL, 0}, {NULL, 0}};
  static const int roots[] = {0};
  out->num_objects = 10;
  out->refs = rows;
  out->row_count = 10;
  out->roots = roots;
  out->root_count = 1;
  out->sizes = NULL;
  out->size_count = 0;
}
