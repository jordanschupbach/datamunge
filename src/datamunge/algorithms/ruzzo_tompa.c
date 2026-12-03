/** @file ruzzo_tompa.c
 *  @brief Widened-prefix candidate list with direct-scan work and histories. */
#include <datamunge/algorithms/ruzzo_tompa.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef struct candidate {
  size_t begin;
  size_t end;
  long double left;
  long double right;
} candidate;

static datamunge_status grow(void** data, size_t* capacity, size_t need, size_t elem) {
  if (need <= *capacity) return DATAMUNGE_OK;
  size_t cap = *capacity ? *capacity : 8;
  while (cap < need) cap *= 2;
  void* p = datamunge_realloc(*data, cap * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *capacity = cap;
  return DATAMUNGE_OK;
}

static datamunge_status public_segment(const candidate* x, datamunge_algorithms_ScoringSegment* out) {
  const long double score = x->right - x->left;
  if (!isfinite(score) || score <= 0 || score > DBL_MAX || (double)score == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Ruzzo: represented segment score");
  out->begin = x->begin;
  out->end = x->end;
  out->score = (double)score;
  return DATAMUNGE_OK;
}

static datamunge_status compare(datamunge_algorithms_RuzzoRun* out, datamunge_algorithms_RuzzoOptions o) {
  if (out->comparisons == SIZE_MAX || (o.max_comparisons && out->comparisons >= o.max_comparisons))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ruzzo: comparison policy");
  ++out->comparisons;
  return DATAMUNGE_OK;
}

#define RT_TRY(expr)                    \
  do {                                  \
    if ((st = (expr)) != DATAMUNGE_OK) goto fail; \
  } while (0)

datamunge_status datamunge_algorithms_ruzzo_tompa_run(const double* scores, size_t size, datamunge_algorithms_RuzzoOptions o,
                                                      int capture, datamunge_algorithms_RuzzoRun* out) {
  if (o.max_values && size > o.max_values) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ruzzo: source policy");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(scores[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Ruzzo: nonfinite source");
  memset(out, 0, sizeof *out);
  datamunge_status st = DATAMUNGE_OK;
  candidate* list = NULL;
  size_t list_size = 0, list_cap = 0, steps_cap = 0, cand_cap = 0;
  long double prefix = 0;
  size_t retained = 0;
  for (size_t i = 0; i < size; ++i) {
    const long double before = prefix;
    prefix += scores[i];
    if (!isfinite(prefix)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Ruzzo: prefix range");
      goto fail;
    }
    if (scores[i] != 0 && prefix == before) {
      st = datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "Ruzzo: unresolved prefix increment");
      goto fail;
    }
    const size_t old_comparisons = out->comparisons, old_absorbed = out->absorbed;
    ++out->values;
    if (scores[i] > 0) {
      ++out->positive_seeds;
      candidate segment = {i, i + 1, before, prefix};
      for (;;) {
        size_t predecessor = list_size;
        bool found = false;
        for (size_t k = list_size; k-- > 0;) {
          RT_TRY(compare(out, o));
          if (list[k].left < segment.left) {
            predecessor = k;
            found = true;
            break;
          }
        }
        if (!found) break;
        RT_TRY(compare(out, o));
        if (list[predecessor].right >= segment.right) break;
        segment.begin = list[predecessor].begin;
        segment.left = list[predecessor].left;
        out->absorbed += list_size - predecessor;
        list_size = predecessor;
      }
      RT_TRY(grow((void**)&list, &list_cap, list_size + 1, sizeof *list));
      list[list_size++] = segment;
      if (out->peak_candidates < list_size) out->peak_candidates = list_size;
    }
    if (capture) {
      if (list_size == SIZE_MAX || list_size + 1 > SIZE_MAX - retained ||
          (o.max_trace_entries && (retained > o.max_trace_entries || list_size + 1 > o.max_trace_entries - retained))) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ruzzo: history policy");
        goto fail;
      }
      retained += list_size + 1;
      RT_TRY(grow((void**)&out->steps, &steps_cap, out->steps_size + 1, sizeof *out->steps));
      RT_TRY(grow((void**)&out->step_candidates, &cand_cap, out->step_candidates_size + list_size,
                  sizeof *out->step_candidates));
      datamunge_algorithms_RuzzoStep* event = &out->steps[out->steps_size];
      event->input_index = i;
      event->prefix_before = before;
      event->prefix_after = prefix;
      event->seeded = scores[i] > 0;
      event->comparisons = out->comparisons - old_comparisons;
      event->absorbed = out->absorbed - old_absorbed;
      event->candidates_offset = out->step_candidates_size;
      event->candidates_size = 0;
      for (size_t k = 0; k < list_size; ++k) {
        RT_TRY(public_segment(&list[k], &out->step_candidates[out->step_candidates_size]));
        ++out->step_candidates_size;
        ++event->candidates_size;
      }
      ++out->steps_size;
    }
  }
  if (list_size) {
    out->segments = (datamunge_algorithms_ScoringSegment*)datamunge_alloc(list_size * sizeof *out->segments);
    if (!out->segments) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      goto fail;
    }
  }
  for (size_t k = 0; k < list_size; ++k) {
    RT_TRY(public_segment(&list[k], &out->segments[k]));
    ++out->segments_size;
  }
  datamunge_free(list);
  return DATAMUNGE_OK;
fail:
  datamunge_free(list);
  datamunge_algorithms_RuzzoRun_free(out);
  return st;
}

void datamunge_algorithms_RuzzoRun_free(datamunge_algorithms_RuzzoRun* run) {
  if (!run) return;
  datamunge_free(run->segments);
  datamunge_free(run->steps);
  datamunge_free(run->step_candidates);
  memset(run, 0, sizeof *run);
}

datamunge_status datamunge_algorithms_ruzzo_alternating_scores(size_t positive_count, double* out) {
  if (positive_count > 500000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Ruzzo: fixture policy");
  if (!positive_count) return DATAMUNGE_OK;
  const size_t n = 2 * positive_count - 1;
  for (size_t i = 0; i < n; ++i) out[i] = i % 2 ? -1. : 1.;
  return DATAMUNGE_OK;
}
