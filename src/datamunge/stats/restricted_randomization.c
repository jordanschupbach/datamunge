/** @file restricted_randomization.c
 *  @brief Block construction, exact and simulated assignments, and effect-interval references. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/stats/detail/test_common.h>
#include <datamunge/stats/restricted_randomization.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

void datamunge_stats_RestrictedRandomization_clear(datamunge_stats_RestrictedRandomization* r) {
  if (!r) return;
  datamunge_free(r->starts);
  datamunge_free(r->ends);
  memset(r, 0, sizeof *r);
}

/** @brief Stable merge sort of @p order by keys[order[i]]. */
static void sort_by_key(size_t* order, size_t* tmp, size_t n, const size_t* keys) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t a = i, b = mid, k = i;
      while (a < mid && b < end) tmp[k++] = keys[order[b]] < keys[order[a]] ? order[b++] : order[a++];
      while (a < mid) tmp[k++] = order[a++];
      while (b < end) tmp[k++] = order[b++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
}

static int compare_size(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return (x > y) - (x < y);
}

static int compare_double(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief One block: rows[0..size) (original indices), selected[0..nt), lottery[0..size). */
typedef struct Block {
  size_t* rows;
  size_t size;
  size_t* selected;
  size_t nt;
  size_t* lottery;
} Block;

/** @brief Advances a block's treated subset, resetting it when exhausted. */
static int advance(Block* block) {
  size_t* chosen = block->selected;
  size_t j, i;
  for (j = block->nt; j > 0; --j) {
    const size_t index = j - 1;
    if (chosen[index] < block->size - block->nt + index) {
      ++chosen[index];
      for (i = j; i < block->nt; ++i) chosen[i] = chosen[i - 1] + 1;
      return 1;
    }
  }
  for (i = 0; i < block->nt; ++i) chosen[i] = i;
  return 0;
}

/** @brief Draws one block's treated subset without replacement. */
static datamunge_status draw_block(Block* block, datamunge_random_Source* rng) {
  size_t j;
  for (j = 0; j < block->nt; ++j) {
    uint64_t choice = 0;
    size_t t;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(rng, j, block->size - 1, &choice));
    t = block->lottery[j];
    block->lottery[j] = block->lottery[(size_t)choice];
    block->lottery[(size_t)choice] = t;
    block->selected[j] = block->lottery[j];
  }
  qsort(block->selected, block->nt, sizeof(size_t), compare_size);
  return DATAMUNGE_OK;
}

/** @brief Converts a wide endpoint, rounding outwards to retain breakpoint ties. */
static double outward_endpoint(long double value, int lower) {
  double converted;
  if (value < -DBL_MAX) return -INFINITY;
  if (value > DBL_MAX) return INFINITY;
  converted = (double)value;
  if (lower ? converted > value : converted < value) return nextafter(converted, lower ? -INFINITY : INFINITY);
  return converted;
}

/** @brief Exact or plus-one tail proportion. */
static double tail(size_t extreme, size_t total, int simulated) {
  return (double)(((long double)extreme + simulated) / ((long double)total + simulated));
}

/** @brief Builder state. */
typedef struct Builder {
  Block* blocks;
  size_t block_count;
  const long double* centered;
  const bool* treated;
  long double n;
  long double effect;
  double* starts;
  double* ends;
  size_t count;
  size_t capacity;
} Builder;

/** @brief Records the null effects at which the current assignment is at least as extreme as observed. */
static datamunge_status record(Builder* b) {
  long double contrast = 0, one_minus_b = 0, one_plus_b = 0;
  size_t k;
  if (b->count == b->capacity) {
    const size_t cap = b->capacity ? 2 * b->capacity : 16;
    double* s;
    double* e;
    if (cap > SIZE_MAX / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "restricted randomization: out of memory");
    s = (double*)datamunge_realloc(b->starts, cap * sizeof(double));
    if (!s) return datamunge_error(DATAMUNGE_NO_MEMORY, "restricted randomization: out of memory");
    b->starts = s;
    e = (double*)datamunge_realloc(b->ends, cap * sizeof(double));
    if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "restricted randomization: out of memory");
    b->ends = e;
    b->capacity = cap;
  }
  for (k = 0; k < b->block_count; ++k) {
    const Block* block = &b->blocks[k];
    const size_t nt = block->nt, nc = block->size - nt;
    const long double weight = block->size / b->n;
    long double sum_treated = 0, sum_control = 0;
    size_t moved = 0, chosen = 0, j;
    for (j = 0; j < block->size; ++j) {
      const size_t row = block->rows[j];
      if (chosen < nt && j == block->selected[chosen]) {
        sum_treated += b->centered[row];
        moved += !b->treated[row];
        ++chosen;
      } else {
        sum_control += b->centered[row];
      }
    }
    contrast += weight * (sum_treated / nt - sum_control / nc);
    one_minus_b += weight * ((long double)moved / nt + (long double)moved / nc);
    one_plus_b += weight * ((long double)(nt - moved) / nt + (long double)(nc - moved) / nc);
  }
  if (one_minus_b == 0 || one_plus_b == 0) {
    b->starts[b->count] = -INFINITY;
    b->ends[b->count] = INFINITY;
  } else {
    const long double lo = b->effect - contrast / one_minus_b;
    const long double hi = b->effect + contrast / one_plus_b;
    b->starts[b->count] = outward_endpoint(hi < lo ? hi : lo, 1);
    b->ends[b->count] = outward_endpoint(lo < hi ? hi : lo, 0);
  }
  ++b->count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_restricted_randomization(const double* outcomes, size_t n, const bool* treated,
                                                          size_t n_treated, const size_t* labels, size_t n_labels,
                                                          size_t limit, datamunge_random_Source* source,
                                                          datamunge_stats_RestrictedRandomization* out) {
  const int simulated = source != NULL;
  size_t *index = NULL, *order, *tmp, *first, *group_order, *rank, *block_of, *rows, *selected, *lottery;
  size_t group_count = 0, i, k;
  long double* centered = NULL;
  Block* blocks = NULL;
  Builder b;
  long double effect = 0;
  datamunge_status status = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  memset(&b, 0, sizeof b);
  DATAMUNGE_TRY(datamunge_stats_detail_check_sample(outcomes, n, 1));
  if (n_treated != n || n_labels != n || limit == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "restricted randomization: invalid input dimensions or assignment count");
  if (n > SIZE_MAX / sizeof(size_t) / 11) return datamunge_error(DATAMUNGE_NO_MEMORY, "restricted randomization: out of memory");
  index = (size_t*)datamunge_alloc(11 * n * sizeof(size_t));
  centered = (long double*)datamunge_alloc(n * sizeof(long double));
  blocks = (Block*)datamunge_alloc(n * sizeof(Block));
  if (!index || !centered || !blocks) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "restricted randomization: out of memory");
    goto done;
  }
  order = index;
  tmp = order + n;
  first = tmp + n;
  group_order = first + n;
  rank = group_order + n;
  block_of = rank + n;
  rows = block_of + n;
  selected = rows + n;
  lottery = selected + n;
  /* index + 9n .. 11n: per-block offsets and fill cursors */

  /* Blocks in order of first occurrence of each label. */
  for (i = 0; i < n; ++i) order[i] = i;
  sort_by_key(order, tmp, n, labels);
  for (i = 0; i < n; ++i) {
    if (i == 0 || labels[order[i]] != labels[order[i - 1]]) first[group_count++] = order[i];
    block_of[order[i]] = group_count - 1;
  }
  for (k = 0; k < group_count; ++k) group_order[k] = k;
  sort_by_key(group_order, tmp, group_count, first);
  for (k = 0; k < group_count; ++k) rank[group_order[k]] = k;
  {
    size_t* offset = lottery + n;
    size_t* cursor = offset + n;
    memset(offset, 0, n * sizeof(size_t));
    for (i = 0; i < n; ++i) {
      block_of[i] = rank[block_of[i]];
      ++offset[block_of[i]];
    }
    for (k = 0, i = 0; k < group_count; ++k) {
      const size_t size = offset[k];
      blocks[k].rows = rows + i;
      blocks[k].size = size;
      blocks[k].selected = selected + i;
      blocks[k].lottery = lottery + i;
      blocks[k].nt = 0;
      cursor[k] = 0;
      i += size;
    }
    for (i = 0; i < n; ++i) {
      Block* block = &blocks[block_of[i]];
      block->rows[cursor[block_of[i]]++] = i;
    }
  }

  for (k = 0; k < group_count; ++k) {
    Block* block = &blocks[k];
    const long double origin = outcomes[block->rows[0]];
    long double sum_treated = 0, sum_control = 0;
    size_t nt = 0, nc, j;
    for (j = 0; j < block->size; ++j) {
      const size_t row = block->rows[j];
      centered[row] = outcomes[row] - origin;
      if (treated[row]) {
        sum_treated += centered[row];
        ++nt;
      } else {
        sum_control += centered[row];
      }
    }
    if (nt == 0 || nt == block->size) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "restricted randomization: each block must contain both arms");
      goto done;
    }
    nc = block->size - nt;
    effect += (block->size / (long double)n) * (sum_treated / nt - sum_control / nc);
    block->nt = nt;
    for (j = 0; j < nt; ++j) block->selected[j] = j;
    if (simulated)
      for (j = 0; j < block->size; ++j) block->lottery[j] = j;
  }
  if (!isfinite(effect) || fabsl(effect) > DBL_MAX) {
    status = datamunge_error(DATAMUNGE_OVERFLOW, "restricted randomization: observed effect out of range");
    goto done;
  }
  for (i = 0; i < n; ++i)
    if (treated[i]) centered[i] -= effect;

  b.blocks = blocks;
  b.block_count = group_count;
  b.centered = centered;
  b.treated = treated;
  b.n = (long double)n;
  b.effect = effect;
  if (simulated) {
    size_t draw;
    for (draw = 0; draw < limit && status == DATAMUNGE_OK; ++draw) {
      for (k = 0; k < group_count && status == DATAMUNGE_OK; ++k) status = draw_block(&blocks[k], source);
      if (status == DATAMUNGE_OK) status = record(&b);
    }
  } else {
    int more;
    do {
      if (b.count == limit) {
        status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "restricted randomization: exact assignment limit exceeded");
        break;
      }
      status = record(&b);
      more = 0;
      for (k = 0; k < group_count && status == DATAMUNGE_OK; ++k)
        if (advance(&blocks[k])) {
          more = 1;
          break;
        }
    } while (more && status == DATAMUNGE_OK);
  }
  if (status == DATAMUNGE_OK) {
    qsort(b.starts, b.count, sizeof(double), compare_double);
    qsort(b.ends, b.count, sizeof(double), compare_double);
    out->estimate = effect;
    out->simulated = simulated;
    out->starts = b.starts;
    out->ends = b.ends;
    out->count = b.count;
    b.starts = b.ends = NULL;
  }
done:
  datamunge_free(b.starts);
  datamunge_free(b.ends);
  datamunge_free(blocks);
  datamunge_free(centered);
  datamunge_free(index);
  return status;
}

datamunge_status datamunge_stats_RestrictedRandomization_test(const datamunge_stats_RestrictedRandomization* r,
                                                              double null_effect,
                                                              datamunge_stats_HypothesisTestResult* out) {
  size_t lo, hi, started, ended;
  long double statistic;
  datamunge_stats_HypothesisTestResult result = datamunge_stats_HypothesisTestResult_init();
  if (!isfinite(null_effect))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "restricted randomization: null effect must be finite");
  /* upper_bound over starts */
  lo = 0;
  hi = r->count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (null_effect < r->starts[mid])
      hi = mid;
    else
      lo = mid + 1;
  }
  started = lo;
  /* lower_bound over ends */
  lo = 0;
  hi = r->count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (r->ends[mid] < null_effect)
      lo = mid + 1;
    else
      hi = mid;
  }
  ended = lo;
  statistic = r->estimate - null_effect;
  result.statistic = fabsl(statistic) > DBL_MAX ? copysign(INFINITY, (double)statistic) : (double)statistic;
  result.estimate1 = (double)r->estimate;
  result.parameter1 = (double)r->count;
  result.parameter2 = (double)(started - ended);
  result.p_value = tail(started - ended, r->count, r->simulated);
  DATAMUNGE_TRY(datamunge_stats_HypothesisTestResult_set_method(
      &result, datamunge_text_of(r->simulated ? "Monte Carlo blocked randomization test"
                                              : "Exact blocked randomization test")));
  datamunge_stats_HypothesisTestResult_clear(out);
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_RestrictedRandomization_confidence_interval(
    const datamunge_stats_RestrictedRandomization* r, double confidence_level, double* lower, double* upper) {
  double alpha;
  size_t lo = 0, hi = r->count;
  DATAMUNGE_TRY(datamunge_stats_detail_check_confidence(confidence_level));
  alpha = 1 - confidence_level;
  while (lo < hi) {
    const size_t count = lo + (hi - lo) / 2;
    if (tail(count, r->count, r->simulated) > alpha)
      hi = count;
    else
      lo = count + 1;
  }
  if (lo == 0) {
    *lower = -INFINITY;
    *upper = INFINITY;
    return DATAMUNGE_OK;
  }
  *lower = r->starts[lo - 1];
  *upper = r->ends[r->count - lo];
  return DATAMUNGE_OK;
}
