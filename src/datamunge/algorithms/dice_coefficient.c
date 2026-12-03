/** @file dice_coefficient.c
 *  @brief Checked overlap normalization and sorted-key byte-pair consumption (see dice_coefficient.h). */
#include <datamunge/algorithms/dice_coefficient.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_DiceBigramCount dice_row;

/** @brief Packed adjacent bytes. */
static uint16_t dice_key(datamunge_text s, size_t i) {
  return (uint16_t)(((unsigned)(unsigned char)s.data[i] << 8) | (unsigned char)s.data[i + 1]);
}

/** @brief Ascending merge sort of 16-bit keys. */
static void dice_sort(uint16_t* v, uint16_t* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = v[j] < v[i] ? v[j++] : v[i++];
      while (i < mid) tmp[k++] = v[i++];
      while (j < hi) tmp[k++] = v[j++];
    }
    memcpy(v, tmp, n * sizeof *v);
  }
}

datamunge_status datamunge_algorithms_dice_overlap_counts(size_t left, size_t right, size_t shared, bool empty_equal,
                                                          datamunge_algorithms_DiceOverlap* out) {
  if (shared > (left < right ? left : right))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dice_overlap_counts: intersection exceeds a side");
  if (left > SIZE_MAX - right) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dice_overlap_counts: complete sum overflow");
  const size_t total = left + right, united = total - shared;
  out->left_bigrams = left;
  out->right_bigrams = right;
  out->shared = shared;
  out->total = total;
  out->union_count = united;
  out->coefficient = total ? 2.0 * (double)shared / (double)total : (double)empty_equal;
  out->jaccard = united ? (double)shared / (double)united : (double)empty_equal;
  return DATAMUNGE_OK;
}

/** @brief Index of @p key among @p d sorted rows, or @p d. */
static size_t dice_find(const dice_row* rows, size_t d, uint16_t key) {
  size_t lo = 0, hi = d;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (rows[mid].key < key) lo = mid + 1;
    else hi = mid;
  }
  return lo < d && rows[lo].key == key ? lo : d;
}

/** @brief Whether two texts hold the same bytes. */
static int dice_same(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief The consumption kernel; @p trace records rows, events and work when non-NULL. */
static datamunge_status dice_consume(datamunge_text a, datamunge_text b, const datamunge_algorithms_DiceOverlap* shape,
                                     datamunge_algorithms_DiceTrace* trace, datamunge_algorithms_DiceOverlap* result) {
  const size_t nl = shape->left_bigrams, nr = shape->right_bigrams;
  const size_t keys_n = nl > nr ? nl : nr;
  uint16_t* keys = datamunge_alloc(2 * (keys_n ? keys_n : 1) * sizeof(uint16_t));
  dice_row* rows = datamunge_alloc((nl ? nl : 1) * sizeof(dice_row));
  if (!keys || !rows) {
    datamunge_free(keys);
    datamunge_free(rows);
    return DATAMUNGE_NO_MEMORY;
  }
  uint16_t* tmp = keys + keys_n;
  for (size_t i = 0; i < nl; ++i) keys[i] = dice_key(a, i);
  if (trace) trace->work.left_updates += nl;
  dice_sort(keys, tmp, nl);
  size_t d = 0;
  for (size_t i = 0; i < nl; ++i) {
    if (d == 0 || rows[d - 1].key != keys[i]) {
      memset(&rows[d], 0, sizeof rows[d]);
      rows[d++].key = keys[i];
    }
    ++rows[d - 1].left_count;
  }
  size_t shared = 0, missing = 0;
  for (size_t j = 0; j < nr; ++j) {
    const uint16_t key = dice_key(b, j);
    const size_t at = dice_find(rows, d, key);
    const size_t before = at == d ? 0 : rows[at].left_count - rows[at].shared_count;
    if (before) {
      ++rows[at].shared_count;
      ++shared;
    }
    if (trace) {
      ++trace->work.right_lookups;
      if (before) ++trace->work.matches;
      else ++trace->work.misses;
      datamunge_algorithms_DiceConsumeEvent* e = &trace->events[trace->event_count++];
      memset(e, 0, sizeof *e);
      e->right_offset = j;
      e->key = key;
      e->remaining_before = before;
      e->remaining_after = before ? before - 1 : 0;
      e->matched = before != 0;
      if (at == d) keys[missing++] = key; /* right-only keys, counted below */
      else ++rows[at].right_count;
    }
  }
  datamunge_status s = DATAMUNGE_OK;
  if (trace) {
    dice_sort(keys, tmp, missing);
    size_t extra = 0;
    for (size_t i = 0; i < missing; ++i)
      if (i == 0 || keys[i] != keys[i - 1]) ++extra;
    trace->counts = datamunge_alloc((d + extra ? d + extra : 1) * sizeof(dice_row));
    if (!trace->counts) s = DATAMUNGE_NO_MEMORY;
    else {
      size_t i = 0, k = 0, out = 0;
      while (i < d || k < missing) {
        if (k >= missing || (i < d && rows[i].key < keys[k])) trace->counts[out++] = rows[i++];
        else {
          dice_row r;
          memset(&r, 0, sizeof r);
          r.key = keys[k];
          while (k < missing && keys[k] == r.key) {
            ++r.right_count;
            ++k;
          }
          trace->counts[out++] = r;
        }
      }
      trace->count_size = out;
    }
  }
  datamunge_free(keys);
  datamunge_free(rows);
  if (s != DATAMUNGE_OK) return s;
  return datamunge_algorithms_dice_overlap_counts(nl, nr, shared, shape->total == 0 && dice_same(a, b), result);
}

datamunge_status datamunge_algorithms_dice_coefficient(datamunge_text a, datamunge_text b, double* out) {
  if (dice_same(a, b)) {
    *out = 1.0;
    return DATAMUNGE_OK;
  }
  if (a.size < 2 || b.size < 2) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  datamunge_algorithms_DiceOverlap shape, r;
  DATAMUNGE_TRY(datamunge_algorithms_dice_overlap_counts(a.size - 1, b.size - 1, 0, true, &shape));
  DATAMUNGE_TRY(dice_consume(a, b, &shape, NULL, &r));
  *out = r.coefficient;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_DiceTrace_free(datamunge_algorithms_DiceTrace* trace) {
  if (!trace) return;
  datamunge_free((void*)trace->left.data);
  datamunge_free((void*)trace->right.data);
  datamunge_free(trace->counts);
  datamunge_free(trace->events);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_dice_coefficient_trace(datamunge_text a, datamunge_text b, size_t max_bigrams,
                                                             datamunge_algorithms_DiceTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_DiceOverlap shape;
  DATAMUNGE_TRY(datamunge_algorithms_dice_overlap_counts(a.size ? a.size - 1 : 0, b.size ? b.size - 1 : 0, 0, false, &shape));
  if ((max_bigrams && shape.total > max_bigrams) ||
      shape.right_bigrams > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_DiceConsumeEvent))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dice_coefficient_trace: complete occurrence cap or event capacity");
  char* l = datamunge_alloc(a.size ? a.size : 1);
  char* r = datamunge_alloc(b.size ? b.size : 1);
  out->events = datamunge_alloc((shape.right_bigrams ? shape.right_bigrams : 1) * sizeof *out->events);
  out->left = datamunge_text_n(l, 0);
  out->right = datamunge_text_n(r, 0);
  if (!l || !r || !out->events) {
    datamunge_algorithms_DiceTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  if (a.size) memcpy(l, a.data, a.size);
  if (b.size) memcpy(r, b.data, b.size);
  out->left.size = a.size;
  out->right.size = b.size;
  const datamunge_status s = dice_consume(a, b, &shape, out, &out->overlap);
  if (s != DATAMUNGE_OK) datamunge_algorithms_DiceTrace_free(out);
  return s;
}
