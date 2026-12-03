/** @file nesting.c
 *  @brief First-fit decreasing with exact nonnegative dyadic capacity and volume arithmetic.
 */
#include <datamunge/algorithms/nesting.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Magnitude scaled by 2^-1074 in 68 little-endian 32-bit limbs (enough for INT_MAX items). */
#define NEST_LIMBS 68
typedef struct nest_mag {
  uint32_t w[NEST_LIMBS];
} nest_mag;

static datamunge_status nest_validate(const double* sizes, size_t n, double capacity) {
  if (!isfinite(capacity) || capacity <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nesting: finite positive capacity required");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(sizes[i]) || sizes[i] < 0 || sizes[i] > capacity)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nesting: items must lie in[0,capacity]");
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nesting: item IDs exceed int");
  return DATAMUNGE_OK;
}

/** @brief Adds a finite nonnegative double exactly. */
static void nest_add(nest_mag* v, double x) {
  uint64_t bits;
  memcpy(&bits, &x, sizeof bits);
  const unsigned exponent = (unsigned)((bits >> 52) & 2047);
  const uint64_t mantissa = (bits & ((1ULL << 52) - 1)) | (exponent ? (1ULL << 52) : 0);
  const unsigned shift = exponent ? exponent - 1 : 0;
  size_t word = shift / 32;
  const unsigned s = shift % 32;
  uint64_t lo = mantissa << s, hi = s ? mantissa >> (64 - s) : 0; /* 128-bit rest */
  while (lo || hi) {
    const uint64_t sum = (uint64_t)v->w[word] + (uint32_t)lo;
    v->w[word] = (uint32_t)sum;
    /* rest = (rest >> 32) + (sum >> 32) */
    lo = (lo >> 32) | (hi << 32);
    hi >>= 32;
    const uint64_t before = lo;
    lo += sum >> 32;
    if (lo < before) ++hi;
    ++word;
  }
}

static int nest_compare(const nest_mag* a, const nest_mag* b) {
  for (size_t i = NEST_LIMBS; i-- > 0;)
    if (a->w[i] != b->w[i]) return a->w[i] < b->w[i] ? -1 : 1;
  return 0;
}

static void nest_multiply(const nest_mag* a, uint32_t n, nest_mag* out) {
  uint64_t carry = 0;
  for (size_t i = 0; i < NEST_LIMBS; ++i) {
    uint64_t value = (uint64_t)a->w[i] * n + carry;
    out->w[i] = (uint32_t)value;
    carry = value >> 32;
  }
}

static int nest_bit_width(uint32_t x) {
  int w = 0;
  while (x) {
    ++w;
    x >>= 1;
  }
  return w;
}

/** @brief Correctly rounded (ties to even) binary64 value of a feasible load. */
static double nest_rounded(const nest_mag* a) {
  size_t word = NEST_LIMBS;
  while (word && a->w[word - 1] == 0) --word;
  if (!word) return 0;
  int top = (int)((word - 1) * 32 + (size_t)nest_bit_width(a->w[word - 1]) - 1);
  uint64_t mantissa = 0;
  const int bottom = 0 < top - 52 ? top - 52 : 0;
  for (int bit = top; bit >= bottom; --bit) mantissa = (mantissa << 1) | ((a->w[bit / 32] >> (bit % 32)) & 1U);
  if (bottom) {
    const int half = bottom - 1;
    const bool half_bit = (a->w[half / 32] >> (half % 32)) & 1U;
    bool sticky = false;
    for (int i = 0; i < half / 32; ++i) sticky |= a->w[i] != 0;
    if (half % 32) sticky |= (a->w[half / 32] & ((1U << (half % 32)) - 1)) != 0;
    if (half_bit && (sticky || (mantissa & 1))) ++mantissa;
  }
  return ldexp((double)mantissa, bottom - 1074);
}

static int nest_bound(const double* sizes, size_t n, double capacity) {
  nest_mag total, cap, prod;
  memset(&total, 0, sizeof total);
  memset(&cap, 0, sizeof cap);
  nest_add(&cap, capacity);
  for (size_t i = 0; i < n; ++i) nest_add(&total, sizes[i]);
  uint32_t lo = 0, hi = (uint32_t)n;
  while (lo < hi) {
    uint32_t mid = lo + (hi - lo) / 2;
    nest_multiply(&cap, mid, &prod);
    if (nest_compare(&prod, &total) < 0) lo = mid + 1;
    else hi = mid;
  }
  return (int)lo;
}

/** @brief Stable merge sort of ids by decreasing size. */
static void nest_sort(int* ids, int* tmp, size_t n, const double* sizes) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = sizes[ids[j]] > sizes[ids[i]] ? ids[j++] : ids[i++];
      while (i < mid) tmp[k++] = ids[i++];
      while (j < hi) tmp[k++] = ids[j++];
    }
    memcpy(ids, tmp, n * sizeof(int));
  }
}

void datamunge_algorithms_NestingAnalysis_free(datamunge_algorithms_NestingAnalysis* a) {
  if (!a) return;
  datamunge_free(a->loads);
  datamunge_free(a->order);
  datamunge_free(a->placement_bin);
  memset(a, 0, sizeof *a);
}

void datamunge_algorithms_NestingTrace_free(datamunge_algorithms_NestingTrace* t) {
  if (!t) return;
  datamunge_algorithms_NestingAnalysis_free(&t->analysis);
  datamunge_free(t->trials);
  datamunge_free(t->placements);
  memset(t, 0, sizeof *t);
}

static datamunge_status nest_admit(datamunge_algorithms_NestingTrace* out, size_t quota, size_t amount) {
  if (!out) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - out->captured_entries ||
      (quota && (out->captured_entries > quota || amount > quota - out->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nesting: capture quota exceeded");
  out->captured_entries += amount;
  return DATAMUNGE_OK;
}

static datamunge_status nest_run(const double* sizes, size_t n, double capacity,
                                 datamunge_algorithms_NestingTrace* out, size_t quota,
                                 datamunge_algorithms_NestingAnalysis* a) {
  const size_t m = n ? n : 1;
  a->item_count = n;
  a->order = (int*)datamunge_alloc(m * sizeof(int));
  a->placement_bin = (int*)datamunge_alloc(m * sizeof(int));
  a->loads = (double*)datamunge_alloc(m * sizeof(double));
  int* tmp = (int*)datamunge_alloc(m * sizeof(int));
  nest_mag* loads = (nest_mag*)datamunge_alloc(m * sizeof(nest_mag));
  size_t trial_cap = 0;
  datamunge_status st = DATAMUNGE_OK;
  if (!a->order || !a->placement_bin || !a->loads || !tmp || !loads) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "nesting: out of memory");
    goto done;
  }
  if (out) {
    out->placements = (datamunge_algorithms_NestingPlacement*)datamunge_alloc(m * sizeof *out->placements);
    if (!out->placements) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "nesting: out of memory");
      goto done;
    }
  }
  for (size_t i = 0; i < n; ++i) a->order[i] = (int)i;
  nest_sort(a->order, tmp, n, sizes);
  a->volume_lower_bound = nest_bound(sizes, n, capacity);
  nest_mag cap, candidate;
  memset(&cap, 0, sizeof cap);
  nest_add(&cap, capacity);
  size_t bins = 0;
  for (size_t k = 0; k < n; ++k) {
    const int item = a->order[k];
    int placed = -1;
    memset(&candidate, 0, sizeof candidate);
    const size_t first = a->bin_trials;
    for (size_t bin = 0; bin < bins; ++bin) {
      candidate = loads[bin];
      nest_add(&candidate, sizes[item]);
      const int comparison = nest_compare(&candidate, &cap);
      if (a->bin_trials == SIZE_MAX) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "nesting: work count overflow");
        goto done;
      }
      ++a->bin_trials;
      if (out) {
        if ((st = nest_admit(out, quota, 1)) != DATAMUNGE_OK) goto done;
        if (a->bin_trials > trial_cap) {
          size_t nc = trial_cap ? trial_cap * 2 : 16;
          datamunge_algorithms_NestingTrial* p =
              (datamunge_algorithms_NestingTrial*)datamunge_realloc(out->trials, nc * sizeof *p);
          if (!p) {
            st = datamunge_error(DATAMUNGE_NO_MEMORY, "nesting: out of memory");
            goto done;
          }
          out->trials = p;
          trial_cap = nc;
        }
        datamunge_algorithms_NestingTrial* t = &out->trials[a->bin_trials - 1];
        t->item = item;
        t->bin = (int)bin;
        t->load_before = a->loads[bin];
        t->comparison = comparison;
        t->fits = comparison <= 0;
      }
      if (comparison <= 0) {
        placed = (int)bin;
        break;
      }
    }
    const bool opened = placed < 0;
    if (opened) {
      placed = (int)bins;
      memset(&candidate, 0, sizeof candidate);
      nest_add(&candidate, sizes[item]);
      loads[bins] = candidate;
      a->loads[bins] = 0;
      ++bins;
      if ((st = nest_admit(out, quota, 1)) != DATAMUNGE_OK) goto done;
    } else
      loads[placed] = candidate;
    a->loads[placed] = nest_rounded(&loads[placed]);
    a->placement_bin[k] = placed;
    if (out) {
      datamunge_algorithms_NestingPlacement* p = &out->placements[k];
      p->item = item;
      p->bin = placed;
      p->opened = opened;
      p->load_after = a->loads[placed];
      p->first_trial = first;
      p->trial_count = a->bin_trials - first;
    }
  }
  a->bins = (int)bins;
done:
  datamunge_free(tmp);
  datamunge_free(loads);
  return st;
}

datamunge_status datamunge_algorithms_nesting_analyze(const double* sizes, size_t n, double capacity,
                                                      datamunge_algorithms_NestingAnalysis* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(nest_validate(sizes, n, capacity));
  datamunge_status st = nest_run(sizes, n, capacity, NULL, 0, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NestingAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_nesting_trace(const double* sizes, size_t n, double capacity, size_t quota,
                                                    datamunge_algorithms_NestingTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(nest_validate(sizes, n, capacity));
  if (n > (SIZE_MAX - 1) / 4) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nesting: capture geometry overflow");
  if (quota && 1 + 4 * n > quota) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "nesting: capture quota exceeded");
  out->captured_entries = 1 + 4 * n;
  datamunge_status st = nest_run(sizes, n, capacity, out, quota, &out->analysis);
  if (st != DATAMUNGE_OK) datamunge_algorithms_NestingTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_nesting_lower_bound(const double* sizes, size_t n, double capacity, int* out) {
  DATAMUNGE_TRY(nest_validate(sizes, n, capacity));
  *out = nest_bound(sizes, n, capacity);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_nesting_feasible(const double* sizes, size_t n, double capacity,
                                                       const datamunge_algorithms_NestingBin* bins, size_t bin_count,
                                                       bool* out) {
  DATAMUNGE_TRY(nest_validate(sizes, n, capacity));
  bool* seen = (bool*)datamunge_alloc(n ? n : 1);
  if (!seen) return datamunge_error(DATAMUNGE_NO_MEMORY, "nesting: out of memory");
  memset(seen, 0, n ? n : 1);
  nest_mag cap, load;
  memset(&cap, 0, sizeof cap);
  nest_add(&cap, capacity);
  size_t count = 0;
  bool ok = true;
  for (size_t b = 0; b < bin_count && ok; ++b) {
    memset(&load, 0, sizeof load);
    for (size_t k = 0; k < bins[b].count; ++k) {
      const int id = bins[b].items[k];
      if (id < 0 || (size_t)id >= n || seen[id]) {
        ok = false;
        break;
      }
      seen[id] = true;
      ++count;
      nest_add(&load, sizes[id]);
    }
    if (ok && nest_compare(&load, &cap) > 0) ok = false;
  }
  datamunge_free(seen);
  *out = ok && count == n;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_nesting_demo_sizes(double s[30]) {
  uint32_t state = 12345;
  for (int i = 0; i < 30; ++i) {
    state = state * 1103515245U + 12345U;
    s[i] = .15 + (state % 1000) / 1000. * .7;
  }
}
