/** @file subset_sum.c
 *  @brief Two-half enumeration with exact 128-bit sums (C port of subset_sum.cpp). */
#include <datamunge/algorithms/subset_sum.h>
#include <datamunge/base/alloc.h>
#include <string.h>

/* Portable signed 128-bit two's complement value (sums of 62 int64 keys and one difference fit). */
typedef struct Wide {
  uint64_t lo;
  uint64_t hi; /* two's complement high word */
} Wide;

static Wide wide_of(long long v) {
  Wide w;
  w.lo = (uint64_t)v;
  w.hi = v < 0 ? UINT64_MAX : 0;
  return w;
}

static Wide wide_add(Wide a, Wide b) {
  Wide r;
  r.lo = a.lo + b.lo;
  r.hi = a.hi + b.hi + (r.lo < a.lo);
  return r;
}

static Wide wide_neg(Wide a) {
  Wide r;
  r.lo = ~a.lo + 1;
  r.hi = ~a.hi + (r.lo == 0);
  return r;
}

static int wide_less(Wide a, Wide b) {
  int64_t ah = (int64_t)a.hi, bh = (int64_t)b.hi; /* two's complement on all supported targets */
  if (ah != bh) return ah < bh;
  return a.lo < b.lo;
}

static int wide_eq(Wide a, Wide b) { return a.lo == b.lo && a.hi == b.hi; }

static void decimal(Wide v, char* out) {
  char digits[DATAMUNGE_ALGORITHMS_SUBSET_SUM_DIGITS];
  size_t k = 0, i = 0;
  int neg = (int64_t)v.hi < 0;
  if (neg) v = wide_neg(v);
  do { /* divide the 128-bit magnitude by 10 in 32-bit chunks */
    uint64_t parts[4] = {v.hi >> 32, v.hi & 0xffffffffu, v.lo >> 32, v.lo & 0xffffffffu}, rem = 0;
    int j;
    for (j = 0; j < 4; ++j) {
      uint64_t cur = (rem << 32) | parts[j];
      parts[j] = cur / 10;
      rem = cur % 10;
    }
    v.hi = (parts[0] << 32) | parts[1];
    v.lo = (parts[2] << 32) | parts[3];
    digits[k++] = (char)('0' + rem);
  } while (v.hi || v.lo);
  if (neg) out[i++] = '-';
  while (k) out[i++] = digits[--k];
  out[i] = '\0';
}

typedef struct Entry {
  Wide sum;
  uint64_t mask;
} Entry;

datamunge_algorithms_SubsetSumOptions datamunge_algorithms_SubsetSumOptions_default(void) {
  datamunge_algorithms_SubsetSumOptions o = {2000000, 1000000};
  return o;
}

void datamunge_algorithms_SubsetSumRun_free(datamunge_algorithms_SubsetSumRun* run) {
  if (!run) return;
  datamunge_free(run->indices);
  datamunge_free(run->right);
  datamunge_free(run->probes);
  memset(run, 0, sizeof *run);
}

static datamunge_status increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subset event capacity");
  ++*n;
  return DATAMUNGE_OK;
}

static datamunge_status sum(const long long* nums, uint64_t mask, size_t start, size_t n,
                            datamunge_algorithms_SubsetSumRun* r, Wide* out) {
  Wide value = wide_of(0);
  size_t j;
  for (j = 0; j < n; ++j) {
    DATAMUNGE_TRY(increment(&r->bit_tests));
    if (mask & ((uint64_t)1 << j)) {
      DATAMUNGE_TRY(increment(&r->selected_additions));
      value = wide_add(value, wide_of(nums[start + j]));
    }
  }
  *out = value;
  return DATAMUNGE_OK;
}

/* Stable merge sort by sum, counting comparisons (replaces std::sort). */
static datamunge_status merge_sort(Entry* a, Entry* tmp, size_t n, size_t* comparisons) {
  size_t width, i;
  for (width = 1; width < n; width *= 2) {
    for (i = 0; i < n; i += 2 * width) {
      size_t mid = i + width < n ? i + width : n, end = i + 2 * width < n ? i + 2 * width : n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < end) {
        DATAMUNGE_TRY(increment(comparisons));
        if (wide_less(a[r].sum, a[l].sum)) tmp[k++] = a[r++];
        else tmp[k++] = a[l++];
      }
      while (l < mid) tmp[k++] = a[l++];
      while (r < end) tmp[k++] = a[r++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
  return DATAMUNGE_OK;
}

static datamunge_status execute(const long long* nums, size_t count, long long target,
                                const datamunge_algorithms_SubsetSumOptions* options, int capture,
                                datamunge_algorithms_SubsetSumRun* out) {
  datamunge_algorithms_SubsetSumOptions o = options ? *options : datamunge_algorithms_SubsetSumOptions_default();
  datamunge_algorithms_SubsetSumRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t na, nb, records = 0, j;
  uint64_t nr, nl, mask;
  Entry *right = NULL, *tmp = NULL;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (count > 62) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subset intrinsic62 keys");
  na = count / 2;
  nb = count - na;
  nr = (uint64_t)1 << nb;
  nl = (uint64_t)1 << na;
  if (nr > SIZE_MAX || (o.max_half_subsets && nr > o.max_half_subsets))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "subset complete half geometry");
  r.left_size = na;
  right = (Entry*)datamunge_alloc((size_t)nr * sizeof(Entry));
  tmp = (Entry*)datamunge_alloc((size_t)nr * sizeof(Entry));
  if (!right || !tmp) goto oom;
#define RETAIN()                                                                \
  do {                                                                          \
    if (records == SIZE_MAX || (o.max_records && records >= o.max_records)) {  \
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "subset history");           \
      goto done;                                                                \
    }                                                                           \
    ++records;                                                                  \
  } while (0)
  if (capture) {
    size_t cap = (size_t)nr;
    if (o.max_records && cap > o.max_records) cap = o.max_records;
    r.right = (datamunge_algorithms_SubsetSumHalf*)datamunge_alloc((cap ? cap : 1) * sizeof *r.right);
    if (!r.right) goto oom;
  }
  for (mask = 0; mask < nr; ++mask) {
    Wide value;
    if ((st = sum(nums, mask, na, nb, &r, &value)) != DATAMUNGE_OK) goto done;
    right[mask].sum = value;
    right[mask].mask = mask;
    ++r.right_subsets;
    if (capture) {
      RETAIN();
      r.right[r.right_count].mask = mask;
      decimal(value, r.right[r.right_count].sum);
      ++r.right_count;
    }
  }
  if ((st = merge_sort(right, tmp, (size_t)nr, &r.sort_comparisons)) != DATAMUNGE_OK) goto done;
  if (capture) {
    size_t left_cap = (size_t)nl;
    if (o.max_records && left_cap > o.max_records) left_cap = o.max_records;
    r.probes = (datamunge_algorithms_SubsetSumProbe*)datamunge_alloc((left_cap ? left_cap : 1) * sizeof *r.probes);
    if (!r.probes) goto oom;
  }
  for (mask = 0; mask < nl; ++mask) {
    Wide left, needed;
    size_t first = 0, len = (size_t)nr;
    int found;
    if ((st = sum(nums, mask, 0, na, &r, &left)) != DATAMUNGE_OK) goto done;
    needed = wide_add(wide_of(target), wide_neg(left));
    ++r.left_probes;
    while (len > 0) { /* lower_bound */
      size_t half = len >> 1, middle = first + half;
      if ((st = increment(&r.lookup_comparisons)) != DATAMUNGE_OK) goto done;
      if (wide_less(right[middle].sum, needed)) {
        first = middle + 1;
        len = len - half - 1;
      } else {
        len = half;
      }
    }
    found = first != (size_t)nr && wide_eq(right[first].sum, needed);
    if (capture) {
      datamunge_algorithms_SubsetSumProbe* p;
      RETAIN();
      p = &r.probes[r.probe_count++];
      p->left_mask = mask;
      decimal(left, p->left_sum);
      decimal(needed, p->needed);
      p->matched = found != 0;
      p->right_mask = found ? right[first].mask : 0;
    }
    if (found) {
      uint64_t rm = right[first].mask;
      r.found = true;
      r.indices = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
      if (!r.indices) goto oom;
      for (j = 0; j < na; ++j)
        if (mask & ((uint64_t)1 << j)) r.indices[r.index_count++] = j;
      for (j = 0; j < nb; ++j)
        if (rm & ((uint64_t)1 << j)) r.indices[r.index_count++] = na + j;
      break;
    }
  }
#undef RETAIN
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "subset: out of memory");
done:
  datamunge_free(right);
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SubsetSumRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_subset_sum_run(const long long* nums, size_t n, long long target,
                                                     const datamunge_algorithms_SubsetSumOptions* options,
                                                     datamunge_algorithms_SubsetSumRun* out) {
  return execute(nums, n, target, options, 0, out);
}

datamunge_status datamunge_algorithms_subset_sum_trace(const long long* nums, size_t n, long long target,
                                                       const datamunge_algorithms_SubsetSumOptions* options,
                                                       datamunge_algorithms_SubsetSumRun* out) {
  return execute(nums, n, target, options, 1, out);
}
