/** @file dataframe.c
 *  @brief DataFrame kernels of dataframe.h (ports of the C++ DataFrame's sort comparator,
 *         build_groups, build_row_lookup + join loop, aggregate_numeric / aggregate_string /
 *         group_n_distinct, describe_numeric and format_number). */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/dstruct/dataframe.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status df_no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "DataFrame: out of memory"); }

static int df_null(const datamunge_dstruct_ColumnView* c, size_t row) { return c->valid && !c->valid[row]; }

/* std::string operator<=> : bytewise over the common prefix, then shorter first. */
static int df_text_cmp(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c < 0 ? -1 : 1;
  return a.size < b.size ? -1 : (a.size > b.size ? 1 : 0);
}

/* ------------------------------------------------------------------ ordering */

typedef struct df_sort {
  const datamunge_dstruct_ColumnView* keys;
  const unsigned char* ascending;
  size_t nkeys;
} df_sort;

/* The arrange() comparator: <0 when row a sorts first. */
static int df_compare_rows(const df_sort* s, size_t a, size_t b) {
  for (size_t k = 0; k < s->nkeys; ++k) {
    const datamunge_dstruct_ColumnView* c = &s->keys[k];
    const int an = df_null(c, a), bn = df_null(c, b);
    if (an != bn) return an ? 1 : -1;
    if (an) continue;
    int lt, gt;
    if (c->is_string) {
      const int cmp = df_text_cmp(c->strings[a], c->strings[b]);
      lt = cmp < 0;
      gt = cmp > 0;
    } else {
      const double x = c->numbers[a], y = c->numbers[b];
      const int xn = isnan(x) != 0, yn = isnan(y) != 0;
      if (xn != yn) return xn ? 1 : -1; /* NaN after every number, either direction */
      if (xn) continue;
      lt = x < y;
      gt = y < x;
    }
    const int up = !s->ascending || s->ascending[k];
    if (lt) return up ? -1 : 1;
    if (gt) return up ? 1 : -1;
  }
  return 0;
}

/* Stable merge sort of row indices. */
static void df_merge_sort(const df_sort* s, size_t* v, size_t* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) { /* insertion sort: stable */
    for (size_t i = 1; i < n; ++i) {
      const size_t x = v[i];
      size_t j = i;
      while (j > 0 && df_compare_rows(s, x, v[j - 1]) < 0) {
        v[j] = v[j - 1];
        --j;
      }
      v[j] = x;
    }
    return;
  }
  const size_t half = n / 2;
  df_merge_sort(s, v, tmp, half);
  df_merge_sort(s, v + half, tmp, n - half);
  size_t i = 0, j = half, k = 0;
  while (i < half && j < n) tmp[k++] = df_compare_rows(s, v[j], v[i]) < 0 ? v[j++] : v[i++];
  while (i < half) tmp[k++] = v[i++];
  while (j < n) tmp[k++] = v[j++];
  memcpy(v, tmp, n * sizeof *v);
}

datamunge_status datamunge_dstruct_frame_order(const datamunge_dstruct_ColumnView* keys, const unsigned char* ascending,
                                               size_t nkeys, size_t nrows, size_t* order) {
  for (size_t i = 0; i < nrows; ++i) order[i] = i;
  if (nrows < 2 || nkeys == 0) return DATAMUNGE_OK;
  size_t* tmp = (size_t*)datamunge_alloc(nrows * sizeof *tmp);
  if (!tmp) return df_no_memory();
  const df_sort s = {keys, ascending, nkeys};
  df_merge_sort(&s, order, tmp, nrows);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ hashing and equality */

static uint64_t df_mix(uint64_t seed, uint64_t h) {
  return seed ^ (h + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2));
}

static uint64_t df_hash_cell(const datamunge_dstruct_ColumnView* c, size_t row) {
  if (df_null(c, row)) return 0x51ed270b27a5c3e1ULL; /* the same for either column kind */
  if (c->is_string) {
    uint64_t h = 1469598103934665603ULL; /* FNV-1a */
    const unsigned char* p = (const unsigned char*)c->strings[row].data;
    for (size_t i = 0; i < c->strings[row].size; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return df_mix(h, 2);
  }
  double v = c->numbers[row];
  if (isnan(v)) return 0x7ff8000000000000ULL; /* every NaN alike */
  if (v == 0.0) v = 0.0;                      /* -0.0 equals 0.0 */
  uint64_t bits;
  memcpy(&bits, &v, sizeof bits);
  bits ^= bits >> 33;
  bits *= 0xff51afd7ed558ccdULL;
  bits ^= bits >> 33;
  return df_mix(bits, 1);
}

static uint64_t df_hash_row(const datamunge_dstruct_ColumnView* keys, size_t nkeys, size_t row) {
  uint64_t seed = 0;
  for (size_t k = 0; k < nkeys; ++k) seed = df_mix(seed, df_hash_cell(&keys[k], row));
  return seed;
}

/* CellEqual: null == null, NaN == NaN, same kind and equal value otherwise. */
static int df_cell_equal(const datamunge_dstruct_ColumnView* a, size_t ra, const datamunge_dstruct_ColumnView* b,
                         size_t rb) {
  const int an = df_null(a, ra), bn = df_null(b, rb);
  if (an || bn) return an && bn;
  if (a->is_string != b->is_string) return 0;
  if (a->is_string) return df_text_cmp(a->strings[ra], b->strings[rb]) == 0;
  const double x = a->numbers[ra], y = b->numbers[rb];
  return x == y || (isnan(x) && isnan(y));
}

static int df_rows_equal(const datamunge_dstruct_ColumnView* a, size_t ra, const datamunge_dstruct_ColumnView* b,
                         size_t rb, size_t nkeys) {
  for (size_t k = 0; k < nkeys; ++k)
    if (!df_cell_equal(&a[k], ra, &b[k], rb)) return 0;
  return 1;
}

/* Open-addressing table of group representatives (first rows). */
typedef struct df_table {
  size_t* slots; /* group id + 1; 0 = empty */
  size_t mask;
  size_t* first; /* first row of each group */
} df_table;

static datamunge_status df_table_init(df_table* t, size_t nrows) {
  size_t cap = 16;
  while (cap < 2 * nrows + 1) cap *= 2;
  t->slots = (size_t*)datamunge_calloc(cap, sizeof *t->slots);
  t->first = (size_t*)datamunge_alloc((nrows + 1) * sizeof *t->first);
  t->mask = cap - 1;
  if (!t->slots || !t->first) {
    datamunge_free(t->slots);
    datamunge_free(t->first);
    return df_no_memory();
  }
  return DATAMUNGE_OK;
}

static void df_table_free(df_table* t) {
  datamunge_free(t->slots);
  datamunge_free(t->first);
}

/* Group id of (probe, row) in a table built over `keys`, or SIZE_MAX; with `insert`, a new id. */
static size_t df_table_find(df_table* t, const datamunge_dstruct_ColumnView* keys,
                            const datamunge_dstruct_ColumnView* probe, size_t nkeys, size_t row, int insert,
                            size_t* ngroups) {
  size_t at = (size_t)df_hash_row(probe, nkeys, row) & t->mask;
  for (;;) {
    const size_t slot = t->slots[at];
    if (!slot) break;
    if (df_rows_equal(keys, t->first[slot - 1], probe, row, nkeys)) return slot - 1;
    at = (at + 1) & t->mask;
  }
  if (!insert) return SIZE_MAX;
  const size_t id = (*ngroups)++;
  t->first[id] = row;
  t->slots[at] = id + 1;
  return id;
}

datamunge_status datamunge_dstruct_frame_group(const datamunge_dstruct_ColumnView* keys, size_t nkeys, size_t nrows,
                                               size_t* group_of_row, size_t* ngroups) {
  *ngroups = 0;
  if (nrows == 0) return DATAMUNGE_OK;
  if (nkeys == 0) {
    for (size_t i = 0; i < nrows; ++i) group_of_row[i] = 0;
    *ngroups = 1;
    return DATAMUNGE_OK;
  }
  df_table t;
  DATAMUNGE_TRY(df_table_init(&t, nrows));
  for (size_t row = 0; row < nrows; ++row) group_of_row[row] = df_table_find(&t, keys, keys, nkeys, row, 1, ngroups);
  df_table_free(&t);
  return DATAMUNGE_OK;
}

void datamunge_dstruct_frame_group_rows(const size_t* group_of_row, size_t nrows, size_t ngroups, size_t* offsets,
                                        size_t* rows) {
  for (size_t g = 0; g <= ngroups; ++g) offsets[g] = 0;
  for (size_t i = 0; i < nrows; ++i) ++offsets[group_of_row[i] + 1];
  for (size_t g = 0; g < ngroups; ++g) offsets[g + 1] += offsets[g];
  /* fill using offsets as cursors, then shift back */
  for (size_t i = 0; i < nrows; ++i) rows[offsets[group_of_row[i]]++] = i;
  for (size_t g = ngroups; g > 0; --g) offsets[g] = offsets[g - 1];
  offsets[0] = 0;
}

/* ------------------------------------------------------------------ joins */

typedef struct df_pairs {
  size_t *left, *right;
  size_t size, cap;
} df_pairs;

static datamunge_status df_pairs_push(df_pairs* p, size_t l, size_t r) {
  if (p->size == p->cap) {
    const size_t cap = p->cap ? 2 * p->cap : 16;
    size_t* left = (size_t*)datamunge_realloc(p->left, cap * sizeof *left);
    if (!left) return df_no_memory();
    p->left = left;
    size_t* right = (size_t*)datamunge_realloc(p->right, cap * sizeof *right);
    if (!right) return df_no_memory();
    p->right = right;
    p->cap = cap;
  }
  p->left[p->size] = l;
  p->right[p->size++] = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_frame_join(const datamunge_dstruct_ColumnView* left,
                                              const datamunge_dstruct_ColumnView* right, size_t nkeys,
                                              datamunge_dstruct_JoinType type, size_t** left_rows,
                                              size_t** right_rows, size_t* count) {
  *left_rows = *right_rows = NULL;
  *count = 0;
  const size_t nleft = nkeys ? left[0].size : 0, nright = nkeys ? right[0].size : 0;
  /* Group the right rows, then list each group's rows ascending. */
  size_t* group_of = (size_t*)datamunge_alloc((nright + 1) * sizeof *group_of);
  size_t* offsets = (size_t*)datamunge_alloc((nright + 2) * sizeof *offsets);
  size_t* members = (size_t*)datamunge_alloc((nright + 1) * sizeof *members);
  unsigned char* matched = (unsigned char*)datamunge_calloc(nright + 1, 1);
  df_table t = {NULL, 0, NULL};
  df_pairs out = {NULL, NULL, 0, 0};
  size_t ngroups = 0;
  datamunge_status status = (group_of && offsets && members && matched) ? df_table_init(&t, nright) : df_no_memory();
  for (size_t row = 0; status == DATAMUNGE_OK && row < nright; ++row)
    group_of[row] = df_table_find(&t, right, right, nkeys, row, 1, &ngroups);
  if (status == DATAMUNGE_OK) datamunge_dstruct_frame_group_rows(group_of, nright, ngroups, offsets, members);

  const int filtering = type == DATAMUNGE_DSTRUCT_JOIN_SEMI || type == DATAMUNGE_DSTRUCT_JOIN_ANTI;
  const int keep_left = type == DATAMUNGE_DSTRUCT_JOIN_LEFT || type == DATAMUNGE_DSTRUCT_JOIN_FULL;
  for (size_t row = 0; status == DATAMUNGE_OK && row < nleft; ++row) {
    const size_t g = nright ? df_table_find(&t, right, left, nkeys, row, 0, NULL) : SIZE_MAX;
    if (filtering) {
      if ((g != SIZE_MAX) == (type == DATAMUNGE_DSTRUCT_JOIN_SEMI)) status = df_pairs_push(&out, row, SIZE_MAX);
      continue;
    }
    if (g == SIZE_MAX) {
      if (keep_left) status = df_pairs_push(&out, row, SIZE_MAX);
      continue;
    }
    for (size_t k = offsets[g]; status == DATAMUNGE_OK && k < offsets[g + 1]; ++k) {
      matched[members[k]] = 1;
      status = df_pairs_push(&out, row, members[k]);
    }
  }
  if (type == DATAMUNGE_DSTRUCT_JOIN_RIGHT || type == DATAMUNGE_DSTRUCT_JOIN_FULL)
    for (size_t row = 0; status == DATAMUNGE_OK && row < nright; ++row)
      if (!matched[row]) status = df_pairs_push(&out, SIZE_MAX, row);

  if (nright) df_table_free(&t);
  else {
    datamunge_free(t.slots);
    datamunge_free(t.first);
  }
  datamunge_free(group_of);
  datamunge_free(offsets);
  datamunge_free(members);
  datamunge_free(matched);
  if (status != DATAMUNGE_OK) {
    datamunge_free(out.left);
    datamunge_free(out.right);
    return status;
  }
  *left_rows = out.left;
  *right_rows = out.right;
  *count = out.size;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ aggregation */

static int df_double_less(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

static size_t df_row(const size_t* rows, size_t i) { return rows ? rows[i] : i; }

static datamunge_status df_n_distinct(const datamunge_dstruct_ColumnView* c, const size_t* rows, size_t n,
                                      double* value) {
  /* null and NaN each count once; other values by equality */
  df_table t;
  DATAMUNGE_TRY(df_table_init(&t, n));
  size_t distinct = 0;
  int has_null = 0, has_nan = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t row = df_row(rows, i);
    if (df_null(c, row))
      has_null = 1;
    else if (!c->is_string && isnan(c->numbers[row]))
      has_nan = 1;
    else
      (void)df_table_find(&t, c, c, 1, row, 1, &distinct);
  }
  df_table_free(&t);
  *value = (double)(distinct + (size_t)has_null + (size_t)has_nan);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_dstruct_frame_aggregate(const datamunge_dstruct_ColumnView* column, const size_t* rows,
                                                   size_t nrows, datamunge_dstruct_AggFunc func, double* value,
                                                   size_t* index, int* has_value) {
  *has_value = 1;
  *value = 0.0;
  if (func == DATAMUNGE_DSTRUCT_AGG_COUNT) {
    *value = (double)nrows;
    return DATAMUNGE_OK;
  }
  if (func == DATAMUNGE_DSTRUCT_AGG_NDISTINCT) return df_n_distinct(column, rows, nrows, value);

  if (column->is_string) {
    size_t best = SIZE_MAX;
    for (size_t i = 0; i < nrows; ++i) {
      const size_t row = df_row(rows, i);
      if (df_null(column, row)) continue;
      if (best == SIZE_MAX) {
        best = row;
        continue;
      }
      const int cmp = df_text_cmp(column->strings[row], column->strings[best]);
      if (func == DATAMUNGE_DSTRUCT_AGG_MIN ? cmp < 0 : cmp > 0) best = row;
    }
    if (best == SIZE_MAX) {
      *has_value = 0;
      return DATAMUNGE_OK;
    }
    if (func != DATAMUNGE_DSTRUCT_AGG_MIN && func != DATAMUNGE_DSTRUCT_AGG_MAX)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "DataFrame::summarise: aggregation not supported for string columns");
    if (index) *index = best;
    return DATAMUNGE_OK;
  }

  /* numeric: gather the non-null values in row order */
  double* values = (double*)datamunge_alloc((nrows + 1) * sizeof *values);
  if (!values) return df_no_memory();
  size_t n = 0;
  for (size_t i = 0; i < nrows; ++i) {
    const size_t row = df_row(rows, i);
    if (!df_null(column, row)) values[n++] = column->numbers[row];
  }
  datamunge_status status = DATAMUNGE_OK;
  if (n == 0) {
    *has_value = 0;
  } else {
    switch (func) {
      case DATAMUNGE_DSTRUCT_AGG_SUM:
      case DATAMUNGE_DSTRUCT_AGG_MEAN: {
        double sum = 0.0;
        for (size_t i = 0; i < n; ++i) sum += values[i];
        *value = func == DATAMUNGE_DSTRUCT_AGG_SUM ? sum : sum / (double)n;
        break;
      }
      case DATAMUNGE_DSTRUCT_AGG_MIN: { /* std::min_element: first smallest by < */
        double best = values[0];
        for (size_t i = 1; i < n; ++i)
          if (values[i] < best) best = values[i];
        *value = best;
        break;
      }
      case DATAMUNGE_DSTRUCT_AGG_MAX: { /* std::max_element: first largest by < */
        double best = values[0];
        for (size_t i = 1; i < n; ++i)
          if (best < values[i]) best = values[i];
        *value = best;
        break;
      }
      case DATAMUNGE_DSTRUCT_AGG_MEDIAN: {
        qsort(values, n, sizeof *values, df_double_less);
        const size_t mid = n / 2;
        *value = n % 2 == 0 ? (values[mid - 1] + values[mid]) / 2.0 : values[mid];
        break;
      }
      case DATAMUNGE_DSTRUCT_AGG_STDDEV: {
        if (n < 2) {
          *value = 0.0;
          break;
        }
        double mean = 0.0;
        for (size_t i = 0; i < n; ++i) mean += values[i];
        mean /= (double)n;
        double variance = 0.0;
        for (size_t i = 0; i < n; ++i) variance += (values[i] - mean) * (values[i] - mean);
        variance /= (double)(n - 1);
        *value = sqrt(variance);
        break;
      }
      default:
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                                 "DataFrame::summarise unsupported aggregation for numeric column");
    }
  }
  datamunge_free(values);
  return status;
}

void datamunge_dstruct_frame_describe(const datamunge_dstruct_ColumnView* column,
                                      datamunge_dstruct_NumericSummary* out) {
  memset(out, 0, sizeof *out);
  if (column->size == 0) return;
  out->min = INFINITY;
  out->max = -INFINITY;
  for (size_t i = 0; i < column->size; ++i) {
    if (df_null(column, i)) {
      ++out->null_count;
      continue;
    }
    const double v = column->numbers[i];
    ++out->count;
    out->sum += v;
    if (v < out->min) out->min = v;
    if (v > out->max) out->max = v;
  }
  if (out->count == 0) {
    out->min = out->max = 0.0;
    return;
  }
  out->mean = out->sum / (double)out->count;
}

/* ------------------------------------------------------------------ number formatting */

size_t datamunge_dstruct_frame_format_number(double value, char* buffer, size_t size) {
  return datamunge_text_format_double(value, buffer, size);
}
