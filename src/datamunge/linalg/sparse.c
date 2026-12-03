/** @file sparse.c
 *  @brief Sparse kernels (sparse_impl.h per element type) and the type-independent helpers. */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/sparse.h>

#include <stdlib.h>

void datamunge_linalg_csr_row_ptr_from_coo(const size_t* row_idx, size_t nnz, size_t rows, size_t* row_ptr) {
  for (size_t i = 0; i <= rows; ++i) row_ptr[i] = 0;
  for (size_t k = 0; k < nnz; ++k) ++row_ptr[row_idx[k] + 1];
  for (size_t i = 0; i < rows; ++i) row_ptr[i + 1] += row_ptr[i];
}

datamunge_status datamunge_linalg_ell_width_from_coo(const size_t* row_idx, size_t nnz, size_t rows, size_t* width) {
  *width = 0;
  if (rows == 0) return DATAMUNGE_OK;
  size_t* counts = (size_t*)datamunge_calloc(rows, sizeof *counts);
  if (!counts) return datamunge_error(DATAMUNGE_NO_MEMORY, "ELL: cannot allocate %zu row counts", rows);
  for (size_t k = 0; k < nnz; ++k) ++counts[row_idx[k]];
  size_t best = 0;
  for (size_t i = 0; i < rows; ++i)
    if (counts[i] > best) best = counts[i];
  datamunge_free(counts);
  *width = best;
  return DATAMUNGE_OK;
}

static int by_ptrdiff(const void* pa, const void* pb) {
  const ptrdiff_t a = *(const ptrdiff_t*)pa, b = *(const ptrdiff_t*)pb;
  return a < b ? -1 : a > b;
}

datamunge_status datamunge_linalg_dia_offsets_from_coo(const size_t* row_idx, const size_t* col_idx, size_t nnz,
                                                       ptrdiff_t* offsets, size_t* count) {
  for (size_t k = 0; k < nnz; ++k) offsets[k] = (ptrdiff_t)col_idx[k] - (ptrdiff_t)row_idx[k];
  if (nnz) qsort(offsets, nnz, sizeof *offsets, by_ptrdiff);
  size_t out = 0;
  for (size_t k = 0; k < nnz; ++k)
    if (out == 0 || offsets[out - 1] != offsets[k]) offsets[out++] = offsets[k];
  *count = out;
  return DATAMUNGE_OK;
}

/* Sort keys for the stable (row, col) and (col, row) orders: ties keep the original index. */
typedef struct {
  size_t major, minor, index;
} sparse_key;

static int by_key(const void* pa, const void* pb) {
  const sparse_key *a = (const sparse_key*)pa, *b = (const sparse_key*)pb;
  if (a->major != b->major) return a->major < b->major ? -1 : 1;
  if (a->minor != b->minor) return a->minor < b->minor ? -1 : 1;
  return a->index < b->index ? -1 : a->index > b->index;
}

/* Stable permutation sorting (major[k], minor[k]); NULL when allocation fails. */
static size_t* stable_order(const size_t* major, const size_t* minor, size_t n) {
  sparse_key* keys = (sparse_key*)datamunge_calloc(n ? n : 1, sizeof *keys);
  size_t* order = (size_t*)datamunge_calloc(n ? n : 1, sizeof *order);
  if (!keys || !order) {
    datamunge_free(keys);
    datamunge_free(order);
    return NULL;
  }
  for (size_t k = 0; k < n; ++k) {
    keys[k].major = major[k];
    keys[k].minor = minor[k];
    keys[k].index = k;
  }
  if (n) qsort(keys, n, sizeof *keys, by_key);
  for (size_t k = 0; k < n; ++k) order[k] = keys[k].index;
  datamunge_free(keys);
  return order;
}

#define SP_T double
#define SP_S f64
#include "sparse_impl.h"

#define SP_T float
#define SP_S f32
#include "sparse_impl.h"

#define SP_T long double
#define SP_S ld
#include "sparse_impl.h"
