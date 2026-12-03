/** @file sparse_impl.h
 *  @brief The sparse kernels, written once and instantiated per element type by sparse.c.
 *
 *  Define SP_T (element type) and SP_S (suffix) before including; both are undefined at the end.
 *  The loops follow the C++ classes in sparse_coo.hpp, csr.hpp, csc.hpp, ell.hpp and dia.hpp
 *  exactly, so the results are identical.
 */
#define SP_CAT_(a, b) a##b
#define SP_CAT(a, b) SP_CAT_(a, b)
#define SP_FN(name) SP_CAT(SP_CAT(datamunge_linalg_, name), SP_CAT(_, SP_S))
#define SP_COO SP_CAT(datamunge_linalg_SparseCOO_, SP_S)
#define SP_CSR SP_CAT(datamunge_linalg_SparseCSR_, SP_S)
#define SP_CSC SP_CAT(datamunge_linalg_SparseCSC_, SP_S)
#define SP_ELL SP_CAT(datamunge_linalg_SparseELL_, SP_S)
#define SP_DIA SP_CAT(datamunge_linalg_SparseDIA_, SP_S)

datamunge_status SP_FN(coo_compress)(size_t* row_idx, size_t* col_idx, SP_T* values, size_t n, size_t* nnz) {
  *nnz = n;
  if (n == 0) return DATAMUNGE_OK;
  int sorted = 1;
  for (size_t i = 1; i < n && sorted; ++i)
    sorted = row_idx[i - 1] < row_idx[i] || (row_idx[i - 1] == row_idx[i] && col_idx[i - 1] <= col_idx[i]);
  if (sorted) {
    /* Already in order: merge in place. */
    size_t out = 0;
    for (size_t i = 0; i < n;) {
      const size_t r = row_idx[i], c = col_idx[i];
      SP_T sum = 0;
      size_t j = i;
      while (j < n && row_idx[j] == r && col_idx[j] == c) sum += values[j++];
      if (sum != 0) {
        row_idx[out] = r;
        col_idx[out] = c;
        values[out++] = sum;
      }
      i = j;
    }
    *nnz = out;
    return DATAMUNGE_OK;
  }

  size_t* order = stable_order(row_idx, col_idx, n);
  size_t* nr = (size_t*)datamunge_calloc(n, sizeof *nr);
  size_t* nc = (size_t*)datamunge_calloc(n, sizeof *nc);
  SP_T* nv = (SP_T*)datamunge_calloc(n, sizeof *nv);
  if (!order || !nr || !nc || !nv) {
    datamunge_free(order);
    datamunge_free(nr);
    datamunge_free(nc);
    datamunge_free(nv);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "COO compress: cannot allocate workspace for %zu entries", n);
  }
  size_t out = 0;
  for (size_t i = 0; i < n;) {
    const size_t r = row_idx[order[i]], c = col_idx[order[i]];
    SP_T sum = 0;
    size_t j = i;
    while (j < n && row_idx[order[j]] == r && col_idx[order[j]] == c) sum += values[order[j++]];
    if (sum != 0) {
      nr[out] = r;
      nc[out] = c;
      nv[out++] = sum;
    }
    i = j;
  }
  for (size_t k = 0; k < out; ++k) {
    row_idx[k] = nr[k];
    col_idx[k] = nc[k];
    values[k] = nv[k];
  }
  datamunge_free(order);
  datamunge_free(nr);
  datamunge_free(nc);
  datamunge_free(nv);
  *nnz = out;
  return DATAMUNGE_OK;
}

void SP_FN(SparseCOO_spmv)(SP_COO a, const SP_T* x, SP_T* y) {
  for (size_t i = 0; i < a.rows; ++i) y[i] = 0;
  for (size_t k = 0; k < a.nnz; ++k) y[a.row_idx[k]] += a.values[k] * x[a.col_idx[k]];
}

void SP_FN(SparseCOO_spmv_tiled)(SP_COO a, const SP_T* x, SP_T* y, size_t block_rows) {
  for (size_t i = 0; i < a.rows; ++i) y[i] = 0;
  size_t k = 0;
  for (size_t r0 = 0; r0 < a.rows && k < a.nnz; r0 += block_rows) {
    const size_t r1 = r0 + block_rows < a.rows ? r0 + block_rows : a.rows;
    while (k < a.nnz && a.row_idx[k] < r1) {
      y[a.row_idx[k]] += a.values[k] * x[a.col_idx[k]];
      ++k;
    }
  }
}

void SP_FN(SparseCSR_spmv)(SP_CSR a, const SP_T* x, SP_T* y) {
  for (size_t i = 0; i < a.rows; ++i) {
    SP_T sum = 0;
    for (size_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) sum += a.values[k] * x[a.col_idx[k]];
    y[i] = sum;
  }
}

void SP_FN(SparseCSC_spmv)(SP_CSC a, const SP_T* x, SP_T* y) {
  for (size_t i = 0; i < a.rows; ++i) y[i] = 0;
  for (size_t j = 0; j < a.cols; ++j)
    for (size_t k = a.col_ptr[j]; k < a.col_ptr[j + 1]; ++k) y[a.row_idx[k]] += a.values[k] * x[j];
}

void SP_FN(SparseELL_spmv)(SP_ELL a, const SP_T* x, SP_T* y) {
  for (size_t i = 0; i < a.rows; ++i) y[i] = 0;
  for (size_t i = 0; i < a.rows; ++i) {
    const size_t base = i * a.width;
    for (size_t p = 0; p < a.width; ++p) {
      const size_t c = a.col_idx[base + p];
      if (c != DATAMUNGE_LINALG_ELL_NO_ENTRY) y[i] += a.values[base + p] * x[c];
    }
  }
}

void SP_FN(SparseDIA_spmv)(SP_DIA a, const SP_T* x, SP_T* y) {
  for (size_t i = 0; i < a.rows; ++i) y[i] = 0;
  for (size_t d = 0; d < a.num_diags; ++d) {
    const ptrdiff_t off = a.offsets[d];
    const size_t row_start = off >= 0 ? 0 : (size_t)(-off);
    const size_t col_start = off >= 0 ? (size_t)off : 0;
    const size_t len = a.rows - row_start < a.cols - col_start ? a.rows - row_start : a.cols - col_start;
    for (size_t i = 0; i < len; ++i) y[row_start + i] += a.data[d * a.rows + row_start + i] * x[col_start + i];
  }
}

datamunge_status SP_FN(coo_to_csc)(SP_COO a, size_t* col_ptr, size_t* row_idx, SP_T* values) {
  size_t* order = stable_order(a.col_idx, a.row_idx, a.nnz);
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "COO to CSC: cannot allocate %zu entries", a.nnz);
  for (size_t i = 0; i < a.nnz; ++i) {
    row_idx[i] = a.row_idx[order[i]];
    values[i] = a.values[order[i]];
  }
  datamunge_free(order);
  for (size_t j = 0; j <= a.cols; ++j) col_ptr[j] = 0;
  for (size_t k = 0; k < a.nnz; ++k) ++col_ptr[a.col_idx[k] + 1];
  for (size_t j = 0; j < a.cols; ++j) col_ptr[j + 1] += col_ptr[j];
  return DATAMUNGE_OK;
}

datamunge_status SP_FN(coo_to_ell)(SP_COO a, size_t width, size_t* col_idx, SP_T* values) {
  for (size_t k = 0; k < a.rows * width; ++k) {
    col_idx[k] = DATAMUNGE_LINALG_ELL_NO_ENTRY;
    values[k] = 0;
  }
  if (a.rows == 0) return DATAMUNGE_OK;
  size_t* pos = (size_t*)datamunge_calloc(a.rows, sizeof *pos);
  if (!pos) return datamunge_error(DATAMUNGE_NO_MEMORY, "COO to ELL: cannot allocate %zu row positions", a.rows);
  for (size_t k = 0; k < a.nnz; ++k) {
    const size_t r = a.row_idx[k], p = pos[r]++;
    col_idx[r * width + p] = a.col_idx[k];
    values[r * width + p] = a.values[k];
  }
  datamunge_free(pos);
  return DATAMUNGE_OK;
}

void SP_FN(coo_to_dia)(SP_COO a, const ptrdiff_t* offsets, size_t num_diags, SP_T* data) {
  for (size_t k = 0; k < num_diags * a.rows; ++k) data[k] = 0;
  for (size_t k = 0; k < a.nnz; ++k) {
    const ptrdiff_t off = (ptrdiff_t)a.col_idx[k] - (ptrdiff_t)a.row_idx[k];
    size_t lo = 0, hi = num_diags; /* lower_bound */
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (offsets[mid] < off) lo = mid + 1;
      else hi = mid;
    }
    data[lo * a.rows + a.row_idx[k]] = a.values[k];
  }
}

void SP_FN(SparseCSR_to_coo)(SP_CSR a, size_t* row_idx, size_t* col_idx, SP_T* values) {
  size_t out = 0;
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t k = a.row_ptr[i]; k < a.row_ptr[i + 1]; ++k) {
      row_idx[out] = i;
      col_idx[out] = a.col_idx[k];
      values[out++] = a.values[k];
    }
}

void SP_FN(SparseCSC_to_coo)(SP_CSC a, size_t* row_idx, size_t* col_idx, SP_T* values) {
  size_t out = 0;
  for (size_t j = 0; j < a.cols; ++j)
    for (size_t k = a.col_ptr[j]; k < a.col_ptr[j + 1]; ++k) {
      row_idx[out] = a.row_idx[k];
      col_idx[out] = j;
      values[out++] = a.values[k];
    }
}

void SP_FN(SparseELL_to_coo)(SP_ELL a, size_t* row_idx, size_t* col_idx, SP_T* values, size_t* count) {
  size_t out = 0;
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t p = 0; p < a.width; ++p) {
      const size_t c = a.col_idx[i * a.width + p];
      if (c != DATAMUNGE_LINALG_ELL_NO_ENTRY) {
        row_idx[out] = i;
        col_idx[out] = c;
        values[out++] = a.values[i * a.width + p];
      }
    }
  *count = out;
}

void SP_FN(SparseDIA_to_coo)(SP_DIA a, size_t* row_idx, size_t* col_idx, SP_T* values, size_t* count) {
  size_t out = 0;
  for (size_t d = 0; d < a.num_diags; ++d) {
    const ptrdiff_t off = a.offsets[d];
    const size_t row_start = off >= 0 ? 0 : (size_t)(-off);
    const size_t col_start = off >= 0 ? (size_t)off : 0;
    const size_t len = a.rows - row_start < a.cols - col_start ? a.rows - row_start : a.cols - col_start;
    for (size_t i = 0; i < len; ++i) {
      const SP_T v = a.data[d * a.rows + row_start + i];
      if (v != 0) {
        row_idx[out] = row_start + i;
        col_idx[out] = col_start + i;
        values[out++] = v;
      }
    }
  }
  *count = out;
}

/* ------------------------------------------------------------------ diagonals (preconditioners.hpp) */

#define SP_MIN(a, b) ((a) < (b) ? (a) : (b))

void SP_FN(SparseCOO_diagonal)(SP_COO a, SP_T* d) {
  const size_t n = SP_MIN(a.rows, a.cols);
  for (size_t i = 0; i < n; ++i) d[i] = 0;
  for (size_t k = 0; k < a.nnz; ++k)
    if (a.row_idx[k] == a.col_idx[k]) d[a.row_idx[k]] += a.values[k];
}

void SP_FN(SparseCSR_diagonal)(SP_CSR a, SP_T* d) {
  const size_t n = SP_MIN(a.rows, a.cols);
  for (size_t i = 0; i < n; ++i) {
    d[i] = 0;
    for (size_t p = a.row_ptr[i]; p < a.row_ptr[i + 1]; ++p)
      if (a.col_idx[p] == i) {
        d[i] = a.values[p];
        break;
      }
  }
}

void SP_FN(SparseCSC_diagonal)(SP_CSC a, SP_T* d) {
  const size_t n = SP_MIN(a.rows, a.cols);
  for (size_t j = 0; j < n; ++j) {
    d[j] = 0;
    for (size_t p = a.col_ptr[j]; p < a.col_ptr[j + 1]; ++p)
      if (a.row_idx[p] == j) {
        d[j] = a.values[p];
        break;
      }
  }
}

void SP_FN(SparseELL_diagonal)(SP_ELL a, SP_T* d) {
  const size_t n = SP_MIN(a.rows, a.cols);
  for (size_t i = 0; i < n; ++i) {
    d[i] = 0;
    for (size_t p = 0; p < a.width; ++p) {
      const size_t c = a.col_idx[i * a.width + p];
      if (c == DATAMUNGE_LINALG_ELL_NO_ENTRY) break;
      if (c == i) {
        d[i] = a.values[i * a.width + p];
        break;
      }
    }
  }
}

void SP_FN(SparseDIA_diagonal)(SP_DIA a, SP_T* d) {
  const size_t n = SP_MIN(a.rows, a.cols);
  for (size_t i = 0; i < n; ++i) d[i] = 0;
  /* lower_bound of offset 0 in the sorted offsets */
  size_t lo = 0, hi = a.num_diags;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (a.offsets[mid] < 0)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo == a.num_diags || a.offsets[lo] != 0) return;
  for (size_t i = 0; i < n; ++i) d[i] = a.data[lo * a.rows + i];
}

void SP_FN(jacobi_inverse)(const SP_T* d, size_t n, SP_T* inv) {
  for (size_t i = 0; i < n; ++i) inv[i] = d[i] != 0 ? (SP_T)1 / d[i] : (SP_T)1;
}

void SP_FN(jacobi_apply)(const SP_T* inv, const SP_T* r, SP_T* z, size_t n) {
  for (size_t i = 0; i < n; ++i) z[i] = inv[i] * r[i];
}

#undef SP_MIN

#undef SP_CAT_
#undef SP_CAT
#undef SP_FN
#undef SP_COO
#undef SP_CSR
#undef SP_CSC
#undef SP_ELL
#undef SP_DIA
#undef SP_T
#undef SP_S
