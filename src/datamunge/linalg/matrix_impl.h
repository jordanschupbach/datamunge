/** @file matrix_impl.h
 *  @brief The Mat kernels of matrix.h, instantiated per floating type by matrix.c. Literal ports of
 *         the former matrix.cpp templates.
 *
 *  Define before including: DM_T, DM_S, DM_FABS, DM_EPS.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_FN(name) DM_SFX(DM_CAT(datamunge_linalg_, name))
#define DM_LOCAL(name) DM_SFX(DM_CAT(matrix_, name))
#define DM_MAT DM_CAT(datamunge_mat_, DM_S)
#define DM_CMAT DM_CAT(datamunge_cmat_, DM_S)
#define DM_CSR DM_SFX(datamunge_linalg_SparseCSR)
#define DM_AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define DM_NO_MEMORY datamunge_error(DATAMUNGE_NO_MEMORY, "Mat: out of memory")

static DM_MAT DM_LOCAL(mat)(DM_T* data, size_t rows, size_t cols) {
  DM_MAT m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static DM_CMAT DM_LOCAL(cmat)(const DM_T* data, size_t rows, size_t cols) {
  DM_CMAT m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static void DM_LOCAL(zero)(DM_MAT m) {
  for (size_t i = 0; i < m.rows; ++i)
    for (size_t j = 0; j < m.cols; ++j) DM_AT(m, i, j) = (DM_T)0;
}

DM_T DM_FN(csr_coefficient)(DM_CSR a, size_t row, size_t col) {
  size_t offset = 0;
  return datamunge_linalg_csr_find(a.row_ptr, a.col_idx, row, col, &offset) ? a.values[offset] : (DM_T)0;
}

datamunge_status DM_FN(SparseCSR_to_dense)(DM_CSR a, DM_MAT out) {
  if (out.rows != a.rows || out.cols != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_SparseCSR_to_dense: out shape mismatch");
  DM_LOCAL(zero)(out);
  for (size_t row = 0; row < a.rows; ++row)
    for (size_t k = a.row_ptr[row]; k < a.row_ptr[row + 1]; ++k) DM_AT(out, row, a.col_idx[k]) = a.values[k];
  return DATAMUNGE_OK;
}

size_t DM_FN(dense_to_csr_count)(DM_CMAT a) {
  size_t nnz = 0;
  for (size_t row = 0; row < a.rows; ++row)
    for (size_t col = 0; col < a.cols; ++col)
      if (DM_AT(a, row, col) != 0) ++nnz;
  return nnz;
}

void DM_FN(dense_to_csr)(DM_CMAT a, size_t* row_ptr, size_t* col_idx, DM_T* values) {
  size_t nnz = 0;
  row_ptr[0] = 0;
  for (size_t row = 0; row < a.rows; ++row) {
    for (size_t col = 0; col < a.cols; ++col)
      if (DM_AT(a, row, col) != 0) {
        col_idx[nnz] = col;
        values[nnz++] = DM_AT(a, row, col);
      }
    row_ptr[row + 1] = nnz;
  }
}

datamunge_status DM_FN(SparseCSR_transpose)(DM_CSR a, size_t* row_ptr, size_t* col_idx, DM_T* values) {
  const size_t rows = a.cols;
  if (rows == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SpMat transpose: too many rows");
  for (size_t i = 0; i <= rows; ++i) row_ptr[i] = 0;
  for (size_t k = 0; k < a.nnz; ++k) ++row_ptr[a.col_idx[k] + 1];
  for (size_t row = 0; row < rows; ++row) row_ptr[row + 1] += row_ptr[row];
  size_t* next = (size_t*)datamunge_alloc((rows + 1) * sizeof *next);
  if (!next) return DM_NO_MEMORY;
  memcpy(next, row_ptr, (rows + 1) * sizeof *next);
  for (size_t row = 0; row < a.rows; ++row)
    for (size_t k = a.row_ptr[row]; k < a.row_ptr[row + 1]; ++k) {
      const size_t position = next[a.col_idx[k]]++;
      col_idx[position] = row;
      values[position] = a.values[k];
    }
  datamunge_free(next);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(matrix_multiply_dense)(DM_CMAT a, int ta, DM_CMAT b, int tb, DM_MAT out) {
  const size_t rows = ta ? a.cols : a.rows, inner = ta ? a.rows : a.cols, cols = tb ? b.rows : b.cols;
  if ((tb ? b.cols : b.rows) != inner || out.rows != rows || out.cols != cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat: product dimensions do not match");
  DM_LOCAL(zero)(out);
  for (size_t i = 0; i < rows; ++i)
    for (size_t k = 0; k < inner; ++k) {
      const DM_T value = ta ? DM_AT(a, k, i) : DM_AT(a, i, k);
      for (size_t j = 0; j < cols; ++j) DM_AT(out, i, j) += value * (tb ? DM_AT(b, j, k) : DM_AT(b, k, j));
    }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(matrix_multiply_sparse_dense)(DM_CSR a, int ta, DM_CMAT b, int tb, DM_MAT out) {
  if ((ta ? a.rows : a.cols) != (tb ? b.cols : b.rows) || out.rows != (ta ? a.cols : a.rows) ||
      out.cols != (tb ? b.rows : b.cols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat: product dimensions do not match");
  DM_LOCAL(zero)(out);
  for (size_t row = 0; row < a.rows; ++row)
    for (size_t k = a.row_ptr[row]; k < a.row_ptr[row + 1]; ++k) {
      const size_t i = ta ? a.col_idx[k] : row, inner = ta ? row : a.col_idx[k];
      for (size_t j = 0; j < out.cols; ++j)
        DM_AT(out, i, j) += a.values[k] * (tb ? DM_AT(b, j, inner) : DM_AT(b, inner, j));
    }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(matrix_multiply_dense_sparse)(DM_CMAT a, int ta, DM_CSR b, int tb, DM_MAT out) {
  if ((ta ? a.rows : a.cols) != (tb ? b.cols : b.rows) || out.rows != (ta ? a.cols : a.rows) ||
      out.cols != (tb ? b.rows : b.cols))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat: product dimensions do not match");
  DM_LOCAL(zero)(out);
  for (size_t row = 0; row < b.rows; ++row)
    for (size_t k = b.row_ptr[row]; k < b.row_ptr[row + 1]; ++k) {
      const size_t inner = tb ? b.col_idx[k] : row, j = tb ? row : b.col_idx[k];
      for (size_t i = 0; i < out.rows; ++i)
        DM_AT(out, i, j) += (ta ? DM_AT(a, inner, i) : DM_AT(a, i, inner)) * b.values[k];
    }
  return DATAMUNGE_OK;
}

static int DM_LOCAL(by_index)(const void* x, const void* y) {
  const size_t a = *(const size_t*)x, b = *(const size_t*)y;
  return a < b ? -1 : a > b;
}

datamunge_status DM_FN(SparseCSR_multiply)(DM_CSR a, DM_CSR b, size_t* row_ptr, size_t** col_idx, DM_T** values,
                                           size_t* nnz) {
  *col_idx = NULL;
  *values = NULL;
  *nnz = 0;
  if (a.cols != b.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat: product dimensions do not match");
  datamunge_status status = DATAMUNGE_OK;
  /* Per row: an accumulator per touched column (std::map in C++: value-initialised, then +=),
   * emitted in column order without the zero sums. */
  DM_T* acc = (DM_T*)datamunge_calloc(b.cols + 1, sizeof *acc);
  unsigned char* seen = (unsigned char*)datamunge_calloc(b.cols + 1, 1);
  size_t* touched = (size_t*)datamunge_calloc(b.cols + 1, sizeof *touched);
  size_t capacity = 16, count = 0;
  size_t* cols = (size_t*)datamunge_alloc(capacity * sizeof *cols);
  DM_T* vals = (DM_T*)datamunge_alloc(capacity * sizeof *vals);
  if (!acc || !seen || !touched || !cols || !vals) {
    status = DM_NO_MEMORY;
    goto fail;
  }
  row_ptr[0] = 0;
  for (size_t row = 0; row < a.rows; ++row) {
    size_t used = 0;
    for (size_t k = a.row_ptr[row]; k < a.row_ptr[row + 1]; ++k) {
      const size_t inner = a.col_idx[k];
      for (size_t j = b.row_ptr[inner]; j < b.row_ptr[inner + 1]; ++j) {
        const size_t c = b.col_idx[j];
        if (!seen[c]) {
          seen[c] = 1;
          acc[c] = (DM_T)0;
          touched[used++] = c;
        }
        acc[c] += a.values[k] * b.values[j];
      }
    }
    if (used > 1) qsort(touched, used, sizeof *touched, DM_LOCAL(by_index));
    for (size_t t = 0; t < used; ++t) {
      const size_t c = touched[t];
      seen[c] = 0;
      if (acc[c] == (DM_T)0) continue;
      if (count == capacity) {
        size_t* grown_cols = (size_t*)datamunge_realloc(cols, 2 * capacity * sizeof *cols);
        if (!grown_cols) {
          status = DM_NO_MEMORY;
          goto fail;
        }
        cols = grown_cols;
        DM_T* grown_vals = (DM_T*)datamunge_realloc(vals, 2 * capacity * sizeof *vals);
        if (!grown_vals) {
          status = DM_NO_MEMORY;
          goto fail;
        }
        vals = grown_vals;
        capacity *= 2;
      }
      cols[count] = c;
      vals[count++] = acc[c];
    }
    row_ptr[row + 1] = count;
  }
  datamunge_free(acc);
  datamunge_free(seen);
  datamunge_free(touched);
  *col_idx = cols;
  *values = vals;
  *nnz = count;
  return DATAMUNGE_OK;
fail:
  datamunge_free(acc);
  datamunge_free(seen);
  datamunge_free(touched);
  datamunge_free(cols);
  datamunge_free(vals);
  return status;
}

datamunge_status DM_FN(matrix_solve_system)(DM_CMAT a, DM_CMAT b, DM_MAT x) {
  if (a.rows < a.cols || a.rows != b.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "solve(A,B): incompatible dimensions or wide coefficient matrix");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j)
      if (!isfinite(DM_AT(a, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "solve: coefficient matrix must be finite");
  for (size_t i = 0; i < b.rows; ++i)
    for (size_t j = 0; j < b.cols; ++j)
      if (!isfinite(DM_AT(b, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "solve: right-hand sides must be finite");
  const size_t n = a.rows, m = a.cols;
  datamunge_status status = DATAMUNGE_OK;
  if (n == m) {
    DM_T* lu = (DM_T*)datamunge_calloc(n * n + 1, sizeof *lu);
    size_t* piv = (size_t*)datamunge_calloc(n + 1, sizeof *piv);
    if (!lu || !piv) {
      status = DM_NO_MEMORY;
    } else {
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) lu[i * n + j] = DM_AT(a, i, j);
      int singular = 0;
      status = DM_FN(lu)(DM_LOCAL(mat)(lu, n, n), piv, &singular);
      if (status == DATAMUNGE_OK && singular)
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "solve: coefficient matrix is singular");
      if (status == DATAMUNGE_OK) status = DM_FN(LUDecomposition_solve_matrix)(DM_LOCAL(cmat)(lu, n, n), piv, 0, b, x);
    }
    datamunge_free(lu);
    datamunge_free(piv);
    return status;
  }
  DM_T* Q = (DM_T*)datamunge_calloc(n * n + 1, sizeof *Q);
  DM_T* R = (DM_T*)datamunge_calloc(n * m + 1, sizeof *R);
  if (!Q || !R) {
    status = DM_NO_MEMORY;
  } else {
    status = DM_FN(qr)(a, DM_LOCAL(mat)(Q, n, n), DM_LOCAL(mat)(R, n, m));
    const DM_CMAT Qc = DM_LOCAL(cmat)(Q, n, n), Rc = DM_LOCAL(cmat)(R, n, m);
    if (status == DATAMUNGE_OK && !DM_FN(QRDecomposition_is_full_rank)(Qc, Rc, (DM_T)-1))
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "solve: coefficient matrix is rank-deficient; use SVD");
    if (status == DATAMUNGE_OK) status = DM_FN(QRDecomposition_solve_matrix)(Qc, Rc, b, x);
  }
  datamunge_free(Q);
  datamunge_free(R);
  return status;
}

/* ------------------------------------------------------------------ powers (n x n row-major buffers) */

static datamunge_status DM_LOCAL(validate_power)(DM_CMAT a) {
  if (a.rows != a.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat power: matrix must be square");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j)
      if (!isfinite(DM_AT(a, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat power: coefficients must be finite");
  return DATAMUNGE_OK;
}

static datamunge_status DM_LOCAL(check_result)(const DM_T* m, size_t count) {
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(m[i])) return datamunge_error(DATAMUNGE_OVERFLOW, "Mat power: result overflowed");
  return DATAMUNGE_OK;
}

/* Max absolute row sum of m - diagonal I, accumulated in long double. */
static long double DM_LOCAL(power_norm)(const DM_T* m, size_t n, DM_T diagonal) {
  long double result = 0;
  for (size_t i = 0; i < n; ++i) {
    long double row = 0;
    for (size_t j = 0; j < n; ++j) row += fabsl((long double)m[i * n + j] - (i == j ? diagonal : (DM_T)0));
    result = result < row ? row : result;
  }
  return result;
}

/* out = a b with an overflow check (out must not alias a or b). */
static datamunge_status DM_LOCAL(power_product)(const DM_T* a, const DM_T* b, DM_T* out, size_t n) {
  DATAMUNGE_TRY(DM_FN(matrix_multiply_dense)(DM_LOCAL(cmat)(a, n, n), 0, DM_LOCAL(cmat)(b, n, n), 0,
                                             DM_LOCAL(mat)(out, n, n)));
  return DM_LOCAL(check_result)(out, n * n);
}

static void DM_LOCAL(set_identity)(DM_T* m, size_t n) {
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) m[i * n + j] = i == j ? (DM_T)1 : (DM_T)0;
}

static void DM_LOCAL(swap)(DM_T** a, DM_T** b) {
  DM_T* t = *a;
  *a = *b;
  *b = t;
}

/* integer_power on a validated n x n buffer m (overwritten); result in *result. Buffers: 3 of n*n. */
static datamunge_status DM_LOCAL(integer_power)(DM_T* m, size_t n, uintmax_t magnitude, int negative, DM_T* out) {
  const size_t nn = n * n;
  DM_T* block = (DM_T*)datamunge_calloc(2 * nn + 1, sizeof *block);
  if (!block) return DM_NO_MEMORY;
  DM_T *matrix = m, *result = block, *tmp = block + nn, *spare = out;
  datamunge_status status = DATAMUNGE_OK;
  DM_LOCAL(set_identity)(result, n);
  if (negative && magnitude != 0) {
    status = DM_FN(matrix_solve_system)(DM_LOCAL(cmat)(matrix, n, n), DM_LOCAL(cmat)(result, n, n),
                                        DM_LOCAL(mat)(tmp, n, n));
    if (status == DATAMUNGE_OK) status = DM_LOCAL(check_result)(tmp, nn);
    if (status != DATAMUNGE_OK) goto done;
    DM_LOCAL(swap)(&matrix, &tmp);
  }
  while (magnitude != 0) {
    if (magnitude & 1) {
      status = DM_LOCAL(power_product)(result, matrix, tmp, n);
      if (status != DATAMUNGE_OK) goto done;
      DM_LOCAL(swap)(&result, &tmp);
    }
    magnitude >>= 1;
    if (magnitude != 0) {
      status = DM_LOCAL(power_product)(matrix, matrix, tmp, n);
      if (status != DATAMUNGE_OK) goto done;
      DM_LOCAL(swap)(&matrix, &tmp);
    }
  }
  if (result != spare) memcpy(spare, result, nn * sizeof *spare);
done:
  datamunge_free(block);
  return status;
}

datamunge_status DM_FN(matrix_integer_power)(DM_CMAT a, uintmax_t magnitude, int negative, DM_MAT out) {
  DATAMUNGE_TRY(DM_LOCAL(validate_power)(a));
  const size_t n = a.rows;
  if (out.rows != n || out.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_matrix_integer_power: out shape mismatch");
  DM_T* block = (DM_T*)datamunge_calloc(2 * n * n + 1, sizeof *block);
  if (!block) return DM_NO_MEMORY;
  DM_T *m = block, *r = block + n * n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) m[i * n + j] = DM_AT(a, i, j);
  const datamunge_status status = DM_LOCAL(integer_power)(m, n, magnitude, negative, r);
  if (status == DATAMUNGE_OK)
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j) DM_AT(out, i, j) = r[i * n + j];
  datamunge_free(block);
  return status;
}

/* Principal square root by the coupled Denman-Beavers iteration; m is n x n, result in y. */
static datamunge_status DM_LOCAL(square_root)(const DM_T* m, size_t n, DM_T* y) {
  const size_t nn = n * n;
  DM_T* block = (DM_T*)datamunge_calloc(6 * nn + 1, sizeof *block);
  if (!block) return DM_NO_MEMORY;
  DM_T *z = block, *unit = block + nn, *inv_y = block + 2 * nn, *inv_z = block + 3 * nn, *residual = block + 4 * nn,
       *yz = block + 5 * nn;
  datamunge_status status = DATAMUNGE_OK;
  memcpy(y, m, nn * sizeof *y);
  DM_LOCAL(set_identity)(z, n);
  DM_LOCAL(set_identity)(unit, n);
  const long double tolerance = (long double)((DM_T)32 * DM_EPS);
  const long double norm = DM_LOCAL(power_norm)(m, n, (DM_T)0);
  const long double scale = 1.0L < norm ? norm : 1.0L;
  for (unsigned iteration = 0; iteration < 100; ++iteration) {
    status = DM_FN(matrix_solve_system)(DM_LOCAL(cmat)(y, n, n), DM_LOCAL(cmat)(unit, n, n), DM_LOCAL(mat)(inv_y, n, n));
    if (status != DATAMUNGE_OK) goto done;
    status = DM_FN(matrix_solve_system)(DM_LOCAL(cmat)(z, n, n), DM_LOCAL(cmat)(unit, n, n), DM_LOCAL(mat)(inv_z, n, n));
    if (status != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < nn; ++k) {
      y[k] = y[k] / (DM_T)2 + inv_z[k] / (DM_T)2;
      z[k] = z[k] / (DM_T)2 + inv_y[k] / (DM_T)2;
    }
    if ((status = DM_LOCAL(check_result)(y, nn)) != DATAMUNGE_OK) goto done;
    if ((status = DM_LOCAL(check_result)(z, nn)) != DATAMUNGE_OK) goto done;
    if ((status = DM_LOCAL(power_product)(y, y, residual, n)) != DATAMUNGE_OK) goto done;
    for (size_t k = 0; k < nn; ++k) residual[k] -= m[k];
    if (DM_LOCAL(power_norm)(residual, n, (DM_T)0) <= tolerance * scale) {
      if ((status = DM_LOCAL(power_product)(y, z, yz, n)) != DATAMUNGE_OK) goto done;
      if (DM_LOCAL(power_norm)(yz, n, (DM_T)1) <= tolerance) goto done;
    }
  }
  status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Mat power: principal square-root iteration did not converge");
done:
  datamunge_free(block);
  return status;
}

datamunge_status DM_FN(matrix_real_power)(DM_CMAT a, long double exponent, DM_MAT out) {
  DATAMUNGE_TRY(DM_LOCAL(validate_power)(a));
  if (!isfinite(exponent)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Mat power: exponent must be finite");
  const size_t n = a.rows, nn = n * n;
  if (out.rows != n || out.cols != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_matrix_real_power: out shape mismatch");
  const long double whole = truncl(exponent);
  const long double fraction = exponent - whole;
  const long double integer_limit = ldexpl(1.0L, (int)(sizeof(uintmax_t) * CHAR_BIT));
  if (fabsl(whole) >= integer_limit)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Mat power: integral exponent exceeds uintmax_t range");
  if (fraction == 0) return DM_FN(matrix_integer_power)(a, (uintmax_t)fabsl(whole), whole < 0, out);
  DM_T* block = (DM_T*)datamunge_calloc(7 * nn + 1, sizeof *block);
  if (!block) return DM_NO_MEMORY;
  DM_T *matrix = block, *reduced = block + nn, *root = block + 2 * nn, *h = block + 3 * nn, *sum = block + 4 * nn,
       *term = block + 5 * nn, *tmp = block + 6 * nn;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) matrix[i * n + j] = DM_AT(a, i, j);
  int diagonal = 1;
  DM_T maximum = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      diagonal = diagonal && (i == j || matrix[i * n + j] == 0);
      const DM_T v = DM_FABS(matrix[i * n + j]);
      maximum = maximum < v ? v : maximum;
    }
  if (diagonal) {
    DM_LOCAL(set_identity)(sum, n);
    for (size_t i = 0; i < n; ++i) {
      const DM_T d = matrix[i * n + i];
      if (d < 0 || (d == 0 && exponent < 0)) {
        status = datamunge_error(DATAMUNGE_DOMAIN_ERROR,
                                 "Mat power: fractional diagonal power is outside the real principal domain");
        goto done;
      }
      sum[i * n + i] = (DM_T)powl((long double)d, exponent);
    }
    if ((status = DM_LOCAL(check_result)(sum, nn)) != DATAMUNGE_OK) goto done;
    goto write;
  }
  for (size_t k = 0; k < nn; ++k) reduced[k] = matrix[k] / maximum;
  {
    unsigned roots = 0;
    while (DM_LOCAL(power_norm)(reduced, n, (DM_T)1) > 0.5L) {
      if (roots == 32) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                                 "Mat power: could not scale matrix into the Taylor convergence region");
        goto done;
      }
      if ((status = DM_LOCAL(square_root)(reduced, n, root)) != DATAMUNGE_OK) goto done;
      DM_LOCAL(swap)(&reduced, &root);
      ++roots;
    }
    memcpy(h, reduced, nn * sizeof *h);
    for (size_t i = 0; i < n; ++i) h[i * n + i] -= (DM_T)1;
    const long double rho = DM_LOCAL(power_norm)(h, n, (DM_T)0);
    DM_LOCAL(set_identity)(sum, n);
    memcpy(term, sum, nn * sizeof *term);
    int converged = rho == 0;
    for (unsigned k = 1; k <= 256 && !converged; ++k) {
      if ((status = DM_LOCAL(power_product)(term, h, tmp, n)) != DATAMUNGE_OK) goto done;
      DM_LOCAL(swap)(&term, &tmp);
      const DM_T coefficient = (DM_T)((fraction - (long double)(k - 1)) / (long double)k);
      for (size_t idx = 0; idx < nn; ++idx) {
        term[idx] *= coefficient;
        sum[idx] += term[idx];
      }
      if ((status = DM_LOCAL(check_result)(sum, nn)) != DATAMUNGE_OK) goto done;
      const long double sum_norm = DM_LOCAL(power_norm)(sum, n, (DM_T)0);
      converged = DM_LOCAL(power_norm)(term, n, (DM_T)0) * rho / (1 - rho) <=
                  (long double)DM_EPS * (1.0L < sum_norm ? sum_norm : 1.0L);
    }
    if (!converged) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Mat power: binomial Taylor series did not converge");
      goto done;
    }
    for (unsigned i = 0; i < roots; ++i) {
      if ((status = DM_LOCAL(power_product)(sum, sum, tmp, n)) != DATAMUNGE_OK) goto done;
      DM_LOCAL(swap)(&sum, &tmp);
    }
  }
  {
    const long double scalar = powl((long double)maximum, fraction);
    for (size_t k = 0; k < nn; ++k) sum[k] = (DM_T)(sum[k] * scalar);
    if ((status = DM_LOCAL(check_result)(sum, nn)) != DATAMUNGE_OK) goto done;
  }
  if (whole != 0) {
    /* integer part (matrix buffer is reused), then multiply */
    if ((status = DM_LOCAL(integer_power)(matrix, n, (uintmax_t)fabsl(whole), whole < 0, h)) != DATAMUNGE_OK)
      goto done;
    if ((status = DM_LOCAL(power_product)(h, sum, tmp, n)) != DATAMUNGE_OK) goto done;
    DM_LOCAL(swap)(&sum, &tmp);
  }
write:
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) DM_AT(out, i, j) = sum[i * n + j];
done:
  datamunge_free(block);
  return status;
}

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_FN
#undef DM_LOCAL
#undef DM_MAT
#undef DM_CMAT
#undef DM_CSR
#undef DM_AT
#undef DM_NO_MEMORY
#undef DM_T
#undef DM_S
#undef DM_FABS
#undef DM_EPS
