/** @file least_squares_impl.h
 *  @brief The routines of least_squares.h, instantiated per floating type by least_squares.c.
 *
 *  Define before including: DM_T, DM_S, DM_SQRT.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_FN(name) DM_SFX(DM_CAT(datamunge_linalg_, name))
#define DM_MAT DM_CAT(datamunge_mat_, DM_S)
#define DM_CMAT DM_CAT(datamunge_cmat_, DM_S)
#define DM_CVEC DM_CAT(datamunge_cvec_, DM_S)
#define DM_VEC DM_CAT(datamunge_vec_, DM_S)
#define DM_AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define DM_V(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])
#define DM_MATOF DM_SFX(datamunge_mat)
#define DM_NO_MEMORY datamunge_error(DATAMUNGE_NO_MEMORY, "least_squares: out of memory")

static DM_MAT DM_SFX(ls_mat)(DM_T* data, size_t rows, size_t cols) {
  DM_MAT m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static DM_CMAT DM_SFX(ls_cmat)(const DM_T* data, size_t rows, size_t cols) {
  DM_CMAT m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static DM_CVEC DM_SFX(ls_cvec)(const DM_T* data, size_t n) {
  DM_CVEC v;
  v.data = data;
  v.size = n;
  v.stride = 1;
  return v;
}

static DM_VEC DM_SFX(ls_vec)(DM_T* data, size_t n) {
  DM_VEC v;
  v.data = data;
  v.size = n;
  v.stride = 1;
  return v;
}

datamunge_status DM_FN(gram)(DM_CMAT X, DM_MAT G) {
  const size_t n = X.rows, p = X.cols;
  if (G.rows != p || G.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_gram: G shape mismatch");
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) DM_AT(G, a, b) = (DM_T)0;
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < p; ++a) {
      const DM_T xa = DM_AT(X, i, a);
      for (size_t b = a; b < p; ++b) DM_AT(G, a, b) += xa * DM_AT(X, i, b);
    }
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < a; ++b) DM_AT(G, a, b) = DM_AT(G, b, a);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(least_squares)(DM_CMAT X, DM_CVEC y, datamunge_linalg_LeastSquaresMethod method,
                                      DM_T* coefficients, DM_T* residuals, DM_T* residual_norm, size_t* rank) {
  const size_t n = X.rows, p = X.cols;
  if (y.size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least_squares: y.size() != X.rows()");
  if (n < p) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least_squares: X has fewer rows than columns");
  datamunge_status status = DATAMUNGE_OK;
  DM_T *a = NULL, *b = NULL, *c = NULL;
  const DM_VEC coef = DM_SFX(ls_vec)(coefficients, p);
  switch (method) {
    case DATAMUNGE_LINALG_LEAST_SQUARES_NORMAL_EQUATIONS: {
      a = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T)); /* X^T X */
      b = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T)); /* L */
      c = (DM_T*)datamunge_calloc(p + 1, sizeof(DM_T));     /* X^T y */
      if (!a || !b || !c) {
        status = DM_NO_MEMORY;
        goto done;
      }
      status = DM_FN(gram)(X, DM_SFX(ls_mat)(a, p, p));
      if (status != DATAMUNGE_OK) goto done;
      int ok = 0;
      status = DM_FN(cholesky)(DM_SFX(ls_cmat)(a, p, p), DM_SFX(ls_mat)(b, p, p), &ok);
      if (status != DATAMUNGE_OK) goto done;
      if (!ok) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "least_squares: X^T X is not numerically positive definite");
        goto done;
      }
      for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < p; ++j) c[j] += DM_AT(X, i, j) * DM_V(y, i);
      status = DM_FN(CholeskyDecomposition_solve)(DM_SFX(ls_cmat)(b, p, p), ok, DM_SFX(ls_cvec)(c, p), coef);
      *rank = p;
      break;
    }
    case DATAMUNGE_LINALG_LEAST_SQUARES_HOUSEHOLDER_QR: {
      a = (DM_T*)datamunge_calloc(n * n + 1, sizeof(DM_T)); /* Q */
      b = (DM_T*)datamunge_calloc(n * p + 1, sizeof(DM_T)); /* R */
      if (!a || !b) {
        status = DM_NO_MEMORY;
        goto done;
      }
      status = DM_FN(qr)(X, DM_SFX(ls_mat)(a, n, n), DM_SFX(ls_mat)(b, n, p));
      if (status != DATAMUNGE_OK) goto done;
      const DM_CMAT Q = DM_SFX(ls_cmat)(a, n, n), R = DM_SFX(ls_cmat)(b, n, p);
      if (!DM_FN(QRDecomposition_is_full_rank)(Q, R, (DM_T)-1)) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                                 "least_squares: X is rank-deficient; use LeastSquaresMethod::SVD");
        goto done;
      }
      status = DM_FN(QRDecomposition_solve)(Q, R, y, coef);
      *rank = p;
      break;
    }
    case DATAMUNGE_LINALG_LEAST_SQUARES_SVD: {
      a = (DM_T*)datamunge_calloc(n * p + 1, sizeof(DM_T)); /* U */
      b = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T)); /* V */
      c = (DM_T*)datamunge_calloc(p + 1, sizeof(DM_T));     /* s */
      if (!a || !b || !c) {
        status = DM_NO_MEMORY;
        goto done;
      }
      datamunge_linalg_SVDInfo info;
      status = DM_FN(svd)(X, (DM_T)0, 60, DM_SFX(ls_mat)(a, n, p), c, DM_SFX(ls_mat)(b, p, p), &info);
      if (status != DATAMUNGE_OK) goto done;
      const DM_CMAT U = DM_SFX(ls_cmat)(a, n, p), V = DM_SFX(ls_cmat)(b, p, p);
      status = DM_FN(SVDDecomposition_solve)(U, c, V, (DM_T)-1, y, coef);
      *rank = DM_FN(SVDDecomposition_rank)(c, p, n, p, (DM_T)-1);
      break;
    }
    default: status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least_squares: unknown method"); goto done;
  }
  if (status != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < n; ++i) residuals[i] = DM_V(y, i);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) residuals[i] -= DM_AT(X, i, j) * coefficients[j];
  {
    DM_T ss = (DM_T)0;
    for (size_t i = 0; i < n; ++i) ss += residuals[i] * residuals[i];
    *residual_norm = DM_SQRT(ss);
  }
done:
  datamunge_free(a);
  datamunge_free(b);
  datamunge_free(c);
  return status;
}

datamunge_status DM_FN(relative_error)(const DM_T* x, size_t n, const DM_T* reference, size_t m, DM_T* error) {
  if (n != m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "relative_error: length mismatch");
  DM_T num = (DM_T)0, den = (DM_T)0;
  for (size_t i = 0; i < n; ++i) {
    num += (x[i] - reference[i]) * (x[i] - reference[i]);
    den += reference[i] * reference[i];
  }
  *error = DM_SQRT(num / den);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(backward_error)(DM_CMAT A, const DM_T* x, size_t nx, const DM_T* b, size_t nb, DM_T* error) {
  if (nx != A.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*(vector): x.size() != cols");
  if (nb > A.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "backward_error: b is longer than A.rows()");
  DM_T* Ax = (DM_T*)datamunge_calloc(A.rows + 1, sizeof(DM_T));
  if (!Ax) return DM_NO_MEMORY;
  const datamunge_status s = DM_FN(dense_matvec)(A, DM_SFX(ls_cvec)(x, nx), DM_SFX(ls_vec)(Ax, A.rows));
  if (s != DATAMUNGE_OK) {
    datamunge_free(Ax);
    return s;
  }
  DM_T r = (DM_T)0, norm_x = (DM_T)0, norm_b = (DM_T)0;
  for (size_t i = 0; i < nb; ++i) {
    r += (b[i] - Ax[i]) * (b[i] - Ax[i]);
    norm_b += b[i] * b[i];
  }
  for (size_t i = 0; i < nx; ++i) norm_x += x[i] * x[i];
  datamunge_free(Ax);
  *error = DM_SQRT(r) / (DM_FN(dense_norm_frobenius)(A) * DM_SQRT(norm_x) + DM_SQRT(norm_b));
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(vandermonde)(const DM_T* x, size_t n, size_t degree, DM_MAT V) {
  if (V.rows != n || V.cols != degree + 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_vandermonde: V shape mismatch");
  for (size_t i = 0; i < n; ++i) {
    DM_AT(V, i, 0) = (DM_T)1;
    for (size_t j = 1; j <= degree; ++j) DM_AT(V, i, j) = DM_AT(V, i, j - 1) * x[i];
  }
  return DATAMUNGE_OK;
}

void DM_FN(equilibrate_columns)(DM_MAT X) {
  for (size_t j = 0; j < X.cols; ++j) {
    DM_T norm = (DM_T)0;
    for (size_t i = 0; i < X.rows; ++i) norm += DM_AT(X, i, j) * DM_AT(X, i, j);
    norm = DM_SQRT(norm);
    if (norm == (DM_T)0) continue;
    for (size_t i = 0; i < X.rows; ++i) DM_AT(X, i, j) /= norm;
  }
}

void DM_FN(standardize_columns)(DM_MAT X) {
  const size_t n = X.rows;
  for (size_t j = 0; j < X.cols; ++j) {
    DM_T mean = (DM_T)0;
    for (size_t i = 0; i < n; ++i) mean += DM_AT(X, i, j);
    mean /= (DM_T)n;
    DM_T ss = (DM_T)0;
    for (size_t i = 0; i < n; ++i) ss += (DM_AT(X, i, j) - mean) * (DM_AT(X, i, j) - mean);
    const DM_T sd = DM_SQRT(ss / (DM_T)(n - 1));
    for (size_t i = 0; i < n; ++i) DM_AT(X, i, j) = sd > (DM_T)0 ? (DM_AT(X, i, j) - mean) / sd : (DM_T)0;
  }
}

datamunge_status DM_FN(correlation_matrix)(DM_CMAT X, DM_MAT R) {
  const size_t n = X.rows, p = X.cols;
  DM_T* Z = (DM_T*)datamunge_calloc(n * p + 1, sizeof(DM_T));
  if (!Z) return DM_NO_MEMORY;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) Z[i * p + j] = DM_AT(X, i, j);
  DM_FN(standardize_columns)(DM_SFX(ls_mat)(Z, n, p));
  const datamunge_status s = DM_FN(gram)(DM_SFX(ls_cmat)(Z, n, p), R);
  datamunge_free(Z);
  if (s != DATAMUNGE_OK) return s;
  const DM_T scale = (DM_T)1 / (DM_T)(n - 1);
  for (size_t a = 0; a < p; ++a)
    for (size_t b = 0; b < p; ++b) DM_AT(R, a, b) = DM_AT(R, a, b) * scale;
  return DATAMUNGE_OK;
}

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_FN
#undef DM_MAT
#undef DM_CMAT
#undef DM_CVEC
#undef DM_VEC
#undef DM_AT
#undef DM_V
#undef DM_MATOF
#undef DM_NO_MEMORY
#undef DM_T
#undef DM_S
#undef DM_SQRT
