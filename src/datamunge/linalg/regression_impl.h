/** @file regression_impl.h
 *  @brief The regressions of regression.h, instantiated per floating type by regression.c.
 *
 *  Define before including: DM_T, DM_S, DM_SQRT, and DM_SPARSE (1 for the sparse variant).
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_FN(name) DM_SFX(DM_CAT(datamunge_linalg_, name))
#define DM_LOCAL(name) DM_SFX(DM_CAT(DM_CAT(regression, DM_SPARSE), DM_CAT(_, name)))
#define DM_MAT DM_CAT(datamunge_mat_, DM_S)
#define DM_CMAT DM_CAT(datamunge_cmat_, DM_S)
#define DM_CVEC DM_CAT(datamunge_cvec_, DM_S)
#define DM_VEC DM_CAT(datamunge_vec_, DM_S)
#define DM_SUMMARY DM_SFX(datamunge_linalg_RegressionSummary)
#define DM_AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define DM_V(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])
#define DM_NO_MEMORY datamunge_error(DATAMUNGE_NO_MEMORY, "regression: out of memory")

static datamunge_status DM_LOCAL(validate)(size_t rows, size_t cols, size_t y_size, const char* fn) {
  if (rows != y_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: X.rows() must equal y.size()", fn);
  if (rows < cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: require X.rows() >= X.cols()", fn);
  if (rows == cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need X.rows() > X.cols() to estimate variance", fn);
  return DATAMUNGE_OK;
}

static datamunge_status DM_LOCAL(check_outputs)(DM_MAT covariance, size_t p, const char* fn) {
  if (covariance.rows != p || covariance.cols != p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: covariance shape mismatch", fn);
  return DATAMUNGE_OK;
}

/* regression_detail::fill_summary */
static void DM_LOCAL(fill_summary)(const DM_T* y, size_t n, const DM_T* fitted, const DM_T* residuals,
                                   size_t predictor_count, DM_SUMMARY* s) {
  DM_T sum = (DM_T)0;
  for (size_t i = 0; i < n; ++i) sum += y[i];
  const DM_T y_bar = sum / (DM_T)n;
  DM_T rss = (DM_T)0, ess = (DM_T)0, tss = (DM_T)0;
  for (size_t i = 0; i < n; ++i) {
    const DM_T r = residuals[i];
    const DM_T f = fitted[i] - y_bar;
    const DM_T d = y[i] - y_bar;
    rss += r * r;
    ess += f * f;
    tss += d * d;
  }
  s->residual_sum_of_squares = rss;
  s->explained_sum_of_squares = ess;
  s->total_sum_of_squares = tss;
  s->observations = n;
  s->predictors = predictor_count;
  s->degrees_of_freedom = n - predictor_count;
  s->sigma2 = rss / (DM_T)s->degrees_of_freedom;
  s->sigma = DM_SQRT(s->sigma2);
  s->r_squared = tss == (DM_T)0 ? (rss == (DM_T)0 ? (DM_T)1 : (DM_T)0) : ((DM_T)1 - rss / tss);
  if (n > 1 && tss != (DM_T)0)
    s->adjusted_r_squared =
        (DM_T)1 - ((DM_T)1 - s->r_squared) * ((DM_T)(n - 1) / (DM_T)s->degrees_of_freedom);
  else
    s->adjusted_r_squared = s->r_squared;
}

static void DM_LOCAL(standard_errors)(DM_MAT covariance, size_t p, DM_T* variances, DM_T* errors) {
  for (size_t j = 0; j < p; ++j) {
    const DM_T c = DM_AT(covariance, j, j);
    variances[j] = c;
    errors[j] = DM_SQRT((DM_T)0 < c ? c : (DM_T)0); /* std::max(T{}, c) */
  }
}

#if !DM_SPARSE
datamunge_status DM_FN(linear_regression)(DM_CMAT X, DM_CVEC y, DM_T* coefficients, DM_T* fitted, DM_T* residuals,
                                          DM_MAT covariance, DM_T* parameter_variances, DM_T* standard_errors,
                                          DM_SUMMARY* summary) {
  const size_t n = X.rows, p = X.cols;
  DATAMUNGE_TRY(DM_LOCAL(validate)(n, p, y.size, "linear_regression"));
  DATAMUNGE_TRY(DM_LOCAL(check_outputs)(covariance, p, "linear_regression"));
  datamunge_status status = DATAMUNGE_OK;
  DM_T* Q = (DM_T*)datamunge_calloc(n * n + 1, sizeof(DM_T));
  DM_T* R = (DM_T*)datamunge_calloc(n * p + 1, sizeof(DM_T));
  DM_T* Ri = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T));
  DM_T* yy = (DM_T*)datamunge_calloc(n + 1, sizeof(DM_T));
  if (!Q || !R || !Ri || !yy) {
    status = DM_NO_MEMORY;
    goto done;
  }
  {
    DM_MAT Qm = {Q, n, n, (ptrdiff_t)n, 1}, Rm = {R, n, p, (ptrdiff_t)p, 1}, Rim = {Ri, p, p, (ptrdiff_t)p, 1};
    const DM_CMAT Qc = {Q, n, n, (ptrdiff_t)n, 1}, Rc = {R, n, p, (ptrdiff_t)p, 1};
    status = DM_FN(qr)(X, Qm, Rm);
    if (status != DATAMUNGE_OK) goto done;
    if (!DM_FN(QRDecomposition_is_full_rank)(Qc, Rc, (DM_T)-1)) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "linear_regression: design matrix is rank-deficient");
      goto done;
    }
    const DM_VEC coef = {coefficients, p, 1};
    status = DM_FN(QRDecomposition_solve)(Qc, Rc, y, coef);
    if (status != DATAMUNGE_OK) goto done;
    const DM_CVEC cc = {coefficients, p, 1};
    const DM_VEC fv = {fitted, n, 1};
    status = DM_FN(dense_matvec)(X, cc, fv);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < n; ++i) yy[i] = DM_V(y, i);
    for (size_t i = 0; i < n; ++i) residuals[i] = yy[i] - fitted[i];
    status = DM_FN(QRDecomposition_r_inverse)(Qc, Rc, Rim);
    if (status != DATAMUNGE_OK) goto done;
    DM_LOCAL(fill_summary)(yy, n, fitted, residuals, p, summary);
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < a; ++b) DM_AT(covariance, a, b) = (DM_T)0;
    for (size_t a = 0; a < p; ++a)
      for (size_t b = a; b < p; ++b) {
        DM_T s = (DM_T)0;
        for (size_t k = b; k < p; ++k) s += Ri[a * p + k] * Ri[b * p + k];
        DM_AT(covariance, a, b) = DM_AT(covariance, b, a) = s * summary->sigma2;
      }
    DM_LOCAL(standard_errors)(covariance, p, parameter_variances, standard_errors);
  }
done:
  datamunge_free(Q);
  datamunge_free(R);
  datamunge_free(Ri);
  datamunge_free(yy);
  return status;
}
#else
#define DM_COO DM_SFX(datamunge_linalg_SparseCOO)
#define DM_RESULT DM_SFX(datamunge_linalg_SolverResult)

/* y = X^T x (regression_detail::transpose_spmv) */
static void DM_LOCAL(transpose_spmv)(DM_COO X, const DM_T* x, DM_T* y) {
  for (size_t j = 0; j < X.cols; ++j) y[j] = (DM_T)0;
  for (size_t k = 0; k < X.nnz; ++k) y[X.col_idx[k]] += X.values[k] * x[X.row_idx[k]];
}

typedef struct {
  DM_COO X;
  DM_T* tmp; /* X.rows scratch */
} DM_LOCAL(normal_ctx);

/* y = X^T X x (regression_detail::NormalEquationOperator) */
static datamunge_status DM_LOCAL(normal_apply)(const DM_T* x, DM_T* y, size_t n, void* userdata) {
  (void)n;
  DM_LOCAL(normal_ctx)* c = (DM_LOCAL(normal_ctx)*)userdata;
  for (size_t i = 0; i < c->X.rows; ++i) c->tmp[i] = (DM_T)0;
  DM_FN(SparseCOO_spmv)(c->X, x, c->tmp);
  DM_LOCAL(transpose_spmv)(c->X, c->tmp, y);
  return DATAMUNGE_OK;
}

/* z = D^-1 r (regression_detail::DiagonalPreconditioner) */
static datamunge_status DM_LOCAL(diag_apply)(const DM_T* r, DM_T* z, size_t n, void* userdata) {
  const DM_T* inv = (const DM_T*)userdata;
  for (size_t i = 0; i < n; ++i) z[i] = inv[i] * r[i];
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(sparse_linear_regression)(DM_COO X, const DM_T* y, size_t n,
                                                 datamunge_linalg_SolverOptions solver, int use_jacobi,
                                                 DM_T* coefficients, DM_T* fitted, DM_T* residuals,
                                                 DM_MAT covariance, DM_T* parameter_variances, DM_T* standard_errors,
                                                 DM_SUMMARY* summary) {
  const size_t rows = X.rows, p = X.cols;
  DATAMUNGE_TRY(DM_LOCAL(validate)(rows, p, n, "sparse_linear_regression"));
  DATAMUNGE_TRY(DM_LOCAL(check_outputs)(covariance, p, "sparse_linear_regression"));
  datamunge_status status = DATAMUNGE_OK;
  DM_T* tmp = (DM_T*)datamunge_calloc(rows + 1, sizeof(DM_T));
  DM_T* rhs = (DM_T*)datamunge_calloc(p + 1, sizeof(DM_T));
  DM_T* inv = (DM_T*)datamunge_calloc(p + 1, sizeof(DM_T));
  DM_T* G = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T));
  DM_T* L = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T));
  DM_T* I = (DM_T*)datamunge_calloc(p * p + 1, sizeof(DM_T));
  if (!tmp || !rhs || !inv || !G || !L || !I) {
    status = DM_NO_MEMORY;
    goto done;
  }
  {
    DM_LOCAL(normal_ctx) ctx;
    ctx.X = X;
    ctx.tmp = tmp;
    DM_LOCAL(transpose_spmv)(X, y, rhs);
    DM_RESULT r;
    for (size_t j = 0; j < p; ++j) coefficients[j] = (DM_T)0;
    if (use_jacobi) {
      for (size_t k = 0; k < X.nnz; ++k) inv[X.col_idx[k]] += X.values[k] * X.values[k]; /* diag of X^T X */
      for (size_t j = 0; j < p; ++j) {
        if (inv[j] == (DM_T)0) {
          status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sparse_linear_regression: design matrix is rank-deficient");
          goto done;
        }
        inv[j] = (DM_T)1 / inv[j];
      }
      status = DM_FN(pcg)(DM_LOCAL(normal_apply), &ctx, DM_LOCAL(diag_apply), inv, rhs, p, coefficients, solver, &r);
      if (status != DATAMUNGE_OK) goto done;
      if (!r.converged) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sparse_linear_regression: PCG did not converge");
        goto done;
      }
    } else {
      status = DM_FN(cg)(DM_LOCAL(normal_apply), &ctx, rhs, p, coefficients, solver, &r);
      if (status != DATAMUNGE_OK) goto done;
      if (!r.converged) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sparse_linear_regression: CG did not converge");
        goto done;
      }
    }
    for (size_t i = 0; i < rows; ++i) fitted[i] = (DM_T)0;
    DM_FN(SparseCOO_spmv)(X, coefficients, fitted);
    for (size_t i = 0; i < n; ++i) residuals[i] = y[i] - fitted[i];
    /* dense X^T X from the row groups (regression_detail::dense_gram) */
    for (size_t first = 0; first < X.nnz;) {
      const size_t row = X.row_idx[first];
      size_t last = first;
      while (last < X.nnz && X.row_idx[last] == row) ++last;
      for (size_t a = first; a < last; ++a) {
        G[X.col_idx[a] * p + X.col_idx[a]] += X.values[a] * X.values[a];
        for (size_t b = a + 1; b < last; ++b) {
          const DM_T prod = X.values[a] * X.values[b];
          G[X.col_idx[a] * p + X.col_idx[b]] += prod;
          G[X.col_idx[b] * p + X.col_idx[a]] += prod;
        }
      }
      first = last;
    }
    int ok = 0;
    const DM_CMAT Gc = {G, p, p, (ptrdiff_t)p, 1}, Lc = {L, p, p, (ptrdiff_t)p, 1}, Ic = {I, p, p, (ptrdiff_t)p, 1};
    const DM_MAT Lm = {L, p, p, (ptrdiff_t)p, 1};
    status = DM_FN(cholesky)(Gc, Lm, &ok);
    if (status != DATAMUNGE_OK) goto done;
    if (!ok) {
      status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sparse_linear_regression: X^T X is not positive definite");
      goto done;
    }
    DM_LOCAL(fill_summary)(y, n, fitted, residuals, p, summary);
    for (size_t j = 0; j < p; ++j) I[j * p + j] = (DM_T)1;
    status = DM_FN(CholeskyDecomposition_solve_matrix)(Lc, ok, Ic, covariance);
    if (status != DATAMUNGE_OK) goto done;
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < p; ++b) DM_AT(covariance, a, b) = DM_AT(covariance, a, b) * summary->sigma2;
    DM_LOCAL(standard_errors)(covariance, p, parameter_variances, standard_errors);
  }
done:
  datamunge_free(tmp);
  datamunge_free(rhs);
  datamunge_free(inv);
  datamunge_free(G);
  datamunge_free(L);
  datamunge_free(I);
  return status;
}
#undef DM_COO
#undef DM_RESULT
#endif

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_FN
#undef DM_LOCAL
#undef DM_MAT
#undef DM_CMAT
#undef DM_CVEC
#undef DM_VEC
#undef DM_SUMMARY
#undef DM_AT
#undef DM_V
#undef DM_NO_MEMORY
#undef DM_T
#undef DM_S
#undef DM_SQRT
#undef DM_SPARSE
