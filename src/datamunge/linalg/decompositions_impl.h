/** @file decompositions_impl.h
 *  @brief The factorizations of decompositions.h, written once and instantiated per floating type
 *         by decompositions.c. Each loop is a literal port of the C++ template it replaces.
 *
 *  Define before including: DM_T, DM_S, DM_SQRT, DM_FABS, DM_HYPOT, DM_EPS, DM_INF.
 *  Constants are written as (DM_T) casts, never as double literals, so float arithmetic stays
 *  in float as in the C++ templates.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_FN(name) DM_SFX(DM_CAT(datamunge_linalg_, name))
#define DM_LOCAL(name) DM_SFX(DM_CAT(decomp_, name))
#define DM_MAT DM_CAT(datamunge_mat_, DM_S)
#define DM_CMAT DM_CAT(datamunge_cmat_, DM_S)
#define DM_VEC DM_CAT(datamunge_vec_, DM_S)
#define DM_CVEC DM_CAT(datamunge_cvec_, DM_S)
#define DM_AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define DM_V(v, i) ((v).data[(ptrdiff_t)(i) * (v).stride])
#define DM_NAME_(s) #s
#define DM_NAME(s) DM_NAME_(s)
#define DM_SHAPE_ERROR(fn, what) \
  datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_" fn "_" DM_NAME(DM_S) ": " what " shape mismatch")

static DM_CMAT DM_LOCAL(cmat)(const DM_T* data, size_t rows, size_t cols) {
  DM_CMAT m;
  m.data = data;
  m.rows = rows;
  m.cols = cols;
  m.row_stride = (ptrdiff_t)cols;
  m.col_stride = 1;
  return m;
}

static DM_CVEC DM_LOCAL(ccol)(DM_CMAT a, size_t j) {
  DM_CVEC v;
  v.data = a.data + (ptrdiff_t)j * a.col_stride;
  v.size = a.rows;
  v.stride = a.row_stride;
  return v;
}

static DM_VEC DM_LOCAL(col)(DM_MAT a, size_t j) {
  DM_VEC v;
  v.data = a.data + (ptrdiff_t)j * a.col_stride;
  v.size = a.rows;
  v.stride = a.row_stride;
  return v;
}

static void DM_LOCAL(zero)(DM_MAT a) {
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) DM_AT(a, i, j) = (DM_T)0;
}

/* Stable ordering of 0..n-1 by decreasing key (std::stable_sort with key[a] > key[b]). */
static datamunge_status DM_LOCAL(order_desc)(const DM_T* key, size_t n, size_t* order) {
  for (size_t i = 0; i < n; ++i) order[i] = i;
  if (n < 2) return DATAMUNGE_OK;
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof *tmp);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = key[order[j]] > key[order[i]] ? order[j++] : order[i++];
      while (i < mid) tmp[k++] = order[i++];
      while (j < hi) tmp[k++] = order[j++];
    }
    memcpy(order, tmp, n * sizeof *order);
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ Cholesky */

datamunge_status DM_FN(cholesky)(DM_CMAT a, DM_MAT L, int* ok) {
  const size_t n = a.rows;
  *ok = 0;
  if (a.cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cholesky: matrix must be square");
  if (L.rows != n || L.cols != n) return DM_SHAPE_ERROR("cholesky", "L");
  DM_LOCAL(zero)(L);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < i; ++j) {
      DM_T s = DM_AT(a, i, j);
      for (size_t k = 0; k < j; ++k) s -= DM_AT(L, i, k) * DM_AT(L, j, k);
      DM_AT(L, i, j) = s / DM_AT(L, j, j);
    }
    DM_T s = DM_AT(a, i, i);
    for (size_t k = 0; k < i; ++k) s -= DM_AT(L, i, k) * DM_AT(L, i, k);
    if (s <= (DM_T)0) return DATAMUNGE_OK;
    DM_AT(L, i, i) = DM_SQRT(s);
  }
  *ok = 1;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(CholeskyDecomposition_solve)(DM_CMAT L, int ok, DM_CVEC b, DM_VEC x) {
  if (!ok) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CholeskyDecomposition::solve: matrix was not SPD");
  const size_t n = L.rows;
  if (b.size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CholeskyDecomposition::solve: b size mismatch");
  if (x.size != n) return DM_SHAPE_ERROR("CholeskyDecomposition_solve", "x");
  /* Forward substitution L y = b, then L^T x = y, both in x (b may alias x). */
  for (size_t i = 0; i < n; ++i) {
    DM_T s = DM_V(b, i);
    for (size_t k = 0; k < i; ++k) s -= DM_AT(L, i, k) * DM_V(x, k);
    DM_V(x, i) = s / DM_AT(L, i, i);
  }
  for (size_t i = n; i-- > 0;) {
    DM_T s = DM_V(x, i);
    for (size_t k = i + 1; k < n; ++k) s -= DM_AT(L, k, i) * DM_V(x, k);
    DM_V(x, i) = s / DM_AT(L, i, i);
  }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(CholeskyDecomposition_solve_matrix)(DM_CMAT L, int ok, DM_CMAT B, DM_MAT X) {
  const size_t n = L.rows;
  if (B.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CholeskyDecomposition::solve(B): row mismatch");
  if (X.rows != n || X.cols != B.cols) return DM_SHAPE_ERROR("CholeskyDecomposition_solve_matrix", "X");
  for (size_t j = 0; j < B.cols; ++j)
    DATAMUNGE_TRY(DM_FN(CholeskyDecomposition_solve)(L, ok, DM_LOCAL(ccol)(B, j), DM_LOCAL(col)(X, j)));
  return DATAMUNGE_OK;
}

DM_T DM_FN(CholeskyDecomposition_det)(DM_CMAT L, int ok) {
  if (!ok) return (DM_T)0;
  DM_T d = (DM_T)1;
  for (size_t i = 0; i < L.rows; ++i) d *= DM_AT(L, i, i);
  return d * d;
}

/* ------------------------------------------------------------------ LU */

datamunge_status DM_FN(lu)(DM_MAT M, size_t* piv, int* singular) {
  const size_t n = M.rows;
  *singular = 0;
  if (M.cols != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lu: matrix must be square");
  for (size_t i = 0; i < n; ++i) piv[i] = i;
  if (n == 0) return DATAMUNGE_OK;
  for (size_t k = 0; k < n - 1; ++k) {
    size_t pivot_row = k;
    DM_T max_val = DM_FABS(DM_AT(M, k, k));
    for (size_t i = k + 1; i < n; ++i) {
      const DM_T av = DM_FABS(DM_AT(M, i, k));
      if (av > max_val) {
        max_val = av;
        pivot_row = i;
      }
    }
    if (max_val == (DM_T)0) {
      *singular = 1;
      continue;
    }
    if (pivot_row != k) {
      for (size_t j = 0; j < n; ++j) {
        const DM_T t = DM_AT(M, k, j);
        DM_AT(M, k, j) = DM_AT(M, pivot_row, j);
        DM_AT(M, pivot_row, j) = t;
      }
      const size_t p = piv[k];
      piv[k] = piv[pivot_row];
      piv[pivot_row] = p;
    }
    for (size_t i = k + 1; i < n; ++i) {
      DM_AT(M, i, k) /= DM_AT(M, k, k);
      for (size_t j = k + 1; j < n; ++j) DM_AT(M, i, j) -= DM_AT(M, i, k) * DM_AT(M, k, j);
    }
  }
  if (DM_AT(M, n - 1, n - 1) == (DM_T)0) *singular = 1;
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(LUDecomposition_solve)(DM_CMAT LU, const size_t* piv, int singular, DM_CVEC b, DM_VEC x) {
  if (singular) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "LUDecomposition::solve: matrix is singular");
  const size_t n = LU.rows;
  if (b.size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LUDecomposition::solve: b size mismatch");
  if (x.size != n) return DM_SHAPE_ERROR("LUDecomposition_solve", "x");
  for (size_t i = 0; i < n; ++i) DM_V(x, i) = DM_V(b, piv[i]);
  for (size_t i = 1; i < n; ++i)
    for (size_t j = 0; j < i; ++j) DM_V(x, i) -= DM_AT(LU, i, j) * DM_V(x, j);
  for (size_t i = n; i-- > 0;) {
    for (size_t j = i + 1; j < n; ++j) DM_V(x, i) -= DM_AT(LU, i, j) * DM_V(x, j);
    DM_V(x, i) /= DM_AT(LU, i, i);
  }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(LUDecomposition_solve_matrix)(DM_CMAT LU, const size_t* piv, int singular, DM_CMAT B,
                                                     DM_MAT X) {
  const size_t n = LU.rows;
  if (B.rows != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LUDecomposition::solve(B): row mismatch");
  if (X.rows != n || X.cols != B.cols) return DM_SHAPE_ERROR("LUDecomposition_solve_matrix", "X");
  for (size_t j = 0; j < B.cols; ++j)
    DATAMUNGE_TRY(DM_FN(LUDecomposition_solve)(LU, piv, singular, DM_LOCAL(ccol)(B, j), DM_LOCAL(col)(X, j)));
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(LUDecomposition_inverse)(DM_CMAT LU, const size_t* piv, int singular, DM_MAT out) {
  const size_t n = LU.rows;
  if (out.rows != n || out.cols != n) return DM_SHAPE_ERROR("LUDecomposition_inverse", "out");
  if (n == 0) return DATAMUNGE_OK;
  DM_T* e = (DM_T*)datamunge_calloc(n, sizeof *e);
  if (!e) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  datamunge_status s = DATAMUNGE_OK;
  for (size_t j = 0; j < n && s == DATAMUNGE_OK; ++j) {
    DM_CVEC ej;
    ej.data = e;
    ej.size = n;
    ej.stride = 1;
    e[j] = (DM_T)1;
    s = DM_FN(LUDecomposition_solve)(LU, piv, singular, ej, DM_LOCAL(col)(out, j));
    e[j] = (DM_T)0;
  }
  datamunge_free(e);
  return s;
}

datamunge_status DM_FN(LUDecomposition_det)(DM_CMAT LU, const size_t* piv, DM_T* det) {
  const size_t n = LU.rows;
  DM_T d = (DM_T)1;
  for (size_t i = 0; i < n; ++i) d *= DM_AT(LU, i, i);
  /* Sign of the permutation: a cycle of length l is l - 1 transpositions. */
  unsigned char* visited = (unsigned char*)datamunge_calloc(n ? n : 1, 1);
  if (!visited) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  int sign = 1;
  for (size_t i = 0; i < n; ++i) {
    if (visited[i]) continue;
    size_t len = 0, cur = i;
    while (!visited[cur]) {
      visited[cur] = 1;
      cur = piv[cur];
      ++len;
    }
    if ((len - 1) % 2 == 1) sign = -sign;
  }
  datamunge_free(visited);
  *det = d * (DM_T)sign;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ QR */

datamunge_status DM_FN(qr)(DM_CMAT a, DM_MAT Q, DM_MAT R) {
  const size_t n = a.rows, m = a.cols;
  if (n < m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr: A.rows() < A.cols()");
  if (Q.rows != n || Q.cols != n) return DM_SHAPE_ERROR("qr", "Q");
  if (R.rows != n || R.cols != m) return DM_SHAPE_ERROR("qr", "R");
  DM_T* v = (DM_T*)datamunge_calloc(n ? n : 1, sizeof *v);
  if (!v) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j) DM_AT(R, i, j) = DM_AT(a, i, j);
  /* Q^T accumulates H_k...H_0: element (i, p) of Q^T is Q(p, i). */
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) DM_AT(Q, i, j) = i == j ? (DM_T)1 : (DM_T)0;
  const size_t iters = n < m ? n : m;
  for (size_t j = 0; j < iters; ++j) {
    DM_T xnorm = (DM_T)0;
    for (size_t i = j; i < n; ++i) xnorm += DM_AT(R, i, j) * DM_AT(R, i, j);
    xnorm = DM_SQRT(xnorm);
    if (xnorm == (DM_T)0) continue;
    const DM_T sigma = DM_AT(R, j, j) >= (DM_T)0 ? xnorm : -xnorm;
    for (size_t i = 0; i < n; ++i) v[i] = (DM_T)0;
    for (size_t i = j; i < n; ++i) v[i] = DM_AT(R, i, j);
    v[j] += sigma;
    DM_T vnorm = (DM_T)0;
    for (size_t i = j; i < n; ++i) vnorm += v[i] * v[i];
    vnorm = DM_SQRT(vnorm);
    if (vnorm == (DM_T)0) continue;
    for (size_t i = j; i < n; ++i) v[i] /= vnorm;
    for (size_t p = j; p < m; ++p) {
      DM_T dot = (DM_T)0;
      for (size_t i = j; i < n; ++i) dot += v[i] * DM_AT(R, i, p);
      for (size_t i = j; i < n; ++i) DM_AT(R, i, p) -= (DM_T)2 * v[i] * dot;
    }
    for (size_t p = 0; p < n; ++p) {
      DM_T dot = (DM_T)0;
      for (size_t i = j; i < n; ++i) dot += v[i] * DM_AT(Q, p, i);
      for (size_t i = j; i < n; ++i) DM_AT(Q, p, i) -= (DM_T)2 * v[i] * dot;
    }
  }
  datamunge_free(v);
  return DATAMUNGE_OK;
}

DM_T DM_FN(QRDecomposition_rank_threshold)(DM_CMAT Q, DM_CMAT R) {
  const size_t k = Q.rows < R.cols ? Q.rows : R.cols;
  DM_T big = (DM_T)0;
  for (size_t i = 0; i < k; ++i) {
    const DM_T x = DM_FABS(DM_AT(R, i, i));
    big = big < x ? x : big;
  }
  return (DM_T)(Q.rows > R.cols ? Q.rows : R.cols) * DM_EPS * big;
}

datamunge_status DM_FN(QRDecomposition_solve)(DM_CMAT Q, DM_CMAT R, DM_CVEC b, DM_VEC x) {
  const size_t n = Q.rows, m = R.cols;
  if (b.size != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QRDecomposition::solve: b.size() != n");
  if (x.size != m) return DM_SHAPE_ERROR("QRDecomposition_solve", "x");
  const size_t k = n < m ? n : m;
  DM_T* c = (DM_T*)datamunge_calloc(k ? k : 1, sizeof *c);
  if (!c) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  for (size_t i = 0; i < k; ++i) {
    DM_T s = (DM_T)0;
    for (size_t j = 0; j < n; ++j) s += DM_AT(Q, j, i) * DM_V(b, j);
    c[i] = s;
  }
  for (size_t i = 0; i < m; ++i) DM_V(x, i) = (DM_T)0;
  const DM_T cut = DM_FN(QRDecomposition_rank_threshold)(Q, R);
  for (size_t i = k; i-- > 0;) {
    if (!(DM_FABS(DM_AT(R, i, i)) > cut)) {
      datamunge_free(c);
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "QRDecomposition::solve: R is rank-deficient");
    }
    DM_T s = c[i];
    for (size_t j = i + 1; j < k; ++j) s -= DM_AT(R, i, j) * DM_V(x, j);
    DM_V(x, i) = s / DM_AT(R, i, i);
  }
  datamunge_free(c);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(QRDecomposition_solve_matrix)(DM_CMAT Q, DM_CMAT R, DM_CMAT B, DM_MAT X) {
  if (B.rows != Q.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QRDecomposition::solve(B): row mismatch");
  if (X.rows != R.cols || X.cols != B.cols) return DM_SHAPE_ERROR("QRDecomposition_solve_matrix", "X");
  for (size_t j = 0; j < B.cols; ++j)
    DATAMUNGE_TRY(DM_FN(QRDecomposition_solve)(Q, R, DM_LOCAL(ccol)(B, j), DM_LOCAL(col)(X, j)));
  return DATAMUNGE_OK;
}

int DM_FN(QRDecomposition_is_full_rank)(DM_CMAT Q, DM_CMAT R, DM_T tol) {
  const size_t k = Q.rows < R.cols ? Q.rows : R.cols;
  if (tol < (DM_T)0) tol = DM_FN(QRDecomposition_rank_threshold)(Q, R);
  for (size_t i = 0; i < k; ++i)
    if (!(DM_FABS(DM_AT(R, i, i)) > tol)) return 0;
  return 1;
}

datamunge_status DM_FN(QRDecomposition_r_inverse)(DM_CMAT Q, DM_CMAT R, DM_MAT Ri) {
  const size_t m = R.cols;
  if (Q.rows < m || !DM_FN(QRDecomposition_is_full_rank)(Q, R, (DM_T)-1))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "QRDecomposition::r_inverse: R is rank-deficient");
  if (Ri.rows != m || Ri.cols != m) return DM_SHAPE_ERROR("QRDecomposition_r_inverse", "Ri");
  DM_LOCAL(zero)(Ri);
  for (size_t j = 0; j < m; ++j) {
    DM_AT(Ri, j, j) = (DM_T)1 / DM_AT(R, j, j);
    for (size_t i = j; i-- > 0;) {
      DM_T s = (DM_T)0;
      for (size_t k = i + 1; k <= j; ++k) s += DM_AT(R, i, k) * DM_AT(Ri, k, j);
      DM_AT(Ri, i, j) = -s / DM_AT(R, i, i);
    }
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ SVD */

datamunge_status DM_FN(svd)(DM_CMAT a, DM_T tol, size_t max_sweeps, DM_MAT U, DM_T* s, DM_MAT V,
                            datamunge_linalg_SVDInfo* info) {
  if (a.rows < a.cols) {
    /* svd(A^T) = V S U^T: the transpose's left vectors are A's right vectors. */
    DM_CMAT at;
    at.data = a.data;
    at.rows = a.cols;
    at.cols = a.rows;
    at.row_stride = a.col_stride;
    at.col_stride = a.row_stride;
    return DM_FN(svd)(at, tol, max_sweeps, V, s, U, info);
  }
  const size_t m = a.rows, n = a.cols;
  if (U.rows != m || U.cols != n) return DM_SHAPE_ERROR("svd", "U");
  if (V.rows != n || V.cols != n) return DM_SHAPE_ERROR("svd", "V");
  if (tol <= (DM_T)0) tol = (DM_T)(m > 1 ? m : 1) * DM_EPS;
  /* Rows of W are the columns of A and rows of Vt the columns of V, so every rotation
   * touches two contiguous rows. */
  DM_T* W = (DM_T*)datamunge_calloc((n * m) != 0 ? n * m : 1, sizeof *W);
  DM_T* Vt = (DM_T*)datamunge_calloc((n * n) != 0 ? n * n : 1, sizeof *Vt);
  DM_T* norms = (DM_T*)datamunge_calloc(n ? n : 1, sizeof *norms);
  size_t* order = (size_t*)datamunge_calloc(n ? n : 1, sizeof *order);
  datamunge_status status = DATAMUNGE_OK;
  if (!W || !Vt || !norms || !order) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
    goto done;
  }
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < m; ++i) W[j * m + i] = DM_AT(a, i, j);
  for (size_t i = 0; i < n; ++i) Vt[i * n + i] = (DM_T)1;
  {
    size_t sweeps = 0, rotations = 0;
    int converged = 0;
    for (; sweeps < max_sweeps && !converged; ++sweeps) {
      int rotated = 0;
      for (size_t p = 0; p + 1 < n; ++p) {
        for (size_t q = p + 1; q < n; ++q) {
          DM_T* wp = W + p * m;
          DM_T* wq = W + q * m;
          DM_T alpha = (DM_T)0, beta = (DM_T)0, gamma = (DM_T)0;
          for (size_t i = 0; i < m; ++i) {
            alpha += wp[i] * wp[i];
            beta += wq[i] * wq[i];
            gamma += wp[i] * wq[i];
          }
          if (gamma == (DM_T)0 || DM_FABS(gamma) <= tol * DM_SQRT(alpha * beta)) continue;
          rotated = 1;
          const DM_T zeta = (beta - alpha) / ((DM_T)2 * gamma);
          const DM_T t =
              (zeta >= (DM_T)0 ? (DM_T)1 : (DM_T)-1) / (DM_FABS(zeta) + DM_SQRT((DM_T)1 + zeta * zeta));
          const DM_T c = (DM_T)1 / DM_SQRT((DM_T)1 + t * t);
          const DM_T sn = c * t;
          for (size_t i = 0; i < m; ++i) {
            const DM_T xp = wp[i], xq = wq[i];
            wp[i] = c * xp - sn * xq;
            wq[i] = sn * xp + c * xq;
          }
          DM_T* vp = Vt + p * n;
          DM_T* vq = Vt + q * n;
          for (size_t i = 0; i < n; ++i) {
            const DM_T xp = vp[i], xq = vq[i];
            vp[i] = c * xp - sn * xq;
            vq[i] = sn * xp + c * xq;
          }
          ++rotations;
        }
      }
      if (!rotated) converged = 1;
    }
    if (n <= 1) converged = 1;
    info->sweeps = sweeps;
    info->rotations = rotations;
    info->converged = converged;
  }
  for (size_t j = 0; j < n; ++j) {
    DM_T ss = (DM_T)0;
    for (size_t i = 0; i < m; ++i) ss += W[j * m + i] * W[j * m + i];
    norms[j] = DM_SQRT(ss);
  }
  status = DM_LOCAL(order_desc)(norms, n, order);
  if (status != DATAMUNGE_OK) goto done;
  for (size_t k = 0; k < n; ++k) {
    const size_t j = order[k];
    s[k] = norms[j];
    for (size_t i = 0; i < m; ++i) DM_AT(U, i, k) = norms[j] > (DM_T)0 ? W[j * m + i] / norms[j] : (DM_T)0;
    for (size_t i = 0; i < n; ++i) DM_AT(V, i, k) = Vt[j * n + i];
  }
done:
  datamunge_free(W);
  datamunge_free(Vt);
  datamunge_free(norms);
  datamunge_free(order);
  return status;
}

size_t DM_FN(SVDDecomposition_rank)(const DM_T* s, size_t k, size_t rows, size_t cols, DM_T rcond) {
  if (k == 0 || s[0] == (DM_T)0) return 0;
  const DM_T cut = (rcond < (DM_T)0 ? (DM_T)(rows > cols ? rows : cols) * DM_EPS : rcond) * s[0];
  size_t r = 0;
  for (size_t i = 0; i < k; ++i)
    if (s[i] > cut) ++r;
  return r;
}

DM_T DM_FN(SVDDecomposition_condition_number)(const DM_T* s, size_t k) {
  if (k == 0) return (DM_T)0;
  if (s[k - 1] == (DM_T)0) return DM_INF;
  return s[0] / s[k - 1];
}

datamunge_status DM_FN(SVDDecomposition_solve)(DM_CMAT U, const DM_T* s, DM_CMAT V, DM_T rcond, DM_CVEC b,
                                               DM_VEC x) {
  if (b.size != U.rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SVDDecomposition::solve: b.size() != rows");
  if (x.size != V.rows) return DM_SHAPE_ERROR("SVDDecomposition_solve", "x");
  const size_t r = DM_FN(SVDDecomposition_rank)(s, U.cols, U.rows, V.rows, rcond);
  for (size_t i = 0; i < V.rows; ++i) DM_V(x, i) = (DM_T)0;
  for (size_t j = 0; j < r; ++j) {
    DM_T c = (DM_T)0;
    for (size_t i = 0; i < U.rows; ++i) c += DM_AT(U, i, j) * DM_V(b, i);
    c /= s[j];
    for (size_t i = 0; i < V.rows; ++i) DM_V(x, i) += DM_AT(V, i, j) * c;
  }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(SVDDecomposition_pseudo_inverse)(DM_CMAT U, const DM_T* s, DM_CMAT V, DM_T rcond,
                                                        DM_MAT P) {
  if (P.rows != V.rows || P.cols != U.rows) return DM_SHAPE_ERROR("SVDDecomposition_pseudo_inverse", "P");
  const size_t r = DM_FN(SVDDecomposition_rank)(s, U.cols, U.rows, V.rows, rcond);
  DM_LOCAL(zero)(P);
  for (size_t j = 0; j < r; ++j)
    for (size_t i = 0; i < V.rows; ++i) {
      const DM_T va = DM_AT(V, i, j) / s[j];
      for (size_t b = 0; b < U.rows; ++b) DM_AT(P, i, b) += va * DM_AT(U, b, j);
    }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(SVDDecomposition_reconstruct)(DM_CMAT U, const DM_T* s, DM_CMAT V, size_t k, DM_MAT A) {
  if (A.rows != U.rows || A.cols != V.rows) return DM_SHAPE_ERROR("SVDDecomposition_reconstruct", "A");
  if (k > U.cols) k = U.cols;
  DM_LOCAL(zero)(A);
  for (size_t j = 0; j < k; ++j)
    for (size_t i = 0; i < U.rows; ++i) {
      const DM_T ua = DM_AT(U, i, j) * s[j];
      for (size_t b = 0; b < V.rows; ++b) DM_AT(A, i, b) += ua * DM_AT(V, b, j);
    }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ symmetric eigen */

/* Writes values (decreasing, ties by index) and the matching columns of vectors from the
 * diagonal key and the column-major (col_major) or row-major eigenvector buffer. */
static datamunge_status DM_LOCAL(sorted_eigen)(const DM_T* key, const DM_T* buf, size_t n, int col_major,
                                               DM_T* values, DM_MAT vectors) {
  size_t* order = (size_t*)datamunge_calloc(n ? n : 1, sizeof *order);
  if (!order) return datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
  const datamunge_status s = DM_LOCAL(order_desc)(key, n, order);
  if (s == DATAMUNGE_OK)
    for (size_t c = 0; c < n; ++c) {
      values[c] = key[order[c]];
      for (size_t r = 0; r < n; ++r)
        DM_AT(vectors, r, c) = col_major ? buf[order[c] * n + r] : buf[r * n + order[c]];
    }
  datamunge_free(order);
  return s;
}

datamunge_status DM_FN(jacobi_eigen)(DM_CMAT a, DM_T tol, size_t max_sweeps, DM_T* values, DM_MAT vectors) {
  if (a.rows != a.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jacobi_eigen: matrix must be square");
  const size_t n = a.rows;
  if (vectors.rows != n || vectors.cols != n) return DM_SHAPE_ERROR("jacobi_eigen", "vectors");
  DM_T* A = (DM_T*)datamunge_calloc((n * n) != 0 ? n * n : 1, sizeof *A);
  DM_T* V = (DM_T*)datamunge_calloc((n * n) != 0 ? n * n : 1, sizeof *V);
  DM_T* diag = (DM_T*)datamunge_calloc(n ? n : 1, sizeof *diag);
  datamunge_status status = DATAMUNGE_OK;
  if (!A || !V || !diag) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
    goto done;
  }
#define DM_A(i, j) A[(i) * n + (j)]
#define DM_VV(i, j) V[(i) * n + (j)]
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) DM_A(i, j) = DM_AT(a, i, j);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) DM_A(j, i) = DM_A(i, j);
  for (size_t i = 0; i < n; ++i) DM_VV(i, i) = (DM_T)1;
  {
    const DM_T scale = DM_FN(dense_norm_frobenius)(DM_LOCAL(cmat)(A, n, n)); /* invariant under rotations */
    for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
      DM_T off = (DM_T)0;
      for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) off += DM_A(i, j) * DM_A(i, j);
      if (DM_SQRT((DM_T)2 * off) <= tol * scale) break;
      for (size_t p = 0; p < n; ++p) {
        for (size_t q = p + 1; q < n; ++q) {
          if (DM_A(p, q) == (DM_T)0 || DM_FABS(DM_A(p, q)) < DM_EPS * tol * scale) continue;
          const DM_T theta = (DM_A(q, q) - DM_A(p, p)) / ((DM_T)2 * DM_A(p, q));
          const DM_T sign = theta >= (DM_T)0 ? (DM_T)1 : (DM_T)-1;
          const DM_T t = sign / (DM_FABS(theta) + DM_SQRT(theta * theta + (DM_T)1));
          const DM_T c = (DM_T)1 / DM_SQRT(t * t + (DM_T)1);
          const DM_T s = t * c;
          const DM_T app = DM_A(p, p), aqq = DM_A(q, q);
          DM_A(p, p) = app - t * DM_A(p, q);
          DM_A(q, q) = aqq + t * DM_A(p, q);
          DM_A(p, q) = (DM_T)0;
          DM_A(q, p) = (DM_T)0;
          for (size_t i = 0; i < n; ++i) {
            if (i == p || i == q) continue;
            const DM_T aip = DM_A(i, p), aiq = DM_A(i, q);
            DM_A(i, p) = c * aip - s * aiq;
            DM_A(p, i) = DM_A(i, p);
            DM_A(i, q) = s * aip + c * aiq;
            DM_A(q, i) = DM_A(i, q);
          }
          for (size_t i = 0; i < n; ++i) {
            const DM_T vip = DM_VV(i, p), viq = DM_VV(i, q);
            DM_VV(i, p) = c * vip - s * viq;
            DM_VV(i, q) = s * vip + c * viq;
          }
        }
      }
    }
  }
  for (size_t i = 0; i < n; ++i) diag[i] = DM_A(i, i);
#undef DM_A
#undef DM_VV
  status = DM_LOCAL(sorted_eigen)(diag, V, n, 0, values, vectors);
done:
  datamunge_free(A);
  datamunge_free(V);
  datamunge_free(diag);
  return status;
}

datamunge_status DM_FN(symmetric_eigen)(DM_CMAT a, DM_T* values, DM_MAT vectors) {
  if (a.rows != a.cols) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "symmetric_eigen: matrix must be square");
  if (vectors.rows != a.rows || vectors.cols != a.rows) return DM_SHAPE_ERROR("symmetric_eigen", "vectors");
  const ptrdiff_t n = (ptrdiff_t)a.rows;
  if (n == 0) return DATAMUNGE_OK;
  const size_t un = (size_t)n;
  /* Column-major working copy: v(r, c) = buf[c * n + r], so every inner loop runs down a column. */
  DM_T* buf = (DM_T*)datamunge_calloc(un * un, sizeof *buf);
  DM_T* d = (DM_T*)datamunge_calloc(un, sizeof *d);
  DM_T* e = (DM_T*)datamunge_calloc(un, sizeof *e);
  datamunge_status status = DATAMUNGE_OK;
  if (!buf || !d || !e) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "decompositions: out of memory");
    goto done;
  }
#define DM_EV(r, c) buf[(c) * n + (r)]
  for (ptrdiff_t i = 0; i < n; ++i)
    for (ptrdiff_t j = 0; j < n; ++j) DM_EV(i, j) = i <= j ? DM_AT(a, i, j) : DM_AT(a, j, i);
  /* tred2: Householder reduction to tridiagonal form (diagonal d, subdiagonal e). */
  for (ptrdiff_t j = 0; j < n; ++j) d[j] = DM_EV(n - 1, j);
  for (ptrdiff_t i = n - 1; i > 0; --i) {
    DM_T scale = (DM_T)0, h = (DM_T)0;
    for (ptrdiff_t k = 0; k < i; ++k) scale += DM_FABS(d[k]);
    if (scale == (DM_T)0) {
      e[i] = d[i - 1];
      for (ptrdiff_t j = 0; j < i; ++j) {
        d[j] = DM_EV(i - 1, j);
        DM_EV(i, j) = (DM_T)0;
        DM_EV(j, i) = (DM_T)0;
      }
    } else {
      for (ptrdiff_t k = 0; k < i; ++k) {
        d[k] /= scale;
        h += d[k] * d[k];
      }
      DM_T f = d[i - 1];
      DM_T g = DM_SQRT(h);
      if (f > (DM_T)0) g = -g;
      e[i] = scale * g;
      h = h - f * g;
      d[i - 1] = f - g;
      for (ptrdiff_t j = 0; j < i; ++j) e[j] = (DM_T)0;
      for (ptrdiff_t j = 0; j < i; ++j) {
        f = d[j];
        DM_EV(j, i) = f;
        g = e[j] + DM_EV(j, j) * f;
        for (ptrdiff_t k = j + 1; k <= i - 1; ++k) {
          g += DM_EV(k, j) * d[k];
          e[k] += DM_EV(k, j) * f;
        }
        e[j] = g;
      }
      f = (DM_T)0;
      for (ptrdiff_t j = 0; j < i; ++j) {
        e[j] /= h;
        f += e[j] * d[j];
      }
      const DM_T hh = f / (h + h);
      for (ptrdiff_t j = 0; j < i; ++j) e[j] -= hh * d[j];
      for (ptrdiff_t j = 0; j < i; ++j) {
        f = d[j];
        g = e[j];
        for (ptrdiff_t k = j; k <= i - 1; ++k) DM_EV(k, j) -= (f * e[k] + g * d[k]);
        d[j] = DM_EV(i - 1, j);
        DM_EV(i, j) = (DM_T)0;
      }
    }
    d[i] = h;
  }
  /* Accumulate the Householder reflections. */
  for (ptrdiff_t i = 0; i < n - 1; ++i) {
    DM_EV(n - 1, i) = DM_EV(i, i);
    DM_EV(i, i) = (DM_T)1;
    const DM_T h = d[i + 1];
    if (h != (DM_T)0) {
      for (ptrdiff_t k = 0; k <= i; ++k) d[k] = DM_EV(k, i + 1) / h;
      for (ptrdiff_t j = 0; j <= i; ++j) {
        DM_T g = (DM_T)0;
        for (ptrdiff_t k = 0; k <= i; ++k) g += DM_EV(k, i + 1) * DM_EV(k, j);
        for (ptrdiff_t k = 0; k <= i; ++k) DM_EV(k, j) -= g * d[k];
      }
    }
    for (ptrdiff_t k = 0; k <= i; ++k) DM_EV(k, i + 1) = (DM_T)0;
  }
  for (ptrdiff_t j = 0; j < n; ++j) {
    d[j] = DM_EV(n - 1, j);
    DM_EV(n - 1, j) = (DM_T)0;
  }
  DM_EV(n - 1, n - 1) = (DM_T)1;
  e[0] = (DM_T)0;
  /* tql2: implicit QL iteration on the tridiagonal matrix, accumulating rotations. */
  for (ptrdiff_t i = 1; i < n; ++i) e[i - 1] = e[i];
  e[n - 1] = (DM_T)0;
  {
    DM_T f = (DM_T)0, tst1 = (DM_T)0;
    for (ptrdiff_t l = 0; l < n; ++l) {
      const DM_T bound = DM_FABS(d[l]) + DM_FABS(e[l]);
      tst1 = tst1 < bound ? bound : tst1;
      ptrdiff_t m = l;
      while (m < n - 1 && DM_FABS(e[m]) > DM_EPS * tst1) ++m;
      if (m > l) {
        int iterations = 0;
        do {
          if (++iterations > 60) {
            status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "symmetric_eigen: QL iteration did not converge");
            goto done;
          }
          DM_T g = d[l];
          DM_T p = (d[l + 1] - g) / ((DM_T)2 * e[l]);
          DM_T r = DM_HYPOT(p, (DM_T)1);
          if (p < (DM_T)0) r = -r;
          d[l] = e[l] / (p + r);
          d[l + 1] = e[l] * (p + r);
          const DM_T dl1 = d[l + 1];
          DM_T h = g - d[l];
          for (ptrdiff_t i = l + 2; i < n; ++i) d[i] -= h;
          f += h;
          p = d[m];
          DM_T c = (DM_T)1, c2 = c, c3 = c;
          const DM_T el1 = e[l + 1];
          DM_T s = (DM_T)0, s2 = (DM_T)0;
          for (ptrdiff_t i = m - 1; i >= l; --i) {
            c3 = c2;
            c2 = c;
            s2 = s;
            g = c * e[i];
            h = c * p;
            r = DM_HYPOT(p, e[i]);
            e[i + 1] = s * r;
            s = e[i] / r;
            c = p / r;
            p = c * d[i] - s * g;
            d[i + 1] = h + s * (c * g + s * d[i]);
            DM_T* col_i = &DM_EV(0, i);
            DM_T* col_i1 = &DM_EV(0, i + 1);
            for (ptrdiff_t k = 0; k < n; ++k) {
              const DM_T hk = col_i1[k];
              col_i1[k] = s * col_i[k] + c * hk;
              col_i[k] = c * col_i[k] - s * hk;
            }
          }
          p = -s * s2 * c3 * el1 * e[l] / dl1;
          e[l] = s * p;
          d[l] = c * p;
        } while (DM_FABS(e[l]) > DM_EPS * tst1);
      }
      d[l] += f;
      e[l] = (DM_T)0;
    }
  }
#undef DM_EV
  status = DM_LOCAL(sorted_eigen)(d, buf, un, 1, values, vectors);
done:
  datamunge_free(buf);
  datamunge_free(d);
  datamunge_free(e);
  return status;
}

#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_FN
#undef DM_LOCAL
#undef DM_MAT
#undef DM_CMAT
#undef DM_VEC
#undef DM_CVEC
#undef DM_AT
#undef DM_V
#undef DM_NAME_
#undef DM_NAME
#undef DM_SHAPE_ERROR
#undef DM_T
#undef DM_S
#undef DM_SQRT
#undef DM_FABS
#undef DM_HYPOT
#undef DM_EPS
#undef DM_INF
