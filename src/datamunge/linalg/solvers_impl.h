/** @file solvers_impl.h
 *  @brief The Krylov solvers of solvers.h, instantiated per floating type by solvers.c. Each is a
 *         literal port of the C++ template in solvers.hpp (same operation order).
 *
 *  Define before including: DM_T, DM_S, DM_SQRT, DM_FABS.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_SFX(name) DM_CAT(name, DM_CAT(_, DM_S))
#define DM_FN(name) DM_SFX(DM_CAT(datamunge_linalg_, name))
#define DM_LOCAL(name) DM_SFX(DM_CAT(solvers_, name))
#define DM_OP DM_SFX(datamunge_linalg_LinearOperator)
#define DM_RESULT DM_SFX(datamunge_linalg_SolverResult)

static DM_T DM_LOCAL(dot)(const DM_T* a, const DM_T* b, size_t n) {
  DM_T s = (DM_T)0;
  for (size_t i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}

static DM_T DM_LOCAL(norm2)(const DM_T* v, size_t n) { return DM_SQRT(DM_LOCAL(dot)(v, v, n)); }

/* y += alpha * x */
static void DM_LOCAL(axpy)(DM_T alpha, const DM_T* x, DM_T* y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] += alpha * x[i];
}

/* y = x + beta * y */
static void DM_LOCAL(xpby)(const DM_T* x, DM_T beta, DM_T* y, size_t n) {
  for (size_t i = 0; i < n; ++i) y[i] = x[i] + beta * y[i];
}

/* Common prologue: result reset, ||b|| and the zero right-hand side. Returns 1 when done. */
static int DM_LOCAL(start)(const DM_T* b, size_t n, DM_T* x, DM_RESULT* result, DM_T* b_norm) {
  result->iterations = 0;
  result->residual_norm = (DM_T)0;
  result->converged = 0;
  *b_norm = DM_LOCAL(norm2)(b, n);
  if (*b_norm == (DM_T)0) {
    for (size_t i = 0; i < n; ++i) x[i] = (DM_T)0;
    result->converged = 1;
    return 1;
  }
  return 0;
}

/* n vectors of length len in one zeroed block (len 0 still allocates). */
static DM_T* DM_LOCAL(block)(size_t count, size_t len) {
  return (DM_T*)datamunge_calloc((count * len) != 0 ? count * len : 1, sizeof(DM_T));
}

#define DM_NO_MEMORY datamunge_error(DATAMUNGE_NO_MEMORY, "solvers: out of memory")
#define DM_CALL(expr)          \
  do {                         \
    status = (expr);           \
    if (status != DATAMUNGE_OK) goto done; \
  } while (0)

datamunge_status DM_FN(cg)(DM_OP A, void* a_data, const DM_T* b, size_t n, DM_T* x,
                           datamunge_linalg_SolverOptions opts, DM_RESULT* result) {
  const size_t max_iter = opts.max_iter ? opts.max_iter : n;
  const DM_T tol = (DM_T)opts.tol;
  DM_T b_norm;
  if (DM_LOCAL(start)(b, n, x, result, &b_norm)) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  DM_T* buf = DM_LOCAL(block)(3, n);
  if (!buf) return DM_NO_MEMORY;
  DM_T *Ap = buf, *r = buf + n, *p = buf + 2 * n;
  DM_CALL(A(x, Ap, n, a_data));
  for (size_t i = 0; i < n; ++i) r[i] = b[i] - Ap[i];
  for (size_t i = 0; i < n; ++i) p[i] = r[i];
  DM_T rsold = DM_LOCAL(dot)(r, r, n);
  result->residual_norm = DM_SQRT(rsold) / b_norm;
  if (result->residual_norm <= tol) {
    result->converged = 1;
    goto done;
  }
  for (size_t k = 0; k < max_iter; ++k) {
    DM_CALL(A(p, Ap, n, a_data));
    const DM_T pAp = DM_LOCAL(dot)(p, Ap, n);
    if (pAp == (DM_T)0) break;
    const DM_T alpha = rsold / pAp;
    DM_LOCAL(axpy)(alpha, p, x, n);
    DM_LOCAL(axpy)(-alpha, Ap, r, n);
    const DM_T rsnew = DM_LOCAL(dot)(r, r, n);
    result->residual_norm = DM_SQRT(rsnew) / b_norm;
    ++result->iterations;
    if (result->residual_norm <= tol) {
      result->converged = 1;
      break;
    }
    const DM_T beta = rsnew / rsold;
    DM_LOCAL(xpby)(r, beta, p, n);
    rsold = rsnew;
  }
done:
  datamunge_free(buf);
  return status;
}

datamunge_status DM_FN(pcg)(DM_OP A, void* a_data, DM_OP M, void* m_data, const DM_T* b, size_t n, DM_T* x,
                            datamunge_linalg_SolverOptions opts, DM_RESULT* result) {
  const size_t max_iter = opts.max_iter ? opts.max_iter : n;
  const DM_T tol = (DM_T)opts.tol;
  DM_T b_norm;
  if (DM_LOCAL(start)(b, n, x, result, &b_norm)) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  DM_T* buf = DM_LOCAL(block)(4, n);
  if (!buf) return DM_NO_MEMORY;
  DM_T *Ap = buf, *r = buf + n, *z = buf + 2 * n, *p = buf + 3 * n;
  DM_CALL(A(x, Ap, n, a_data));
  for (size_t i = 0; i < n; ++i) r[i] = b[i] - Ap[i];
  result->residual_norm = DM_LOCAL(norm2)(r, n) / b_norm;
  if (result->residual_norm <= tol) {
    result->converged = 1;
    goto done;
  }
  DM_CALL(M(r, z, n, m_data));
  for (size_t i = 0; i < n; ++i) p[i] = z[i];
  DM_T rz_old = DM_LOCAL(dot)(r, z, n);
  for (size_t k = 0; k < max_iter; ++k) {
    DM_CALL(A(p, Ap, n, a_data));
    const DM_T pAp = DM_LOCAL(dot)(p, Ap, n);
    if (pAp == (DM_T)0) break;
    const DM_T alpha = rz_old / pAp;
    DM_LOCAL(axpy)(alpha, p, x, n);
    DM_LOCAL(axpy)(-alpha, Ap, r, n);
    result->residual_norm = DM_LOCAL(norm2)(r, n) / b_norm;
    ++result->iterations;
    if (result->residual_norm <= tol) {
      result->converged = 1;
      break;
    }
    DM_CALL(M(r, z, n, m_data));
    const DM_T rz_new = DM_LOCAL(dot)(r, z, n);
    const DM_T beta = rz_new / rz_old;
    DM_LOCAL(xpby)(z, beta, p, n);
    rz_old = rz_new;
  }
done:
  datamunge_free(buf);
  return status;
}

datamunge_status DM_FN(minres)(DM_OP A, void* a_data, const DM_T* b, size_t n, DM_T* x,
                               datamunge_linalg_SolverOptions opts, DM_RESULT* result) {
  const size_t max_iter = opts.max_iter ? opts.max_iter : n;
  const DM_T tol = (DM_T)opts.tol;
  DM_T b_norm;
  if (DM_LOCAL(start)(b, n, x, result, &b_norm)) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  DM_T* buf = DM_LOCAL(block)(10, n);
  if (!buf) return DM_NO_MEMORY;
  DM_T *Ax = buf, *r = buf + n, *v = buf + 2 * n, *v_old = buf + 3 * n, *d_cur = buf + 4 * n,
       *d_old = buf + 5 * n, *Av = buf + 6 * n, *v_new = buf + 7 * n, *d_new = buf + 8 * n;
  DM_CALL(A(x, Ax, n, a_data));
  for (size_t i = 0; i < n; ++i) r[i] = b[i] - Ax[i];
  const DM_T beta1 = DM_LOCAL(norm2)(r, n);
  result->residual_norm = beta1 / b_norm;
  if (result->residual_norm <= tol) {
    result->converged = 1;
    goto done;
  }
  for (size_t i = 0; i < n; ++i) v[i] = r[i] / beta1;
  {
    DM_T beta = beta1, beta_T = (DM_T)0;
    DM_T c_old2 = (DM_T)1, s_old2 = (DM_T)0, c_old = (DM_T)1, s_old = (DM_T)0;
    DM_T phi_bar = beta1;
    for (size_t k = 0; k < max_iter; ++k) {
      DM_CALL(A(v, Av, n, a_data));
      const DM_T alpha = DM_LOCAL(dot)(v, Av, n);
      for (size_t i = 0; i < n; ++i) v_new[i] = Av[i] - alpha * v[i] - beta * v_old[i];
      const DM_T beta_new = DM_LOCAL(norm2)(v_new, n);
      if (beta_new > (DM_T)0)
        for (size_t i = 0; i < n; ++i) v_new[i] /= beta_new;
      const DM_T eps = s_old2 * beta_T;
      const DM_T delta_tilde = c_old2 * beta_T;
      const DM_T delta = c_old * delta_tilde + s_old * alpha;
      const DM_T phi_tilde = c_old * alpha - s_old * delta_tilde;
      const DM_T gamma = DM_SQRT(phi_tilde * phi_tilde + beta_new * beta_new);
      if (gamma == (DM_T)0) break;
      const DM_T c = phi_tilde / gamma;
      const DM_T s = beta_new / gamma;
      for (size_t i = 0; i < n; ++i) d_new[i] = (v[i] - eps * d_old[i] - delta * d_cur[i]) / gamma;
      const DM_T phi = c * phi_bar;
      DM_LOCAL(axpy)(phi, d_new, x, n);
      phi_bar = -s * phi_bar;
      result->residual_norm = DM_FABS(phi_bar) / b_norm;
      ++result->iterations;
      if (result->residual_norm <= tol) {
        result->converged = 1;
        break;
      }
      c_old2 = c_old;
      s_old2 = s_old;
      c_old = c;
      s_old = s;
      DM_T* t = d_old; /* (d_old, d_cur, d_new) <- (d_cur, d_new, d_old) */
      d_old = d_cur;
      d_cur = d_new;
      d_new = t;
      t = v_old; /* (v_old, v, v_new) <- (v, v_new, v_old) */
      v_old = v;
      v = v_new;
      v_new = t;
      beta = beta_new;
      beta_T = beta_new;
    }
  }
done:
  datamunge_free(buf);
  return status;
}

datamunge_status DM_FN(gmres)(DM_OP A, void* a_data, const DM_T* b, size_t n, DM_T* x,
                              datamunge_linalg_SolverOptions opts, size_t restart, DM_RESULT* result) {
  const size_t max_iter = opts.max_iter ? opts.max_iter : n;
  const DM_T tol = (DM_T)opts.tol;
  const size_t m = restart > 0 ? (restart < max_iter ? restart : max_iter) : max_iter;
  DM_T b_norm;
  if (DM_LOCAL(start)(b, n, x, result, &b_norm)) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  /* V: (m + 1) x n basis; H: m columns of m + 1 (H[k][j] = h_{j,k}); cs, sn: m; g: m + 1;
   * w: n; y: m. */
  DM_T* V = DM_LOCAL(block)(m + 1, n);
  DM_T* H = DM_LOCAL(block)(m, m + 1);
  DM_T* small = DM_LOCAL(block)(4, m + 1);
  DM_T* w = DM_LOCAL(block)(1, n);
  if (!V || !H || !small || !w) {
    status = DM_NO_MEMORY;
    goto done;
  }
  {
    DM_T *cs = small, *sn = small + (m + 1), *g = small + 2 * (m + 1), *y = small + 3 * (m + 1);
#define DM_H(k, j) H[(k) * (m + 1) + (j)]
#define DM_VB(k) (V + (k) * n)
    do {
      DM_CALL(A(x, w, n, a_data));
      for (size_t i = 0; i < n; ++i) w[i] = b[i] - w[i];
      const DM_T beta = DM_LOCAL(norm2)(w, n);
      result->residual_norm = beta / b_norm;
      if (result->residual_norm <= tol) {
        result->converged = 1;
        break;
      }
      const DM_T inv_beta = (DM_T)1 / beta;
      for (size_t i = 0; i < n; ++i) DM_VB(0)[i] = w[i] * inv_beta;
      for (size_t i = 0; i <= m; ++i) g[i] = (DM_T)0;
      g[0] = beta;
      for (size_t i = 0; i < m * (m + 1); ++i) H[i] = (DM_T)0;
      size_t k = 0;
      for (; k < m && result->iterations < max_iter; ++k) {
        DM_CALL(A(DM_VB(k), w, n, a_data));
        for (size_t j = 0; j <= k; ++j) {
          DM_H(k, j) = DM_LOCAL(dot)(w, DM_VB(j), n);
          for (size_t i = 0; i < n; ++i) w[i] -= DM_H(k, j) * DM_VB(j)[i];
        }
        DM_H(k, k + 1) = DM_LOCAL(norm2)(w, n);
        if (DM_H(k, k + 1) > (DM_T)0) {
          const DM_T inv = (DM_T)1 / DM_H(k, k + 1);
          for (size_t i = 0; i < n; ++i) DM_VB(k + 1)[i] = w[i] * inv;
        }
        for (size_t j = 0; j < k; ++j) {
          const DM_T h0 = DM_H(k, j), h1 = DM_H(k, j + 1);
          DM_H(k, j) = cs[j] * h0 + sn[j] * h1;
          DM_H(k, j + 1) = -sn[j] * h0 + cs[j] * h1;
        }
        const DM_T gamma = DM_SQRT(DM_H(k, k) * DM_H(k, k) + DM_H(k, k + 1) * DM_H(k, k + 1));
        if (gamma == (DM_T)0) break;
        cs[k] = DM_H(k, k) / gamma;
        sn[k] = DM_H(k, k + 1) / gamma;
        DM_H(k, k) = gamma;
        DM_H(k, k + 1) = (DM_T)0;
        const DM_T gk = g[k];
        g[k] = cs[k] * gk;
        g[k + 1] = -sn[k] * gk;
        result->residual_norm = DM_FABS(g[k + 1]) / b_norm;
        ++result->iterations;
        if (result->residual_norm <= tol) {
          result->converged = 1;
          ++k;
          break;
        }
      }
      for (size_t i = 0; i < k; ++i) y[i] = (DM_T)0;
      for (size_t i = k; i-- > 0;) {
        y[i] = g[i];
        for (size_t j = i + 1; j < k; ++j) y[i] -= DM_H(j, i) * y[j];
        y[i] /= DM_H(i, i);
      }
      for (size_t j = 0; j < k; ++j) DM_LOCAL(axpy)(y[j], DM_VB(j), x, n);
    } while (restart > 0 && !result->converged && result->iterations < max_iter);
#undef DM_H
#undef DM_VB
  }
done:
  datamunge_free(V);
  datamunge_free(H);
  datamunge_free(small);
  datamunge_free(w);
  return status;
}

datamunge_status DM_FN(bicgstab)(DM_OP A, void* a_data, const DM_T* b, size_t n, DM_T* x,
                                 datamunge_linalg_SolverOptions opts, DM_RESULT* result) {
  const size_t max_iter = opts.max_iter ? opts.max_iter : n;
  const DM_T tol = (DM_T)opts.tol;
  DM_T b_norm;
  if (DM_LOCAL(start)(b, n, x, result, &b_norm)) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  DM_T* buf = DM_LOCAL(block)(7, n);
  if (!buf) return DM_NO_MEMORY;
  DM_T *Ax = buf, *r = buf + n, *r_tilde = buf + 2 * n, *v = buf + 3 * n, *p = buf + 4 * n, *s = buf + 5 * n,
       *t = buf + 6 * n;
  DM_CALL(A(x, Ax, n, a_data));
  for (size_t i = 0; i < n; ++i) r[i] = b[i] - Ax[i];
  result->residual_norm = DM_LOCAL(norm2)(r, n) / b_norm;
  if (result->residual_norm <= tol) {
    result->converged = 1;
    goto done;
  }
  for (size_t i = 0; i < n; ++i) r_tilde[i] = r[i];
  {
    DM_T rho_old = (DM_T)1, alpha = (DM_T)1, omega = (DM_T)1;
    for (size_t k = 0; k < max_iter; ++k) {
      const DM_T rho = DM_LOCAL(dot)(r_tilde, r, n);
      if (rho == (DM_T)0) break;
      const DM_T beta = (rho / rho_old) * (alpha / omega);
      for (size_t i = 0; i < n; ++i) p[i] = r[i] + beta * (p[i] - omega * v[i]);
      DM_CALL(A(p, v, n, a_data));
      const DM_T rtv = DM_LOCAL(dot)(r_tilde, v, n);
      if (rtv == (DM_T)0) break;
      alpha = rho / rtv;
      for (size_t i = 0; i < n; ++i) s[i] = r[i] - alpha * v[i];
      result->residual_norm = DM_LOCAL(norm2)(s, n) / b_norm;
      if (result->residual_norm <= tol) {
        DM_LOCAL(axpy)(alpha, p, x, n);
        result->converged = 1;
        ++result->iterations;
        break;
      }
      DM_CALL(A(s, t, n, a_data));
      const DM_T tt = DM_LOCAL(dot)(t, t, n);
      if (tt == (DM_T)0) break;
      omega = DM_LOCAL(dot)(t, s, n) / tt;
      DM_LOCAL(axpy)(alpha, p, x, n);
      DM_LOCAL(axpy)(omega, s, x, n);
      for (size_t i = 0; i < n; ++i) r[i] = s[i] - omega * t[i];
      result->residual_norm = DM_LOCAL(norm2)(r, n) / b_norm;
      ++result->iterations;
      if (result->residual_norm <= tol) {
        result->converged = 1;
        break;
      }
      if (omega == (DM_T)0) break;
      rho_old = rho;
    }
  }
done:
  datamunge_free(buf);
  return status;
}

#undef DM_NO_MEMORY
#undef DM_CALL
#undef DM_CAT_
#undef DM_CAT
#undef DM_SFX
#undef DM_FN
#undef DM_LOCAL
#undef DM_OP
#undef DM_RESULT
#undef DM_T
#undef DM_S
#undef DM_SQRT
#undef DM_FABS
