/** @file nonlinear.c
 *  @brief Private helpers of the nonlinear filters (see nonlinear.h). */
#include "nonlinear.h"

#include <datamunge/base/alloc.h>
#include <datamunge/base/view.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <string.h>

static datamunge_cmat_f64 cm(const double* p, size_t r, size_t c) { return datamunge_cmat_f64_of(p, r, c); }
static datamunge_mat_f64 mm(double* p, size_t r, size_t c) { return datamunge_mat_f64_of(p, r, c); }

datamunge_status datamunge_filter_detail_no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "filter: out of memory");
}

double* datamunge_filter_detail_buf(size_t count) {
  return (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
}

double* datamunge_filter_detail_zeros(size_t count) {
  double* p = datamunge_filter_detail_buf(count);
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

double* datamunge_filter_detail_copy(const double* src, size_t count) {
  double* p = datamunge_filter_detail_buf(count);
  if (p && count) memcpy(p, src, count * sizeof(double));
  return p;
}

datamunge_status datamunge_filter_detail_matmul(const double* a, size_t ar, size_t ac, const double* b, size_t br,
                                                size_t bc, double* out) {
  if (ac != br) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "DenseMatrix::operator*: cols != rhs.rows");
  for (size_t i = 0; i < ar * bc; ++i) out[i] = 0.0;
  return datamunge_linalg_dense_matmul_f64(cm(a, ar, ac), cm(b, br, bc), mm(out, ar, bc));
}

datamunge_status datamunge_filter_detail_add(const double* a, size_t ar, size_t ac, const double* b, size_t br,
                                             size_t bc, int subtract, double* out) {
  if (ar != br || ac != bc)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, subtract ? "DenseMatrix::operator-: shape mismatch"
                                                                : "DenseMatrix::operator+: shape mismatch");
  return subtract ? datamunge_linalg_dense_sub_f64(cm(a, ar, ac), cm(b, br, bc), mm(out, ar, ac))
                  : datamunge_linalg_dense_add_f64(cm(a, ar, ac), cm(b, br, bc), mm(out, ar, ac));
}

datamunge_status datamunge_filter_detail_scale(const double* a, size_t r, size_t c, double s, double* out) {
  return datamunge_linalg_dense_scale_f64(cm(a, r, c), s, mm(out, r, c));
}

datamunge_status datamunge_filter_detail_lu_inverse(const double* a, size_t r, size_t c, double* out) {
  double* lu = datamunge_filter_detail_copy(a, r * c);
  size_t* piv = (size_t*)datamunge_alloc((r ? r : 1) * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  int singular = 0;
  if (!lu || !piv) {
    st = datamunge_filter_detail_no_memory();
    goto done;
  }
  if ((st = datamunge_linalg_lu_f64(mm(lu, r, c), piv, &singular)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < r * r; ++i) out[i] = 0.0;
  st = datamunge_linalg_LUDecomposition_inverse_f64(cm(lu, r, c), piv, singular, mm(out, r, r));
done:
  datamunge_free(lu);
  datamunge_free(piv);
  return st;
}

datamunge_status datamunge_filter_detail_cholesky_L(const double* a, size_t r, size_t c, double* L) {
  int ok = 0;
  for (size_t i = 0; i < r * r; ++i) L[i] = 0.0;
  return datamunge_linalg_cholesky_f64(cm(a, r, c), mm(L, r, r), &ok);
}

datamunge_status datamunge_filter_detail_matvec(const double* m, size_t r, size_t c, const double* v, size_t size,
                                                double* out) {
  return datamunge_filter_detail_matmul(m, r, c, v, size, 1, out);
}

datamunge_status datamunge_filter_detail_eval(const datamunge_filter_VectorFunction* fn, const double* x, size_t n,
                                              double** out, size_t* out_size) {
  double* r = NULL;
  size_t m = 0;
  *out = NULL;
  *out_size = 0;
  DATAMUNGE_TRY(fn->evaluate(fn->self, x, n, &r, &m));
  if (!r) {
    r = datamunge_filter_detail_buf(m);
    if (!r) return datamunge_filter_detail_no_memory();
  }
  *out = r;
  *out_size = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_filter_detail_jacobian(const datamunge_filter_VectorFunction* fn, const double* x, size_t n,
                                                  double h, double** J_out, size_t* m_out) {
  double *f0 = NULL, *fp = NULL, *fm = NULL, *J = NULL, *pert = NULL;
  size_t m = 0, mp = 0, mmn = 0;
  datamunge_status st = datamunge_filter_detail_eval(fn, x, n, &f0, &m);
  if (st != DATAMUNGE_OK) return st;
  J = datamunge_filter_detail_zeros(m * n);
  pert = datamunge_filter_detail_copy(x, n);
  if (!J || !pert) {
    st = datamunge_filter_detail_no_memory();
    goto done;
  }
  for (size_t j = 0; j < n; ++j) {
    const double original = pert[j];
    pert[j] = original + h;
    if ((st = datamunge_filter_detail_eval(fn, pert, n, &fp, &mp)) != DATAMUNGE_OK) goto done;
    pert[j] = original - h;
    if ((st = datamunge_filter_detail_eval(fn, pert, n, &fm, &mmn)) != DATAMUNGE_OK) goto done;
    pert[j] = original;
    if (mp < m || mmn < m) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "numerical_jacobian: function output size changed");
      goto done;
    }
    for (size_t i = 0; i < m; ++i) J[i * n + j] = (fp[i] - fm[i]) / (2.0 * h);
    datamunge_free(fp);
    datamunge_free(fm);
    fp = fm = NULL;
  }
  *J_out = J;
  *m_out = m;
  J = NULL;
done:
  datamunge_free(f0);
  datamunge_free(fp);
  datamunge_free(fm);
  datamunge_free(J);
  datamunge_free(pert);
  return st;
}

datamunge_status datamunge_filter_detail_normals(datamunge_random_Source* src, double* out, size_t count) {
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(datamunge_random_normal(src, &out[i]));
  return DATAMUNGE_OK;
}

void datamunge_filter_detail_members_free(dm_filter_vec* members, size_t count) {
  if (!members) return;
  for (size_t i = 0; i < count; ++i) datamunge_free(members[i].data);
  datamunge_free(members);
}

dm_filter_vec* datamunge_filter_detail_members_copy(const dm_filter_vec* members, size_t count) {
  dm_filter_vec* out = (dm_filter_vec*)datamunge_alloc((count ? count : 1) * sizeof *out);
  if (!out) return NULL;
  for (size_t i = 0; i < count; ++i) {
    out[i].size = members[i].size;
    out[i].data = datamunge_filter_detail_copy(members[i].data, members[i].size);
    if (!out[i].data) {
      datamunge_filter_detail_members_free(out, i);
      return NULL;
    }
  }
  return out;
}

datamunge_status datamunge_filter_detail_ragged(const char* who) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: members differ in size", who);
}
