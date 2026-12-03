/* C tests for datamunge/linalg/dense_matrix.h. */
#include "../check.h"

#include <datamunge/linalg/dense_matrix.h>

static void test_arithmetic(void) {
  const double a[6] = {1, 2, 3, 4, 5, 6}, b[6] = {6, 5, 4, 3, 2, 1};
  double out[6];
  const datamunge_cmat_f64 A = {a, 2, 3, 3, 1}, B = {b, 2, 3, 3, 1};
  datamunge_mat_f64 O = {out, 2, 3, 3, 1};
  CHECK_OK(datamunge_linalg_dense_add_f64(A, B, O));
  for (int k = 0; k < 6; ++k) CHECK_NEAR(out[k], 7, 0);
  CHECK_OK(datamunge_linalg_dense_sub_f64(A, B, O));
  CHECK_NEAR(out[0], -5, 0);
  CHECK_NEAR(out[5], 5, 0);
  CHECK_OK(datamunge_linalg_dense_neg_f64(A, O));
  CHECK_NEAR(out[4], -5, 0);
  CHECK_OK(datamunge_linalg_dense_scale_f64(A, 2, O));
  CHECK_NEAR(out[2], 6, 0);
  /* in place: out = out + a */
  CHECK_OK(datamunge_linalg_dense_add_f64(datamunge_mat_f64_const(O), A, O));
  CHECK_NEAR(out[2], 9, 0);
  /* shape mismatch */
  const datamunge_cmat_f64 T = {a, 3, 2, 2, 1};
  CHECK_STATUS(datamunge_linalg_dense_add_f64(A, T, O), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_CONTAINS(datamunge_last_error(), "shape mismatch");
}

static void test_products(void) {
  const double a[6] = {1, 2, 3, 4, 5, 6}; /* 2x3 */
  double p[4], t[6], y[2];
  const datamunge_cmat_f64 A = {a, 2, 3, 3, 1};
  /* A A^T through a column-major view of the same storage */
  const datamunge_cmat_f64 At = {a, 3, 2, 1, 3};
  CHECK_OK(datamunge_linalg_dense_matmul_f64(A, At, (datamunge_mat_f64){p, 2, 2, 2, 1}));
  CHECK_NEAR(p[0], 14, 0);
  CHECK_NEAR(p[1], 32, 0);
  CHECK_NEAR(p[2], 32, 0);
  CHECK_NEAR(p[3], 77, 0);
  CHECK_STATUS(datamunge_linalg_dense_matmul_f64(A, A, (datamunge_mat_f64){p, 2, 2, 2, 1}), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_linalg_dense_transpose_f64(A, (datamunge_mat_f64){t, 3, 2, 2, 1}));
  CHECK_NEAR(t[1], 4, 0);
  CHECK_NEAR(t[4], 3, 0);
  const double x[3] = {1, 0, -1};
  CHECK_OK(datamunge_linalg_dense_matvec_f64(A, datamunge_cvec_f64_of(x, 3), datamunge_vec_f64_of(y, 2)));
  CHECK_NEAR(y[0], -2, 0);
  CHECK_NEAR(y[1], -2, 0);
  CHECK_STATUS(datamunge_linalg_dense_matvec_f64(A, datamunge_cvec_f64_of(x, 2), datamunge_vec_f64_of(y, 2)),
               DATAMUNGE_INVALID_ARGUMENT);
}

static void test_identity_trace_norms(void) {
  double id[9];
  CHECK_OK(datamunge_linalg_dense_set_identity_f64((datamunge_mat_f64){id, 3, 3, 3, 1}));
  double tr = -1;
  CHECK_OK(datamunge_linalg_dense_trace_f64((datamunge_cmat_f64){id, 3, 3, 3, 1}, &tr));
  CHECK_NEAR(tr, 3, 0);
  CHECK_STATUS(datamunge_linalg_dense_trace_f64((datamunge_cmat_f64){id, 2, 3, 3, 1}, &tr), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_linalg_dense_set_identity_f64((datamunge_mat_f64){id, 2, 3, 3, 1}), DATAMUNGE_INVALID_ARGUMENT);

  const double m[4] = {1, -2, 3, -4};
  const datamunge_cmat_f64 M = {m, 2, 2, 2, 1};
  CHECK_NEAR(datamunge_linalg_dense_norm_frobenius_f64(M), 5.477225575051661, 1e-15);
  CHECK_NEAR(datamunge_linalg_dense_norm_1_f64(M), 6, 0);
  CHECK_NEAR(datamunge_linalg_dense_norm_inf_f64(M), 7, 0);
  CHECK_NEAR(datamunge_linalg_dense_norm_max_f64(M), 4, 0);
  CHECK_NEAR(datamunge_linalg_dense_norm_max_f64((datamunge_cmat_f64){m, 0, 0, 0, 1}), 0, 0);

  const float mf[4] = {1, -2, 3, -4};
  CHECK_NEAR(datamunge_linalg_dense_norm_inf_f32((datamunge_cmat_f32){mf, 2, 2, 2, 1}), 7, 0);
  const long double ml[4] = {1, -2, 3, -4};
  CHECK_NEAR((double)datamunge_linalg_dense_norm_1_ld((datamunge_cmat_ld){ml, 2, 2, 2, 1}), 6, 0);
}

static void test_integers(void) {
  const uint8_t a[4] = {200, 100, 1, 2};
  uint8_t out[4];
  CHECK_OK(datamunge_linalg_dense_add_u8((datamunge_cmat_u8){a, 2, 2, 2, 1}, (datamunge_cmat_u8){a, 2, 2, 2, 1},
                                         (datamunge_mat_u8){out, 2, 2, 2, 1}));
  CHECK(out[0] == 144); /* wraps modulo 256 */
  CHECK(out[3] == 4);
  const int64_t b[4] = {1, 2, 3, 4};
  int64_t p[4], tr = 0;
  const datamunge_cmat_i64 B = {b, 2, 2, 2, 1};
  CHECK_OK(datamunge_linalg_dense_matmul_i64(B, B, (datamunge_mat_i64){p, 2, 2, 2, 1}));
  CHECK(p[0] == 7 && p[1] == 10 && p[2] == 15 && p[3] == 22);
  CHECK_OK(datamunge_linalg_dense_trace_i64(B, &tr));
  CHECK(tr == 5);
  size_t s[4];
  CHECK_OK(datamunge_linalg_dense_set_identity_sz((datamunge_mat_sz){s, 2, 2, 2, 1}));
  CHECK(s[0] == 1 && s[1] == 0 && s[3] == 1);
}

int main(void) {
  test_arithmetic();
  test_products();
  test_identity_trace_norms();
  test_integers();
  return check_finish();
}
