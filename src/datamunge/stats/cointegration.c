/** @file cointegration.c
 *  @brief Johansen eigenproblem, Osterwald-Lenum tables, reduced-rank VECM estimation and forecasts. */
#include <datamunge/stats/cointegration.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/* Osterwald-Lenum (1992) trace critical values (90%, 95%, 99%) for 1..12 free dimensions and
 * det_order -1, 0, 1, as tabulated in statsmodels. */
static const double trace_table[3][12][3] = {
    {{2.9762, 4.1296, 6.9406},
     {10.4741, 12.3212, 16.364},
     {21.7781, 24.2761, 29.5147},
     {37.0339, 40.1749, 46.5716},
     {56.2839, 60.0627, 67.6367},
     {79.5329, 83.9383, 92.7136},
     {106.7351, 111.7797, 121.7375},
     {137.9954, 143.6691, 154.7977},
     {173.2292, 179.5199, 191.8122},
     {212.4721, 219.4051, 232.8291},
     {255.6732, 263.2603, 277.9962},
     {302.9054, 311.1288, 326.9716}},
    {{2.7055, 3.8415, 6.6349},
     {13.4294, 15.4943, 19.9349},
     {27.0669, 29.7961, 35.4628},
     {44.4929, 47.8545, 54.6815},
     {65.8202, 69.8189, 77.8202},
     {91.109, 95.7542, 104.9637},
     {120.3673, 125.6185, 135.9825},
     {153.6341, 159.529, 171.0905},
     {190.8714, 197.3772, 210.0366},
     {232.103, 239.2468, 253.2526},
     {277.374, 285.1402, 300.2821},
     {326.5354, 334.9795, 351.215}},
    {{2.7055, 3.8415, 6.6349},
     {16.1619, 18.3985, 23.1485},
     {32.0645, 35.0116, 41.0815},
     {51.6492, 55.2459, 62.5202},
     {75.1027, 79.3422, 87.7748},
     {102.4674, 107.3429, 116.9829},
     {133.7852, 139.278, 150.0778},
     {169.0618, 175.1584, 187.1891},
     {208.3582, 215.1268, 228.2226},
     {251.6293, 259.0267, 273.3838},
     {298.8836, 306.8988, 322.4264},
     {350.1125, 358.719, 375.3203}}};

/* Maximum-eigenvalue critical values, laid out as trace_table. */
static const double max_table[3][12][3] = {
    {{2.9762, 4.1296, 6.9406},
     {9.4748, 11.2246, 15.0923},
     {15.7175, 17.7961, 22.2519},
     {21.837, 24.1592, 29.0609},
     {27.916, 30.4428, 35.7359},
     {33.9271, 36.6301, 42.2333},
     {39.9085, 42.7679, 48.6606},
     {45.893, 48.8795, 55.0335},
     {51.8528, 54.9629, 61.3449},
     {57.7954, 61.0404, 67.6415},
     {63.7248, 67.0756, 73.8856},
     {69.6513, 73.0946, 80.0937}},
    {{2.7055, 3.8415, 6.6349},
     {12.2971, 14.2639, 18.52},
     {18.8928, 21.1314, 25.865},
     {25.1236, 27.5858, 32.7172},
     {31.2379, 33.8777, 39.3693},
     {37.2786, 40.0763, 45.8662},
     {43.2947, 46.2299, 52.3069},
     {49.2855, 52.3622, 58.6634},
     {55.2412, 58.4332, 64.996},
     {61.2041, 64.504, 71.2525},
     {67.1307, 70.5392, 77.4877},
     {73.0563, 76.5734, 83.7105}},
    {{2.7055, 3.8415, 6.6349},
     {15.0006, 17.1481, 21.7465},
     {21.8731, 24.2522, 29.2631},
     {28.2398, 30.8151, 36.193},
     {34.4202, 37.1646, 42.8612},
     {40.5244, 43.4183, 49.4095},
     {46.5583, 49.5875, 55.8171},
     {52.5858, 55.7302, 62.1741},
     {58.5316, 61.8051, 68.503},
     {64.5292, 67.904, 74.7434},
     {70.463, 73.9355, 81.0678},
     {76.4081, 79.9878, 87.2395}}};

/* ---- Scratch matrices: every temporary lives in a pool released at the end of a call. ---- */

typedef struct {
  double* a;
  size_t r, c;
} Mat;

#define M(m, i, j) ((m).a[(i) * (m).c + (j)])

typedef struct {
  void** items;
  size_t n, cap;
} Pool;

static void pool_release(Pool* p) {
  for (size_t i = 0; i < p->n; ++i) datamunge_free(p->items[i]);
  datamunge_free(p->items);
  p->items = NULL;
  p->n = p->cap = 0;
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "cointegration: out of memory"); }

/* Zeroed array of count doubles owned by the pool. */
static datamunge_status pool_doubles(Pool* p, size_t count, double** out) {
  if (count > SIZE_MAX / sizeof(double)) return no_memory();
  if (p->n == p->cap) {
    const size_t cap = p->cap ? 2 * p->cap : 32;
    void** items = (void**)datamunge_realloc(p->items, cap * sizeof *items);
    if (!items) return no_memory();
    p->items = items;
    p->cap = cap;
  }
  double* a = (double*)datamunge_calloc(count ? count : 1, sizeof(double));
  if (!a) return no_memory();
  p->items[p->n++] = a;
  *out = a;
  return DATAMUNGE_OK;
}

/* Zero r x c matrix. */
static datamunge_status mnew(Pool* p, size_t r, size_t c, Mat* out) {
  if (c && r > SIZE_MAX / c) return no_memory();
  out->r = r;
  out->c = c;
  return pool_doubles(p, r * c, &out->a);
}

/* Product a b. */
static datamunge_status mul(Pool* p, Mat a, Mat b, Mat* out) {
  Mat c;
  DATAMUNGE_TRY(mnew(p, a.r, b.c, &c));
  for (size_t i = 0; i < a.r; ++i)
    for (size_t k = 0; k < a.c; ++k) {
      const double v = M(a, i, k);
      for (size_t j = 0; j < b.c; ++j) M(c, i, j) += v * M(b, k, j);
    }
  *out = c;
  return DATAMUNGE_OK;
}

/* Transpose. */
static datamunge_status tr(Pool* p, Mat a, Mat* out) {
  Mat t;
  DATAMUNGE_TRY(mnew(p, a.c, a.r, &t));
  for (size_t i = 0; i < a.r; ++i)
    for (size_t j = 0; j < a.c; ++j) M(t, j, i) = M(a, i, j);
  *out = t;
  return DATAMUNGE_OK;
}

/* Function a^power of a symmetric positive definite matrix through its eigen decomposition;
 * logdet (when not NULL) receives the log determinant. */
static datamunge_status spd_power(Pool* p, Mat a, double power, double* logdet, Mat* out) {
  const size_t k = a.r;
  Mat o, vectors;
  double* values;
  DATAMUNGE_TRY(mnew(p, k, k, &o));
  if (logdet) *logdet = 0;
  if (k == 0) {
    *out = o;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(mnew(p, k, k, &vectors));
  DATAMUNGE_TRY(pool_doubles(p, k, &values));
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(a.a, a.r, a.c), values,
                                                     datamunge_mat_f64_of(vectors.a, k, k)));
  if (!(values[k - 1] > 1e-13 * values[0]))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cointegration: singular moment matrix (collinear data?)");
  for (size_t e = 0; e < k; ++e) {
    const double f = pow(values[e], power);
    if (logdet) *logdet += log(values[e]);
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) M(o, i, j) += M(vectors, i, e) * M(vectors, j, e) * f;
  }
  *out = o;
  return DATAMUNGE_OK;
}

/* Residuals of the columns of y after least-squares projection on the columns of x. The result
 * may alias y (when x has no columns); callers never modify it. */
static datamunge_status residualize(Pool* p, Mat y, Mat x, Mat* out) {
  if (x.c == 0) {
    *out = y;
    return DATAMUNGE_OK;
  }
  Mat xt, xtx, inv, xty, coef, fit, r;
  DATAMUNGE_TRY(tr(p, x, &xt));
  DATAMUNGE_TRY(mul(p, xt, x, &xtx));
  DATAMUNGE_TRY(spd_power(p, xtx, -1, NULL, &inv));
  DATAMUNGE_TRY(mul(p, xt, y, &xty));
  DATAMUNGE_TRY(mul(p, inv, xty, &coef));
  DATAMUNGE_TRY(mnew(p, y.r, y.c, &r));
  if (y.r && y.c) memcpy(r.a, y.a, y.r * y.c * sizeof(double));
  DATAMUNGE_TRY(mul(p, x, coef, &fit));
  for (size_t i = 0; i < r.r; ++i)
    for (size_t j = 0; j < r.c; ++j) M(r, i, j) -= M(fit, i, j);
  *out = r;
  return DATAMUNGE_OK;
}

/* Polynomial trend regressors in s in [-1, 1] (statsmodels np.vander(linspace(-1, 1, n))). */
static datamunge_status trend_basis(Pool* p, size_t n, int order, Mat* out) {
  Mat x;
  DATAMUNGE_TRY(mnew(p, n, (size_t)(order + 1), &x));
  for (size_t t = 0; t < n; ++t) {
    const double s = n > 1 ? -1 + 2 * (double)t / (double)(n - 1) : 0.0;
    for (int c = 0; c <= order; ++c) M(x, t, (size_t)c) = pow(s, (double)(order - c));
  }
  *out = x;
  return DATAMUNGE_OK;
}

/* Validates the data matrix and copies it into a pool matrix. */
static datamunge_status check_data(Pool* p, datamunge_cmat_f64 y, const char* what, Mat* out) {
  if (y.cols < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need at least two series", what);
  for (size_t i = 0; i < y.rows; ++i)
    for (size_t j = 0; j < y.cols; ++j)
      if (!isfinite(AT(y, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: observations must be finite", what);
  Mat m;
  DATAMUNGE_TRY(mnew(p, y.rows, y.cols, &m));
  for (size_t i = 0; i < y.rows; ++i)
    for (size_t j = 0; j < y.cols; ++j) M(m, i, j) = AT(y, i, j);
  *out = m;
  return DATAMUNGE_OK;
}

/* Solves S_k0 S_00^{-1} S_0k v = lambda S_kk v: values (s0k.c of them, decreasing) and eigenvectors
 * as columns with V' S_kk V = I. */
static datamunge_status canonical(Pool* p, Mat s00, Mat s0k, Mat skk, double** values, Mat* vectors) {
  Mat root, s0kt, inv00, a, b, c, m, sym, vec;
  DATAMUNGE_TRY(spd_power(p, skk, -.5, NULL, &root));
  DATAMUNGE_TRY(tr(p, s0k, &s0kt));
  DATAMUNGE_TRY(spd_power(p, s00, -1, NULL, &inv00));
  DATAMUNGE_TRY(mul(p, s0kt, inv00, &a));
  DATAMUNGE_TRY(mul(p, a, s0k, &b));
  DATAMUNGE_TRY(mul(p, root, b, &c));
  DATAMUNGE_TRY(mul(p, c, root, &m));
  DATAMUNGE_TRY(mnew(p, m.r, m.c, &sym));
  for (size_t i = 0; i < m.r; ++i)
    for (size_t j = 0; j < m.c; ++j) M(sym, i, j) = .5 * (M(m, i, j) + M(m, j, i));
  DATAMUNGE_TRY(mnew(p, sym.r, sym.r, &vec));
  DATAMUNGE_TRY(pool_doubles(p, sym.r, values));
  if (sym.r)
    DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(sym.a, sym.r, sym.c), *values,
                                                       datamunge_mat_f64_of(vec.a, vec.r, vec.c)));
  return mul(p, root, vec, vectors);
}

/* Divides every element by d. */
static void scale_down(Mat m, double d) {
  for (size_t i = 0; i < m.r; ++i)
    for (size_t j = 0; j < m.c; ++j) M(m, i, j) /= d;
}

/* Library-allocated copy of a pool block (count elements). */
static double* export_copy(const double* a, size_t count) {
  double* out = (double*)datamunge_calloc(count ? count : 1, sizeof(double));
  if (out && a && count) memcpy(out, a, count * sizeof(double));
  return out;
}

void datamunge_stats_JohansenTest_clear(datamunge_stats_JohansenTest* test) {
  if (!test) return;
  datamunge_free(test->eigenvalues);
  datamunge_free(test->eigenvectors);
  datamunge_free(test->trace);
  datamunge_free(test->max_eigenvalue);
  datamunge_free(test->trace_critical);
  datamunge_free(test->max_eigenvalue_critical);
  memset(test, 0, sizeof *test);
}

static datamunge_status johansen(Pool* p, datamunge_cmat_f64 yv, datamunge_stats_JohansenOptions options,
                                 datamunge_stats_JohansenTest* out) {
  Mat y;
  DATAMUNGE_TRY(check_data(p, yv, "johansen_test", &y));
  const size_t n = y.r, K = y.c, k = options.lagged_differences;
  const int order = options.deterministic == DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_NONE       ? -1
                    : options.deterministic == DATAMUNGE_STATS_JOHANSEN_DETERMINISTIC_CONSTANT ? 0
                                                                                              : 1;
  if (n < k + K + 4) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "johansen_test: too few observations");
  Mat basis0, levels;
  DATAMUNGE_TRY(trend_basis(p, n, order, &basis0));
  DATAMUNGE_TRY(residualize(p, y, basis0, &levels));
  const size_t T = n - 1 - k;
  const int f = order > -1 ? 0 : -1;
  Mat dx, lx, z;
  DATAMUNGE_TRY(mnew(p, T, K, &dx));
  DATAMUNGE_TRY(mnew(p, T, K, &lx));
  if (k && K > SIZE_MAX / k) return no_memory();
  DATAMUNGE_TRY(mnew(p, T, K * k, &z));
  for (size_t t = 0; t < T; ++t)
    for (size_t j = 0; j < K; ++j) {
      M(dx, t, j) = M(levels, t + k + 1, j) - M(levels, t + k, j);
      M(lx, t, j) = M(levels, t + k, j);
      for (size_t l = 1; l <= k; ++l) M(z, t, (l - 1) * K + j) = M(levels, t + k + 1 - l, j) - M(levels, t + k - l, j);
    }
  Mat basis, zd, r0a, r0, rka, rk;
  DATAMUNGE_TRY(trend_basis(p, T, f, &basis));
  DATAMUNGE_TRY(residualize(p, z, basis, &zd));
  DATAMUNGE_TRY(residualize(p, dx, basis, &r0a));
  DATAMUNGE_TRY(residualize(p, r0a, zd, &r0));
  DATAMUNGE_TRY(residualize(p, lx, basis, &rka));
  DATAMUNGE_TRY(residualize(p, rka, zd, &rk));
  const double Td = (double)T;
  Mat r0t, rkt, s00, sk0, skk, s0k;
  DATAMUNGE_TRY(tr(p, r0, &r0t));
  DATAMUNGE_TRY(tr(p, rk, &rkt));
  DATAMUNGE_TRY(mul(p, r0t, r0, &s00));
  DATAMUNGE_TRY(mul(p, rkt, r0, &sk0));
  DATAMUNGE_TRY(mul(p, rkt, rk, &skk));
  for (size_t i = 0; i < K; ++i)
    for (size_t j = 0; j < K; ++j) {
      M(s00, i, j) /= Td;
      M(sk0, i, j) /= Td;
      M(skk, i, j) /= Td;
    }
  DATAMUNGE_TRY(tr(p, sk0, &s0k));
  double* values;
  Mat vectors;
  DATAMUNGE_TRY(canonical(p, s00, s0k, skk, &values, &vectors));
  for (size_t c = 0; c < K; ++c) {
    size_t i = 0;
    while (i + 1 < K && M(vectors, i, c) == 0) ++i;
    if (M(vectors, i, c) < 0)
      for (size_t a = 0; a < K; ++a) M(vectors, a, c) = -M(vectors, a, c);
  }

  datamunge_stats_JohansenTest r;
  memset(&r, 0, sizeof r);
  r.variables = K;
  r.observations = T;
  r.eigenvalues = export_copy(values, K);
  r.eigenvectors = export_copy(vectors.a, K * K);
  r.trace = export_copy(NULL, K);
  r.max_eigenvalue = export_copy(NULL, K);
  r.trace_critical = export_copy(NULL, 3 * K);
  r.max_eigenvalue_critical = export_copy(NULL, 3 * K);
  if (!r.eigenvalues || !r.eigenvectors || !r.trace || !r.max_eigenvalue || !r.trace_critical ||
      !r.max_eigenvalue_critical) {
    datamunge_stats_JohansenTest_clear(&r);
    return no_memory();
  }
  const size_t table = (size_t)(order + 1);
  r.trace_rank = r.max_eigenvalue_rank = K;
  for (size_t i = 0; i < K; ++i) {
    double s = 0;
    for (size_t j = i; j < K; ++j) s += log1p(-r.eigenvalues[j]);
    r.trace[i] = -Td * s;
    r.max_eigenvalue[i] = -Td * log1p(-r.eigenvalues[i]);
    const size_t free_dims = K - i;
    for (int q = 0; q < 3; ++q) {
      r.trace_critical[3 * i + (size_t)q] = free_dims <= 12 ? trace_table[table][free_dims - 1][q] : NAN;
      r.max_eigenvalue_critical[3 * i + (size_t)q] = free_dims <= 12 ? max_table[table][free_dims - 1][q] : NAN;
    }
  }
  for (size_t i = 0; i < K; ++i)
    if (!(r.trace[i] > r.trace_critical[3 * i + 1])) {
      r.trace_rank = i;
      break;
    }
  for (size_t i = 0; i < K; ++i)
    if (!(r.max_eigenvalue[i] > r.max_eigenvalue_critical[3 * i + 1])) {
      r.max_eigenvalue_rank = i;
      break;
    }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_johansen_test(datamunge_cmat_f64 y, datamunge_stats_JohansenOptions options,
                                               datamunge_stats_JohansenTest* out) {
  memset(out, 0, sizeof *out);
  Pool p = {NULL, 0, 0};
  const datamunge_status st = johansen(&p, y, options, out);
  pool_release(&p);
  return st;
}

void datamunge_stats_VecmModel_clear(datamunge_stats_VecmModel* model) {
  if (!model) return;
  double** arrays[] = {&model->alpha,
                       &model->beta,
                       &model->beta_deterministic,
                       &model->gamma,
                       &model->deterministic,
                       &model->alpha_standard_errors,
                       &model->beta_standard_errors,
                       &model->beta_deterministic_standard_errors,
                       &model->gamma_standard_errors,
                       &model->deterministic_standard_errors,
                       &model->sigma,
                       &model->residuals,
                       &model->eigenvalues,
                       &model->var_coefficients,
                       &model->history};
  for (size_t i = 0; i < sizeof arrays / sizeof arrays[0]; ++i) datamunge_free(*arrays[i]);
  memset(model, 0, sizeof *model);
}

static datamunge_status vecm(Pool* p, datamunge_cmat_f64 yv, datamunge_stats_VecmOptions options,
                             datamunge_stats_VecmModel* out) {
  Mat y;
  DATAMUNGE_TRY(check_data(p, yv, "fit_vecm", &y));
  const size_t n = y.r, K = y.c, k = options.lagged_differences, r = options.rank;
  if (r < 1 || r >= K) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_vecm: rank must lie in 1..K-1");
  const size_t pp = k + 1;
  const int ci = options.constant == DATAMUNGE_STATS_VECM_TERM_INSIDE,
            co = options.constant == DATAMUNGE_STATS_VECM_TERM_OUTSIDE;
  const int li = options.trend == DATAMUNGE_STATS_VECM_TERM_INSIDE, lo = options.trend == DATAMUNGE_STATS_VECM_TERM_OUTSIDE;
  const size_t din = (size_t)(ci + li), dout = (size_t)(co + lo), m1 = K + din, mx = K * k + dout;
  if (n <= pp + mx + m1 + 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_vecm: too few observations");
  const size_t T = n - pp;
  Mat dy, y1, dxm;
  DATAMUNGE_TRY(mnew(p, T, K, &dy));
  DATAMUNGE_TRY(mnew(p, T, m1, &y1));
  DATAMUNGE_TRY(mnew(p, T, mx, &dxm));
  for (size_t t = 0; t < T; ++t) {
    const size_t now = pp + t; /* row of y_t */
    for (size_t j = 0; j < K; ++j) {
      M(dy, t, j) = M(y, now, j) - M(y, now - 1, j);
      M(y1, t, j) = M(y, now - 1, j);
      for (size_t l = 1; l <= k; ++l) M(dxm, t, (l - 1) * K + j) = M(y, now - l, j) - M(y, now - l - 1, j);
    }
    size_t c = K;
    if (ci) M(y1, t, c++) = 1;
    if (li) M(y1, t, c) = (double)(t + pp);
    c = K * k;
    if (co) M(dxm, t, c++) = 1;
    if (lo) M(dxm, t, c) = (double)(t + pp + 1);
  }
  Mat r0, r1, r0t, r1t, s00, s01, s11;
  DATAMUNGE_TRY(residualize(p, dy, dxm, &r0));
  DATAMUNGE_TRY(residualize(p, y1, dxm, &r1));
  const double Td = (double)T;
  DATAMUNGE_TRY(tr(p, r0, &r0t));
  DATAMUNGE_TRY(tr(p, r1, &r1t));
  DATAMUNGE_TRY(mul(p, r0t, r0, &s00));
  DATAMUNGE_TRY(mul(p, r0t, r1, &s01));
  DATAMUNGE_TRY(mul(p, r1t, r1, &s11));
  scale_down(s00, Td);
  scale_down(s01, Td);
  scale_down(s11, Td);
  double* values;
  Mat vectors;
  DATAMUNGE_TRY(canonical(p, s00, s01, s11, &values, &vectors));
  /* Cointegrating vectors (with restricted deterministic rows), normalized on the first r rows. */
  Mat b, a, inv;
  DATAMUNGE_TRY(mnew(p, m1, r, &b));
  for (size_t i = 0; i < m1; ++i)
    for (size_t j = 0; j < r; ++j) M(b, i, j) = M(vectors, i, j);
  /* Invert the r by r leading block by Gauss-Jordan with partial pivoting. */
  DATAMUNGE_TRY(mnew(p, r, r, &a));
  DATAMUNGE_TRY(mnew(p, r, r, &inv));
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j < r; ++j) M(a, i, j) = M(b, i, j);
  for (size_t i = 0; i < r; ++i) M(inv, i, i) = 1;
  for (size_t c = 0; c < r; ++c) {
    size_t piv = c;
    for (size_t i = c + 1; i < r; ++i)
      if (fabs(M(a, i, c)) > fabs(M(a, piv, c))) piv = i;
    if (fabs(M(a, piv, c)) < 1e-14)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "fit_vecm: cannot normalize the cointegrating vectors");
    for (size_t j = 0; j < r; ++j) {
      double t = M(a, c, j);
      M(a, c, j) = M(a, piv, j);
      M(a, piv, j) = t;
      t = M(inv, c, j);
      M(inv, c, j) = M(inv, piv, j);
      M(inv, piv, j) = t;
    }
    const double d = M(a, c, c);
    for (size_t j = 0; j < r; ++j) {
      M(a, c, j) /= d;
      M(inv, c, j) /= d;
    }
    for (size_t i = 0; i < r; ++i)
      if (i != c) {
        const double f = M(a, i, c);
        for (size_t j = 0; j < r; ++j) {
          M(a, i, j) -= f * M(a, c, j);
          M(inv, i, j) -= f * M(inv, c, j);
        }
      }
  }
  Mat beta_full, bt, s01b, bts11, bsb, bsb_inv, alpha;
  DATAMUNGE_TRY(mul(p, b, inv, &beta_full));
  DATAMUNGE_TRY(mul(p, s01, beta_full, &s01b));
  DATAMUNGE_TRY(tr(p, beta_full, &bt));
  DATAMUNGE_TRY(mul(p, bt, s11, &bts11));
  DATAMUNGE_TRY(mul(p, bts11, beta_full, &bsb));
  DATAMUNGE_TRY(spd_power(p, bsb, -1, NULL, &bsb_inv));
  DATAMUNGE_TRY(mul(p, s01b, bsb_inv, &alpha));
  Mat beta, beta_det;
  DATAMUNGE_TRY(mnew(p, K, r, &beta));
  DATAMUNGE_TRY(mnew(p, din, r, &beta_det));
  for (size_t i = 0; i < m1; ++i)
    for (size_t j = 0; j < r; ++j) {
      if (i < K)
        M(beta, i, j) = M(beta_full, i, j);
      else
        M(beta_det, i - K, j) = M(beta_full, i, j);
    }
  /* Short-run and outside deterministic coefficients given beta: regress dy - alpha beta' y1 on dx. */
  Mat ecm, alphat, ea, target;
  DATAMUNGE_TRY(mul(p, y1, beta_full, &ecm)); /* T by r */
  DATAMUNGE_TRY(mnew(p, T, K, &target));
  memcpy(target.a, dy.a, T * K * sizeof(double));
  DATAMUNGE_TRY(tr(p, alpha, &alphat));
  DATAMUNGE_TRY(mul(p, ecm, alphat, &ea));
  for (size_t t = 0; t < T; ++t)
    for (size_t j = 0; j < K; ++j) M(target, t, j) -= M(ea, t, j);
  Mat shortrun;
  DATAMUNGE_TRY(mnew(p, K, mx, &shortrun));
  if (mx > 0) {
    Mat dxt, dxx, dxx_inv, dxtarget, prod;
    DATAMUNGE_TRY(tr(p, dxm, &dxt));
    DATAMUNGE_TRY(mul(p, dxt, dxm, &dxx));
    DATAMUNGE_TRY(spd_power(p, dxx, -1, NULL, &dxx_inv));
    DATAMUNGE_TRY(mul(p, dxt, target, &dxtarget));
    DATAMUNGE_TRY(mul(p, dxx_inv, dxtarget, &prod));
    DATAMUNGE_TRY(tr(p, prod, &shortrun));
  }
  Mat gamma, det, residuals;
  DATAMUNGE_TRY(mnew(p, K, K * k, &gamma));
  DATAMUNGE_TRY(mnew(p, K, dout, &det));
  for (size_t i = 0; i < K; ++i)
    for (size_t c = 0; c < mx; ++c) {
      if (c < K * k)
        M(gamma, i, c) = M(shortrun, i, c);
      else
        M(det, i, c - K * k) = M(shortrun, i, c);
    }
  DATAMUNGE_TRY(mnew(p, T, K, &residuals));
  memcpy(residuals.a, target.a, T * K * sizeof(double));
  if (mx > 0) {
    Mat srt, fit;
    DATAMUNGE_TRY(tr(p, shortrun, &srt));
    DATAMUNGE_TRY(mul(p, dxm, srt, &fit));
    for (size_t t = 0; t < T; ++t)
      for (size_t j = 0; j < K; ++j) M(residuals, t, j) -= M(fit, t, j);
  }
  Mat rest_t, sigma;
  DATAMUNGE_TRY(tr(p, residuals, &rest_t));
  DATAMUNGE_TRY(mul(p, rest_t, residuals, &sigma));
  for (size_t i = 0; i < K; ++i)
    for (size_t j = 0; j < K; ++j) M(sigma, i, j) /= Td;
  double logdet00 = 0;
  {
    Mat unused;
    DATAMUNGE_TRY(spd_power(p, s00, -1, &logdet00, &unused));
  }
  double sum = 0;
  for (size_t i = 0; i < r; ++i) sum += log1p(-values[i]);
  const double Kd = (double)K;
  const double pi = 3.141592653589793238462643383279502884;
  const double log_likelihood = -.5 * Kd * Td * log(2 * pi) - .5 * Td * (logdet00 + sum) - .5 * Kd * Td;

  /* Standard errors of alpha, gamma and outside terms given beta: Omega = W'W, W = [y1 beta, dx]. */
  Mat w, wt, ww, omega_inv;
  DATAMUNGE_TRY(mnew(p, T, r + mx, &w));
  for (size_t t = 0; t < T; ++t) {
    for (size_t j = 0; j < r; ++j) M(w, t, j) = M(ecm, t, j);
    for (size_t c = 0; c < mx; ++c) M(w, t, r + c) = M(dxm, t, c);
  }
  DATAMUNGE_TRY(tr(p, w, &wt));
  DATAMUNGE_TRY(mul(p, wt, w, &ww));
  DATAMUNGE_TRY(spd_power(p, ww, -1, NULL, &omega_inv));
  Mat alpha_se, gamma_se, det_se;
  DATAMUNGE_TRY(mnew(p, K, r, &alpha_se));
  DATAMUNGE_TRY(mnew(p, K, K * k, &gamma_se));
  DATAMUNGE_TRY(mnew(p, K, dout, &det_se));
  for (size_t i = 0; i < K; ++i) {
    for (size_t j = 0; j < r; ++j) M(alpha_se, i, j) = sqrt(M(omega_inv, j, j) * M(sigma, i, i));
    for (size_t c = 0; c < mx; ++c) {
      const double se = sqrt(M(omega_inv, r + c, r + c) * M(sigma, i, i));
      if (c < K * k)
        M(gamma_se, i, c) = se;
      else
        M(det_se, i, c - K * k) = se;
    }
  }
  /* Beta: Cov(vec beta_2') = (R12 R12')^{-1} (x) (alpha' Sigma^{-1} alpha)^{-1}, R12 = rows r.. of R1. */
  Mat beta_se, beta_det_se;
  DATAMUNGE_TRY(mnew(p, K, r, &beta_se));
  DATAMUNGE_TRY(mnew(p, din, r, &beta_det_se));
  {
    const size_t rest = m1 - r;
    Mat r12, r12t, rr, ai, sigma_inv, ats, atsa, bb;
    DATAMUNGE_TRY(mnew(p, T, rest, &r12));
    for (size_t t = 0; t < T; ++t)
      for (size_t i = 0; i < rest; ++i) M(r12, t, i) = M(r1, t, r + i);
    DATAMUNGE_TRY(tr(p, r12, &r12t));
    DATAMUNGE_TRY(mul(p, r12t, r12, &rr));
    DATAMUNGE_TRY(spd_power(p, rr, -1, NULL, &ai));
    DATAMUNGE_TRY(spd_power(p, sigma, -1, NULL, &sigma_inv));
    DATAMUNGE_TRY(mul(p, alphat, sigma_inv, &ats));
    DATAMUNGE_TRY(mul(p, ats, alpha, &atsa));
    DATAMUNGE_TRY(spd_power(p, atsa, -1, NULL, &bb));
    for (size_t i = 0; i < rest; ++i)
      for (size_t j = 0; j < r; ++j) {
        const double se = sqrt(M(ai, i, i) * M(bb, j, j));
        const size_t row = r + i;
        if (row < K)
          M(beta_se, row, j) = se;
        else
          M(beta_det_se, row - K, j) = se;
      }
  }
  /* Levels-VAR representation for forecasting. */
  Mat betat, pim, var;
  DATAMUNGE_TRY(tr(p, beta, &betat));
  DATAMUNGE_TRY(mul(p, alpha, betat, &pim));
  if (K && pp > SIZE_MAX / (K * K)) return no_memory();
  DATAMUNGE_TRY(mnew(p, pp * K, K, &var));
  for (size_t l = 0; l < pp; ++l)
    for (size_t i = 0; i < K; ++i)
      for (size_t j = 0; j < K; ++j) {
        double v;
        if (l == 0)
          v = (i == j ? 1.0 : 0.0) + M(pim, i, j) + (k > 0 ? M(gamma, i, j) : 0.0);
        else if (l < k)
          v = M(gamma, i, l * K + j) - M(gamma, i, (l - 1) * K + j);
        else
          v = -M(gamma, i, (l - 1) * K + j);
        M(var, l * K + i, j) = v;
      }

  datamunge_stats_VecmModel m;
  memset(&m, 0, sizeof m);
  m.rank = r;
  m.lagged_differences = k;
  m.variables = K;
  m.observations = T;
  m.constant = options.constant;
  m.trend = options.trend;
  m.deterministic_inside = din;
  m.deterministic_outside = dout;
  m.log_likelihood = log_likelihood;
  m.alpha = export_copy(alpha.a, K * r);
  m.beta = export_copy(beta.a, K * r);
  m.beta_deterministic = export_copy(beta_det.a, din * r);
  m.gamma = export_copy(gamma.a, K * K * k);
  m.deterministic = export_copy(det.a, K * dout);
  m.alpha_standard_errors = export_copy(alpha_se.a, K * r);
  m.beta_standard_errors = export_copy(beta_se.a, K * r);
  m.beta_deterministic_standard_errors = export_copy(beta_det_se.a, din * r);
  m.gamma_standard_errors = export_copy(gamma_se.a, K * K * k);
  m.deterministic_standard_errors = export_copy(det_se.a, K * dout);
  m.sigma = export_copy(sigma.a, K * K);
  m.residuals = export_copy(residuals.a, T * K);
  m.eigenvalues = export_copy(values, K);
  m.var_coefficients = export_copy(var.a, pp * K * K);
  m.history = export_copy(NULL, pp * K);
  if (!m.alpha || !m.beta || !m.beta_deterministic || !m.gamma || !m.deterministic || !m.alpha_standard_errors ||
      !m.beta_standard_errors || !m.beta_deterministic_standard_errors || !m.gamma_standard_errors ||
      !m.deterministic_standard_errors || !m.sigma || !m.residuals || !m.eigenvalues || !m.var_coefficients ||
      !m.history) {
    datamunge_stats_VecmModel_clear(&m);
    return no_memory();
  }
  for (size_t l = 0; l < pp; ++l)
    for (size_t j = 0; j < K; ++j) m.history[l * K + j] = M(y, n - pp + l, j);
  *out = m;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_fit_vecm(datamunge_cmat_f64 y, datamunge_stats_VecmOptions options,
                                          datamunge_stats_VecmModel* out) {
  memset(out, 0, sizeof *out);
  Pool p = {NULL, 0, 0};
  const datamunge_status st = vecm(&p, y, options, out);
  pool_release(&p);
  return st;
}

/* Whether a view covers at least rows x cols. */
static int covers(datamunge_cmat_f64 m, size_t rows, size_t cols) {
  return rows == 0 || cols == 0 || (m.data && m.rows >= rows && m.cols >= cols);
}

datamunge_status datamunge_stats_forecast_vecm(const datamunge_stats_VecmForecastModel* model, size_t horizon,
                                               datamunge_mat_f64 out) {
  if (horizon == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_vecm: horizon must be positive");
  const size_t K = model->variables, p = model->lagged_differences + 1, T = model->observations;
  if (out.rows != horizon || out.cols != K)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "forecast_vecm: output must be horizon by K");
  const int co = model->constant == DATAMUNGE_STATS_VECM_TERM_OUTSIDE, lo = model->trend == DATAMUNGE_STATS_VECM_TERM_OUTSIDE;
  const int ci = model->constant == DATAMUNGE_STATS_VECM_TERM_INSIDE, li = model->trend == DATAMUNGE_STATS_VECM_TERM_INSIDE;
  if (K > 0) {
    int ok = covers(model->deterministic, K, (size_t)(co + lo)) && covers(model->history, p, K) &&
             (model->rank == 0 || (covers(model->alpha, K, model->rank) &&
                                   covers(model->beta_deterministic, (size_t)(ci + li), model->rank))) &&
             (p == 0 || model->var_coefficients != NULL);
    for (size_t l = 0; ok && l < p; ++l) ok = covers(model->var_coefficients[l], K, K);
    if (!ok)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "forecast_vecm: model matrices are smaller than its dimensions");
  }
  for (size_t h = 0; h < horizon; ++h)
    for (size_t i = 0; i < K; ++i) {
      double next = 0.0;
      size_t c = 0, d = 0;
      if (co) next += AT(model->deterministic, i, c++);
      if (lo) next += AT(model->deterministic, i, c) * (double)(T + p + 1 + h);
      for (size_t q = 0; q < model->rank; ++q) {
        double restricted = 0;
        d = 0;
        if (ci) restricted += AT(model->beta_deterministic, d++, q);
        if (li) restricted += AT(model->beta_deterministic, d, q) * (double)(T + p + h);
        next += AT(model->alpha, i, q) * restricted;
      }
      /* The path is the history rows followed by the forecasts; row p + h is being produced. */
      for (size_t l = 1; l <= p; ++l)
        for (size_t j = 0; j < K; ++j) {
          const size_t row = p + h - l;
          const double prev = row < p ? AT(model->history, row, j) : AT(out, row - p, j);
          next += AT(model->var_coefficients[l - 1], i, j) * prev;
        }
      AT(out, h, i) = next;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_VecmModel_forecast(const datamunge_stats_VecmModel* model, size_t horizon,
                                                    datamunge_mat_f64 out) {
  const size_t K = model->variables, r = model->rank, p = model->lagged_differences + 1;
  datamunge_cmat_f64* views = (datamunge_cmat_f64*)datamunge_calloc(p, sizeof *views);
  if (!views) return no_memory();
  for (size_t l = 0; l < p; ++l)
    views[l] = datamunge_cmat_f64_of(model->var_coefficients ? model->var_coefficients + l * K * K : NULL, K, K);
  datamunge_stats_VecmForecastModel f;
  f.variables = K;
  f.rank = r;
  f.lagged_differences = model->lagged_differences;
  f.observations = model->observations;
  f.constant = model->constant;
  f.trend = model->trend;
  f.alpha = datamunge_cmat_f64_of(model->alpha, K, r);
  f.beta_deterministic = datamunge_cmat_f64_of(model->beta_deterministic, model->deterministic_inside, r);
  f.deterministic = datamunge_cmat_f64_of(model->deterministic, K, model->deterministic_outside);
  f.history = datamunge_cmat_f64_of(model->history, p, K);
  f.var_coefficients = views;
  const datamunge_status st = datamunge_stats_forecast_vecm(&f, horizon, out);
  datamunge_free(views);
  return st;
}
