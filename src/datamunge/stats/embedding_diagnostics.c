/** @file embedding_diagnostics.c
 *  @brief Swiss-roll fixture and embedding diagnostics behind datamunge/stats/embedding_diagnostics.h. */
#include <datamunge/random/random.h>
#include <datamunge/stats/embedding_diagnostics.h>
#include <math.h>
#include <string.h>

#define PI_D 3.141592653589793238462643383279502884

datamunge_status datamunge_stats_embedding_swiss_roll(size_t n, uint64_t seed, double* x, double* y, double* z,
                                                      double* t, double* h) {
  if (!n || n > 2000) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss roll: n");
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&rng);
  for (size_t i = 0; i < n; ++i) {
    double u1 = 0, u2 = 0;
    DATAMUNGE_TRY(datamunge_random_uniform01(&src, &u1));
    t[i] = 1.5 * PI_D * (1 + 2 * u1);
    DATAMUNGE_TRY(datamunge_random_uniform01(&src, &u2));
    h[i] = 21 * u2;
    x[i] = t[i] * cos(t[i]);
    y[i] = h[i];
    z[i] = t[i] * sin(t[i]);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_embedding_group_distances(datamunge_cmat_f64 yv, const datamunge_text* labels,
                                                           size_t nlabels, double out[4]) {
  if (yv.rows != nlabels) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "embedding labels shape");
  if (yv.rows > 2000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "embedding diagnostics row cap");
#define Y(i, c) yv.data[(ptrdiff_t)(i) * yv.row_stride + (ptrdiff_t)(c) * yv.col_stride]
  for (size_t i = 0; i < yv.rows; ++i)
    for (size_t c = 0; c < yv.cols; ++c)
      if (!isfinite(Y(i, c))) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite coordinates");
  double sums[2] = {0, 0};
  size_t counts[2] = {0, 0};
  for (size_t i = 0; i < yv.rows; ++i)
    for (size_t j = i + 1; j < yv.rows; ++j) {
      double d = 0;
      for (size_t c = 0; c < yv.cols; ++c) d = hypot(d, Y(i, c) - Y(j, c));
      const int same = labels[i].size == labels[j].size &&
                       (labels[i].size == 0 || memcmp(labels[i].data, labels[j].data, labels[i].size) == 0);
      const int k = same ? 0 : 1;
      sums[k] += d;
      ++counts[k];
    }
#undef Y
  out[0] = counts[0] ? sums[0] / (double)counts[0] : NAN;
  out[1] = counts[1] ? sums[1] / (double)counts[1] : NAN;
  out[2] = (double)counts[0];
  out[3] = (double)counts[1];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_embedding_abs_correlation(const double* a, size_t na, const double* b, size_t nb,
                                                           double* out) {
  if (na != nb) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "correlation shape");
  long double ma = 0, mb = 0;
  for (size_t i = 0; i < na; ++i) {
    if (!isfinite(a[i]) || !isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite correlation");
    ma += a[i];
    mb += b[i];
  }
  if (na < 2) {
    *out = NAN;
    return DATAMUNGE_OK;
  }
  ma /= (long double)na;
  mb /= (long double)na;
  long double aa = 0, bb = 0, ab = 0;
  for (size_t i = 0; i < na; ++i) {
    const long double x = a[i] - ma, y = b[i] - mb;
    aa += x * x;
    bb += y * y;
    ab += x * y;
  }
  *out = aa == 0 || bb == 0 ? NAN : (double)(fabsl(ab) / sqrtl(aa * bb));
  return DATAMUNGE_OK;
}
