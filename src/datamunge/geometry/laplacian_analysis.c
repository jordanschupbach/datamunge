/** @file laplacian_analysis.c
 *  @brief Demo curve generator and widened matched-point MSE diagnostic. */
#include <datamunge/geometry/laplacian_analysis.h>

#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

void datamunge_geometry_laplacian_demo_curve(datamunge_geometry_LaplacianCurveStudy* out) {
  enum { N = DATAMUNGE_GEOMETRY_LAPLACIAN_DEMO_VERTICES };
  memset(out, 0, sizeof *out);
  datamunge_random_MersenneTwister32 engine;
  datamunge_random_MersenneTwister32_seed(&engine, 42);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(&engine);
  for (int i = 0; i < N; ++i) {
    const double x = i, y = 8. * sin(x / 6.);
    double noise = 0.;
    if (!(i == 0 || i == N - 1)) (void)datamunge_random_uniform(&source, -3, 3, &noise); /* finite bounds: cannot fail */
    out->reference[i].x = x;
    out->reference[i].y = y;
    out->vertices[i].x = x;
    out->vertices[i].y = y + noise;
  }
  /* Path adjacency in insertion order: row k is [k - 1, k + 1] (ends have one entry). */
  size_t at = 0;
  for (int k = 0; k < N; ++k) {
    out->neighbor_offsets[k] = at;
    if (k > 0) out->neighbors[at++] = k - 1;
    if (k < N - 1) out->neighbors[at++] = k + 1;
  }
  out->neighbor_offsets[N] = at;
  out->fixed[0] = out->fixed[N - 1] = 1;
}

datamunge_status datamunge_geometry_laplacian_point_mse(const datamunge_geometry_Point2D* o, size_t n,
                                                        const datamunge_geometry_Point2D* r, size_t m,
                                                        long double* out) {
  if (!n || n != m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian point MSE shape");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(o[i].x) || !isfinite(o[i].y) || !isfinite(r[i].x) || !isfinite(r[i].y))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Laplacian point MSE finite data");
  long double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double dx = (long double)o[i].x - r[i].x, dy = (long double)o[i].y - r[i].y;
    sum += dx * dx + dy * dy;
    if (!isfinite(sum)) return datamunge_error(DATAMUNGE_OVERFLOW, "Laplacian point MSE range");
  }
  *out = sum / (long double)n;
  return DATAMUNGE_OK;
}
