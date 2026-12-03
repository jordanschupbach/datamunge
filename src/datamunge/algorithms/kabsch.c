/** @file kabsch.c
 *  @brief Kabsch superposition via Horn's quaternion key matrix and a Jacobi eigensolver. */
#include <datamunge/algorithms/kabsch.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <string.h>

static long double maxl_(long double a, long double b) { return a < b ? b : a; }

static datamunge_status output(long double x, double* out) {
  if (!isfinite(x) || fabsl(x) > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Kabsch finite output overflow");
  *out = (double)x;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_KabschAnalysis_clear(datamunge_algorithms_KabschAnalysis* a) {
  if (!a) return;
  datamunge_free(a->aligned);
  datamunge_free(a->residual_norms);
  memset(a, 0, sizeof *a);
}

static datamunge_status run(const double* source, size_t n, const double* target, size_t nt, int capture, size_t cap,
                            datamunge_algorithms_KabschAnalysis* a) {
  if (!n || nt != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch requires equal nonempty sets");
  a->source_scale = 1;
  a->target_scale = 1;
  for (size_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) {
      const double s = source[3 * i + d], t = target[3 * i + d];
      if (!isfinite(s) || !isfinite(t))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Kabsch nonfinite coordinate");
      a->source_scale = maxl_(a->source_scale, fabsl((long double)s));
      a->target_scale = maxl_(a->target_scale, fabsl((long double)t));
    }
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Kabsch complete pair ceiling");
  if (capture) {
    a->n = n;
    a->aligned = (double*)datamunge_calloc(3 * n, sizeof(double));
    a->residual_norms = (long double*)datamunge_calloc(n, sizeof(long double));
    if (!a->aligned || !a->residual_norms) return datamunge_error(DATAMUNGE_NO_MEMORY, "Kabsch: out of memory");
  }
  const long double nl = (long double)n;
  long double cs[3] = {0, 0, 0}, ct[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i)
    for (int d = 0; d < 3; ++d) {
      cs[d] += ((long double)source[3 * i + d] / a->source_scale) / nl;
      ct[d] += ((long double)target[3 * i + d] / a->target_scale) / nl;
    }
  for (int d = 0; d < 3; ++d) {
    a->source_centroid[d] = cs[d] * a->source_scale;
    a->target_centroid[d] = ct[d] * a->target_scale;
  }
  for (size_t i = 0; i < n; ++i)
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c)
        a->covariance[r][c] += (((long double)source[3 * i + r] / a->source_scale - cs[r]) *
                                ((long double)target[3 * i + c] / a->target_scale - ct[c])) /
                               nl;
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      const long double x = a->covariance[r][c];
      if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "Kabsch covariance overflow");
      a->covariance_scale = maxl_(a->covariance_scale, fabsl(x));
    }
  long double h[3][3];
  memcpy(h, a->covariance, sizeof h);
  if (a->covariance_scale != 0)
    for (int r = 0; r < 3; ++r)
      for (int c = 0; c < 3; ++c) h[r][c] /= a->covariance_scale;
  const long double xx = h[0][0], xy = h[0][1], xz = h[0][2], yx = h[1][0], yy = h[1][1], yz = h[1][2], zx = h[2][0],
                    zy = h[2][1], zz = h[2][2];
  const long double key[4][4] = {{xx + yy + zz, yz - zy, zx - xz, xy - yx},
                                 {yz - zy, xx - yy - zz, xy + yx, zx + xz},
                                 {zx - xz, xy + yx, -xx + yy - zz, yz + zy},
                                 {xy - yx, zx + xz, yz + zy, -xx - yy + zz}};
  memcpy(a->key_matrix, key, sizeof key);
  long double values[4], vectors[16];
  DATAMUNGE_TRY(datamunge_linalg_jacobi_eigen_ld(datamunge_cmat_ld_of(&key[0][0], 4, 4), 1e-15L, 100, values,
                                                 datamunge_mat_ld_of(vectors, 4, 4)));
  long double norm = 0;
  for (int i = 0; i < 4; ++i) {
    a->eigenvalues[i] = values[i];
    if (!isfinite(a->eigenvalues[i])) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Kabsch nonfinite eigenvalue");
    a->quaternion[i] = vectors[i * 4];
    norm = hypotl(norm, a->quaternion[i]);
  }
  if (!isfinite(norm) || norm == 0) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Kabsch invalid quaternion");
  for (int i = 0; i < 4; ++i) a->quaternion[i] /= norm;
  for (int r = 0; r < 4; ++r) {
    long double e = -a->eigenvalues[0] * a->quaternion[r];
    for (int c = 0; c < 4; ++c) e += key[r][c] * a->quaternion[c];
    a->eigen_residual = hypotl(a->eigen_residual, e);
  }
  a->eigen_gap = a->eigenvalues[0] - a->eigenvalues[1];
  if (!isfinite(a->eigen_residual) || a->eigen_residual > 1e-11L)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "Kabsch eigensolver residual");
  const long double w = a->quaternion[0], x = a->quaternion[1], y = a->quaternion[2], z = a->quaternion[3];
  const long double rotation[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)},
                                      {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)},
                                      {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
  datamunge_algorithms_KabschResult* res = &a->result;
  for (int r = 0; r < 3; ++r) {
    long double translation = a->target_centroid[r];
    for (int c = 0; c < 3; ++c) {
      DATAMUNGE_TRY(output(rotation[r][c], &res->rotation[r][c]));
      translation -= (long double)res->rotation[r][c] * a->source_centroid[c];
    }
    DATAMUNGE_TRY(output(translation, &res->translation[r]));
  }
  long double rms = 0;
  for (size_t i = 0; i < n; ++i) {
    double aligned[3];
    long double residual = 0;
    for (int r = 0; r < 3; ++r) {
      long double value = res->translation[r];
      for (int c = 0; c < 3; ++c) value += (long double)res->rotation[r][c] * source[3 * i + c];
      DATAMUNGE_TRY(output(value, &aligned[r]));
      residual = hypotl(residual, value - target[3 * i + r]);
    }
    const long double weight = (long double)i / (long double)(i + 1);
    rms = hypotl(rms * sqrtl(weight), residual / sqrtl((long double)(i + 1)));
    if (capture) {
      memcpy(a->aligned + 3 * i, aligned, sizeof aligned);
      a->residual_norms[i] = residual;
    }
  }
  return output(rms, &res->rmsd);
}

datamunge_status datamunge_algorithms_kabsch(const double* source, size_t source_count, const double* target,
                                             size_t target_count, datamunge_algorithms_KabschResult* out) {
  datamunge_algorithms_KabschAnalysis a;
  memset(&a, 0, sizeof a);
  DATAMUNGE_TRY(run(source, source_count, target, target_count, 0, 0, &a));
  *out = a.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_kabsch_analyze(const double* source, size_t source_count, const double* target,
                                                     size_t target_count, size_t max_pairs,
                                                     datamunge_algorithms_KabschAnalysis* out) {
  datamunge_algorithms_KabschAnalysis a;
  memset(&a, 0, sizeof a);
  const datamunge_status s = run(source, source_count, target, target_count, 1, max_pairs, &a);
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_KabschAnalysis_clear(&a);
    return s;
  }
  *out = a;
  return DATAMUNGE_OK;
}
