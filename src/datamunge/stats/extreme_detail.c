/** @file extreme_detail.c
 *  @brief Central-difference derivatives and damped Newton for the extreme-value fitters (private). */
#include "extreme_detail.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "extreme value fit: out of memory");
}

static double max1abs(double x) {
  const double a = fabs(x);
  return 1.0 < a ? a : 1.0;
}

static datamunge_status eval(const datamunge_stats_ExtremeObjective* f, const double* p, size_t k, double* v) {
  return f->evaluate(f->user, p, k, v);
}

datamunge_status datamunge_stats_extreme_derivatives(const datamunge_stats_ExtremeObjective* f, const double* p,
                                                     size_t k, double* g, double* h) {
  for (size_t i = 0; i < k; ++i) g[i] = 0.0;
  for (size_t i = 0; i < k * k; ++i) h[i] = 0.0;
  const size_t bytes = (k ? k : 1) * sizeof(double);
  double* step = (double*)datamunge_alloc(bytes);
  double* x = (double*)datamunge_alloc(bytes);
  datamunge_status st = DATAMUNGE_OK;
  if (!step || !x) {
    st = no_memory();
    goto done;
  }
  double f0;
  if ((st = eval(f, p, k, &f0)) != DATAMUNGE_OK) goto done;
  for (size_t i = 0; i < k; ++i) step[i] = 1e-4 * max1abs(p[i]);
  for (size_t i = 0; i < k; ++i) {
    double fa, fb;
    memcpy(x, p, k * sizeof *x);
    x[i] += step[i];
    if ((st = eval(f, x, k, &fa)) != DATAMUNGE_OK) goto done;
    memcpy(x, p, k * sizeof *x);
    x[i] -= step[i];
    if ((st = eval(f, x, k, &fb)) != DATAMUNGE_OK) goto done;
    g[i] = (fa - fb) / (2 * step[i]);
    h[i * k + i] = (fa - 2 * f0 + fb) / (step[i] * step[i]);
    for (size_t j = 0; j < i; ++j) {
      double fpp, fpm, fmp, fmm;
      memcpy(x, p, k * sizeof *x);
      x[i] += step[i], x[j] += step[j];
      if ((st = eval(f, x, k, &fpp)) != DATAMUNGE_OK) goto done;
      memcpy(x, p, k * sizeof *x);
      x[i] += step[i], x[j] -= step[j];
      if ((st = eval(f, x, k, &fpm)) != DATAMUNGE_OK) goto done;
      memcpy(x, p, k * sizeof *x);
      x[i] -= step[i], x[j] += step[j];
      if ((st = eval(f, x, k, &fmp)) != DATAMUNGE_OK) goto done;
      memcpy(x, p, k * sizeof *x);
      x[i] -= step[i], x[j] -= step[j];
      if ((st = eval(f, x, k, &fmm)) != DATAMUNGE_OK) goto done;
      h[i * k + j] = h[j * k + i] = (fpp - fpm - fmp + fmm) / (4 * step[i] * step[j]);
    }
  }
  /* Refine the gradient with a smaller step (the Hessian only steers Newton). */
  for (size_t i = 0; i < k; ++i) {
    const double e = 1e-6 * max1abs(p[i]);
    double fa, fb;
    memcpy(x, p, k * sizeof *x);
    x[i] += e;
    if ((st = eval(f, x, k, &fa)) != DATAMUNGE_OK) goto done;
    memcpy(x, p, k * sizeof *x);
    x[i] -= e;
    if ((st = eval(f, x, k, &fb)) != DATAMUNGE_OK) goto done;
    if (isfinite(fa) && isfinite(fb)) g[i] = (fa - fb) / (2 * e);
  }
done:
  datamunge_free(step);
  datamunge_free(x);
  return st;
}

datamunge_status datamunge_stats_extreme_newton(const datamunge_stats_ExtremeObjective* f, double* p, size_t k,
                                                size_t max_it, double tol, size_t* it, int* converged) {
  *converged = 0;
  double fp;
  datamunge_status st = eval(f, p, k, &fp);
  if (st != DATAMUNGE_OK) return st;
  if (!isfinite(fp)) return DATAMUNGE_OK;
  const size_t kk = (k * k) != 0 ? k * k : 1;
  double* g = (double*)datamunge_alloc((k ? k : 1) * sizeof(double));
  double* h = (double*)datamunge_alloc(kk * sizeof(double));
  double* neg = (double*)datamunge_alloc(kk * sizeof(double));
  double* L = (double*)datamunge_alloc(kk * sizeof(double));
  double* step = (double*)datamunge_alloc((k ? k : 1) * sizeof(double));
  double* trial = (double*)datamunge_alloc((k ? k : 1) * sizeof(double));
  if (!g || !h || !neg || !L || !step || !trial) {
    st = no_memory();
    goto done;
  }
  for (*it = 0; *it < max_it; ++*it) {
    if ((st = datamunge_stats_extreme_derivatives(f, p, k, g, h)) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < k; ++i)
      for (size_t j = 0; j < k; ++j) neg[i * k + j] = -h[i * k + j];
    for (size_t i = 0; i < k * k; ++i) L[i] = 0.0;
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(neg, k, k), datamunge_mat_f64_of(L, k, k), &ok)) !=
        DATAMUNGE_OK)
      goto done;
    if (ok) {
      if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, k, k), ok,
                                                                 datamunge_cvec_f64_of(g, k),
                                                                 datamunge_vec_f64_of(step, k))) != DATAMUNGE_OK)
        goto done;
    } else {
      memcpy(step, g, k * sizeof *step); /* not concave here: gradient ascent with halving */
    }
    double size = 0;
    for (size_t i = 0; i < k; ++i) {
      const double r = fabs(step[i]) / max1abs(p[i]);
      size = size < r ? r : size;
    }
    if (ok && size < tol) {
      *converged = 1;
      goto done;
    }
    double t = 1;
    int moved = 0;
    for (int halve = 0; halve < 60; ++halve, t /= 2) {
      for (size_t i = 0; i < k; ++i) trial[i] = p[i] + t * step[i];
      double ft;
      if ((st = eval(f, trial, k, &ft)) != DATAMUNGE_OK) goto done;
      if (isfinite(ft) && ft >= fp) {
        moved = ft > fp || t * size < tol;
        memcpy(p, trial, k * sizeof *p);
        fp = ft;
        break;
      }
    }
    if (!moved) {
      *converged = ok && size < 1e3 * tol;
      goto done;
    }
  }
done:
  datamunge_free(g);
  datamunge_free(h);
  datamunge_free(neg);
  datamunge_free(L);
  datamunge_free(step);
  datamunge_free(trial);
  return st;
}
