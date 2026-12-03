/** @file lowess.c
 *  @brief R's `lowess()` smoother, following the algorithm of R's clowess. */
#include <datamunge/stats/lowess.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <string.h>

/* One local fit at xs over points nleft..nright (inclusive): R's `lowest`.
   Returns whether any point had positive weight; the fitted value goes to *ys. */
static int lowest(const double* x, const double* y, size_t n, double xs, double* ys, size_t nleft, size_t nright,
                  double* w, int use_rw, const double* rw) {
  const double range = x[n - 1] - x[0];
  const double d1 = xs - x[nleft], d2 = x[nright] - xs;
  const double h = d1 < d2 ? d2 : d1;
  const double h9 = 0.999 * h, h1 = 0.001 * h;
  double a = 0.0;
  size_t j = nleft;
  while (j < n) {
    w[j] = 0.0;
    const double r = fabs(x[j] - xs);
    if (r <= h9) {
      w[j] = r <= h1 ? 1.0 : pow(1.0 - pow(r / h, 3), 3);
      if (use_rw) w[j] *= rw[j];
      a += w[j];
    } else if (x[j] > xs) {
      break;
    }
    ++j;
  }
  const size_t nrt = j - 1;
  if (a <= 0.0) return 0;
  for (j = nleft; j <= nrt; ++j) w[j] /= a;
  if (h > 0.0) {
    a = 0.0;
    for (j = nleft; j <= nrt; ++j) a += w[j] * x[j];
    double b = xs - a, c = 0.0;
    for (j = nleft; j <= nrt; ++j) c += w[j] * (x[j] - a) * (x[j] - a);
    if (sqrt(c) > 0.001 * range) {
      b /= c;
      for (j = nleft; j <= nrt; ++j) w[j] *= b * (x[j] - a) + 1.0;
    }
  }
  *ys = 0.0;
  for (j = nleft; j <= nrt; ++j) *ys += w[j] * y[j];
  return 1;
}

/* Stable merge sort of indices by x[index]. */
static void merge_sort_index(size_t* a, size_t* tmp, size_t n, const double* x) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort_index(a, tmp, h, x);
  merge_sort_index(a + h, tmp, n - h, x);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = x[a[j]] < x[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/* Rearranges v so that v[k] holds the k-th smallest value (quickselect, median of three). */
static void select_kth(double* v, size_t n, size_t k) {
  size_t lo = 0, hi = n - 1;
  while (hi > lo) {
    const size_t mid = lo + (hi - lo) / 2;
    const double a = v[lo], b = v[mid], c = v[hi];
    const double pivot = a < b ? (b < c ? b : (a < c ? c : a)) : (a < c ? a : (b < c ? c : b));
    size_t i = lo, j = hi;
    while (i <= j) {
      while (v[i] < pivot) ++i;
      while (pivot < v[j]) --j;
      if (i <= j) {
        const double t = v[i];
        v[i] = v[j];
        v[j] = t;
        ++i;
        if (j == 0) break;
        --j;
      }
    }
    if (k <= j)
      hi = j;
    else if (k >= i)
      lo = i;
    else
      return;
  }
}

datamunge_status datamunge_stats_lowess(const double* x_in, const double* y_in, size_t n, double f, int iter,
                                        double delta, double* x, double* ys) {
  if (!(f > 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lowess: f must be positive");
  if (n == 0) return DATAMUNGE_OK;
  size_t* order = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  double* buf = (double*)datamunge_alloc(4 * n * sizeof(double));
  if (!order || !buf) {
    datamunge_free(order);
    datamunge_free(buf);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  double *y = buf, *rw = buf + n, *res = buf + 2 * n, *sorted = buf + 3 * n;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort_index(order, order + n, n, x_in);
  for (size_t i = 0; i < n; ++i) {
    x[i] = x_in[order[i]];
    y[i] = y_in[order[i]];
    ys[i] = 0.0;
  }
  if (n < 2) {
    ys[0] = y[0];
    datamunge_free(order);
    datamunge_free(buf);
    return DATAMUNGE_OK;
  }
  if (delta < 0) delta = 0.01 * (x[n - 1] - x[0]);
  for (size_t k = 0; k < n; ++k) {
    rw[k] = 1.0;
    res[k] = 0.0;
  }
  size_t ns = (size_t)(f * (double)n + 1e-7);
  if (n < ns) ns = n;
  if (ns < 2) ns = 2;

  for (int it = 1; it <= iter + 1; ++it) {
    size_t nleft = 0, nright = ns - 1, last = 0, i = 0;
    int first = 1; /* R's last = 0 means "none fitted yet" in 1-based indexing */
    for (;;) {
      if (nright < n - 1) {
        const double d1 = x[i] - x[nleft], d2 = x[nright + 1] - x[i];
        if (d1 > d2) {
          ++nleft, ++nright;
          continue;
        }
      }
      if (!lowest(x, y, n, x[i], &ys[i], nleft, nright, res, it > 1, rw)) ys[i] = y[i];
      if (!first && last + 1 < i) {
        const double denom = x[i] - x[last];
        for (size_t j = last + 1; j < i; ++j) {
          const double alpha = (x[j] - x[last]) / denom;
          ys[j] = alpha * ys[i] + (1.0 - alpha) * ys[last];
        }
      }
      last = i;
      first = 0;
      const double cut = x[last] + delta;
      for (i = last + 1; i < n; ++i) {
        if (x[i] > cut) break;
        if (x[i] == x[last]) {
          ys[i] = ys[last];
          last = i;
        }
      }
      i = last + 1 < i - 1 ? i - 1 : last + 1;
      if (last >= n - 1) break;
    }
    for (size_t k = 0; k < n; ++k) res[k] = y[k] - ys[k];
    double sc = 0.0;
    for (size_t k = 0; k < n; ++k) sc += fabs(res[k]);
    sc /= (double)n;
    if (it > iter) break;
    for (size_t k = 0; k < n; ++k) sorted[k] = rw[k] = fabs(res[k]);
    const size_t m1 = n / 2;
    select_kth(sorted, n, m1);
    double cmad;
    if (n % 2 == 0) {
      const double hi = sorted[m1];
      select_kth(sorted, n, m1 - 1);
      cmad = 3.0 * (hi + sorted[m1 - 1]);
    } else {
      cmad = 6.0 * sorted[m1];
    }
    if (cmad < 1e-7 * sc) break;
    const double c9 = 0.999 * cmad, c1 = 0.001 * cmad;
    for (size_t k = 0; k < n; ++k) {
      const double r = fabs(res[k]);
      rw[k] = r <= c1 ? 1.0 : r <= c9 ? pow(1.0 - (r / cmad) * (r / cmad), 2) : 0.0;
    }
  }
  datamunge_free(order);
  datamunge_free(buf);
  return DATAMUNGE_OK;
}
