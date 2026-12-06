/** @file linalg.c
 *  @brief Packed real matrix decompositions and solves, including the EISPACK real Schur kernel. */
#include "linalg_dispatch.h"
#include "linalg_lapack.h"
#include <datamunge/base/alloc.h>
#include <datamunge/nn/linalg.h>
#include <datamunge/nn/linalg_householder.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Real and imaginary components used by the Schur back substitution. */
typedef struct Pair {
  double real, imag;
} Pair;

/** @brief Take the first operand when comparison does not select the second. */
static double max_double(double a, double b) {
  return a < b ? b : a;
}

/** @brief Divide two complex numbers with scaled real arithmetic. */
static Pair divide(double xr, double xi, double yr, double yi) {
  if (fabs(yr) > fabs(yi)) {
    const double rr = yi / yr, dd = yr + rr * yi;
    return (Pair){(xr + rr * xi) / dd, (xi - rr * xr) / dd};
  }
  const double rr = yr / yi, dd = yi + rr * yr;
  return (Pair){(rr * xr + xi) / dd, (rr * xi - xr) / dd};
}

/** @brief Restore eigenvalue scale after a power-of-two input rescale. */
static void unscale(int64_t n, double* wr, double* wi, int exp) {
  if (exp)
    for (int64_t i = 0; i < n; ++i) {
      wr[i] = ldexp(wr[i], -exp);
      wi[i] = ldexp(wi[i], -exp);
    }
}

#define H(i, j) hbuf[(i) * n + (j)]
#define V(i, j) vbuf[(i) * n + (j)]

/** @brief Real Schur decomposition and optional GEEV-layout eigenvectors.
 *  The loop order follows the existing orthes/hqr2 kernel. */
static datamunge_status schur(
    const double* a,
    double*       wr,
    double*       wi,
    double*       v,
    int64_t       n,
    double*       hbuf,
    double*       vbuf,
    double*       ort) {
  // Scale by a power of two (exact) so the entries are O(1): the iteration squares them.
  double amax = 0;
  for (int64_t i = 0; i < n * n; ++i)
    amax = max_double(amax, fabs(a[i]));
  const int scale_exp = amax > 0 && isfinite(amax) ? -ilogb(amax) : 0;
  memcpy(hbuf, a, (size_t)(n * n) * sizeof *hbuf);
  if (scale_exp != 0)
    for (int64_t i = 0; i < n * n; ++i)
      hbuf[i] = ldexp(hbuf[i], scale_exp);
  double*       d   = wr;
  double*       e   = wi;
  const int64_t low = 0, high = n - 1;
  // orthes: Householder reduction to upper Hessenberg form, accumulated in V.
  for (int64_t m = low + 1; m <= high - 1; ++m) {
    double scale = 0.0;
    for (int64_t i = m; i <= high; ++i)
      scale += fabs(H(i, m - 1));
    if (scale == 0.0)
      continue;
    double h = 0.0;
    for (int64_t i = high; i >= m; --i) {
      ort[i] = H(i, m - 1) / scale;
      h += ort[i] * ort[i];
    }
    double g = sqrt(h);
    if (ort[m] > 0)
      g = -g;
    h      = h - ort[m] * g;
    ort[m] = ort[m] - g;
    for (int64_t j = m; j < n; ++j) {
      double f = 0.0;
      for (int64_t i = high; i >= m; --i)
        f += ort[i] * H(i, j);
      f /= h;
      for (int64_t i = m; i <= high; ++i)
        H(i, j) -= f * ort[i];
    }
    for (int64_t i = 0; i <= high; ++i) {
      double f = 0.0;
      for (int64_t j = high; j >= m; --j)
        f += ort[j] * H(i, j);
      f /= h;
      for (int64_t j = m; j <= high; ++j)
        H(i, j) -= f * ort[j];
    }
    ort[m]      = scale * ort[m];
    H(m, m - 1) = scale * g;
  }
  for (int64_t i = 0; i < n; ++i)
    V(i, i) = 1.0;
  for (int64_t m = high - 1; m >= low + 1; --m) {
    if (H(m, m - 1) == 0.0)
      continue;
    for (int64_t i = m + 1; i <= high; ++i)
      ort[i] = H(i, m - 1);
    for (int64_t j = m; j <= high; ++j) {
      double g = 0.0;
      for (int64_t i = m; i <= high; ++i)
        g += ort[i] * V(i, j);
      g = (g / ort[m]) / H(m, m - 1); // double division avoids possible underflow
      for (int64_t i = m; i <= high; ++i)
        V(i, j) += g * ort[i];
    }
  }
  // hqr2: shifted double QR iteration to real Schur form, then back substitution.
  const int64_t nn      = n;
  int64_t       top     = nn - 1;
  const double  eps     = ldexp(1.0, -52);
  double        exshift = 0.0, p = 0, q = 0, r = 0, s = 0, z = 0, t, w, x, y;
  double        norm = 0.0;
  for (int64_t i = 0; i < nn; ++i)
    for (int64_t j = (i > 0 ? i - 1 : 0); j < nn; ++j)
      norm += fabs(H(i, j));
  if (norm == 0.0) { // zero matrix: zero eigenvalues, identity eigenvectors
    memset(d, 0, (size_t)n * sizeof *d);
    memset(e, 0, (size_t)n * sizeof *e);
    if (v)
      for (int64_t i = 0; i < n * n; ++i)
        v[i] = i % (n + 1) == 0 ? 1.0 : 0.0;
    return DATAMUNGE_OK;
  }
  int64_t iter = 0, total = 0;
  while (top >= low) {
    int64_t l = top;
    while (l > low) {
      s = fabs(H(l - 1, l - 1)) + fabs(H(l, l));
      if (s == 0.0)
        s = norm;
      if (fabs(H(l, l - 1)) <= eps * s)
        break; // "<=": exact zeros deflate (JAMA's "<" loops on them)
      --l;
    }
    if (l == top) { // one root
      H(top, top) = H(top, top) + exshift;
      d[top]      = H(top, top);
      e[top]      = 0.0;
      --top;
      iter = 0;
    } else if (l == top - 1) { // two roots
      const int64_t m1 = top - 1;
      w                = H(top, m1) * H(m1, top);
      p                = (H(m1, m1) - H(top, top)) / 2.0;
      q                = p * p + w;
      z                = sqrt(fabs(q));
      H(top, top)      = H(top, top) + exshift;
      H(m1, m1)        = H(m1, m1) + exshift;
      x                = H(top, top);
      if (q >= 0) { // real pair
        z      = p >= 0 ? p + z : p - z;
        d[m1]  = x + z;
        d[top] = d[m1];
        if (z != 0.0)
          d[top] = x - w / z;
        e[m1]  = 0.0;
        e[top] = 0.0;
        x      = H(top, m1);
        s      = fabs(x) + fabs(z);
        p      = x / s;
        q      = z / s;
        r      = sqrt(p * p + q * q);
        p /= r;
        q /= r;
        for (int64_t j = m1; j < nn; ++j) {
          z         = H(m1, j);
          H(m1, j)  = q * z + p * H(top, j);
          H(top, j) = q * H(top, j) - p * z;
        }
        for (int64_t i = 0; i <= top; ++i) {
          z         = H(i, m1);
          H(i, m1)  = q * z + p * H(i, top);
          H(i, top) = q * H(i, top) - p * z;
        }
        for (int64_t i = low; i <= high; ++i) {
          z         = V(i, m1);
          V(i, m1)  = q * z + p * V(i, top);
          V(i, top) = q * V(i, top) - p * z;
        }
      } else { // complex pair
        d[m1]  = x + p;
        d[top] = x + p;
        e[m1]  = z;
        e[top] = -z;
      }
      top -= 2;
      iter = 0;
    } else { // no convergence yet
      x = H(top, top);
      y = 0.0;
      w = 0.0;
      if (l < top) {
        y = H(top - 1, top - 1);
        w = H(top, top - 1) * H(top - 1, top);
      }
      if (iter == 10) { // Wilkinson's original ad hoc shift
        exshift += x;
        for (int64_t i = low; i <= top; ++i)
          H(i, i) -= x;
        s = fabs(H(top, top - 1)) + fabs(H(top - 1, top - 2));
        x = y = 0.75 * s;
        w     = -0.4375 * s * s;
      }
      if (iter == 30) { // MATLAB's ad hoc shift
        s = (y - x) / 2.0;
        s = s * s + w;
        if (s > 0) {
          s = sqrt(s);
          if (y < x)
            s = -s;
          s = x - w / ((y - x) / 2.0 + s);
          for (int64_t i = low; i <= top; ++i)
            H(i, i) -= s;
          exshift += s;
          x = y = w = 0.964;
        }
      }
      ++iter;
      if (++total > 100 * (nn > 10 ? nn : 10))
        return datamunge_error(
            DATAMUNGE_RUNTIME_ERROR, "eig: QR iteration did not converge (non-finite input?)");
      // two consecutive small subdiagonal elements
      int64_t m = top - 2;
      while (m >= l) {
        z = H(m, m);
        r = x - z;
        s = y - z;
        p = (r * s - w) / H(m + 1, m) + H(m, m + 1);
        q = H(m + 1, m + 1) - z - r - s;
        r = H(m + 2, m + 1);
        s = fabs(p) + fabs(q) + fabs(r);
        p /= s;
        q /= s;
        r /= s;
        if (m == l)
          break;
        if (fabs(H(m, m - 1)) * (fabs(q) + fabs(r)) <
            eps * (fabs(p) * (fabs(H(m - 1, m - 1)) + fabs(z) + fabs(H(m + 1, m + 1)))))
          break;
        --m;
      }
      for (int64_t i = m + 2; i <= top; ++i) {
        H(i, i - 2) = 0.0;
        if (i > m + 2)
          H(i, i - 3) = 0.0;
      }
      // double QR step on rows l..top and columns m..top
      for (int64_t k = m; k <= top - 1; ++k) {
        const bool notlast = k != top - 1;
        if (k != m) {
          p = H(k, k - 1);
          q = H(k + 1, k - 1);
          r = notlast ? H(k + 2, k - 1) : 0.0;
          x = fabs(p) + fabs(q) + fabs(r);
          if (x == 0.0)
            continue;
          p /= x;
          q /= x;
          r /= x;
        }
        s = sqrt(p * p + q * q + r * r);
        if (p < 0)
          s = -s;
        if (s == 0.0)
          continue;
        if (k != m)
          H(k, k - 1) = -s * x;
        else if (l != m)
          H(k, k - 1) = -H(k, k - 1);
        p = p + s;
        x = p / s;
        y = q / s;
        z = r / s;
        q = q / p;
        r = r / p;
        for (int64_t j = k; j < nn; ++j) {
          p = H(k, j) + q * H(k + 1, j);
          if (notlast) {
            p = p + r * H(k + 2, j);
            H(k + 2, j) -= p * z;
          }
          H(k, j) -= p * x;
          H(k + 1, j) -= p * y;
        }
        for (int64_t i = 0; i <= (top < k + 3 ? top : k + 3); ++i) {
          p = x * H(i, k) + y * H(i, k + 1);
          if (notlast) {
            p = p + z * H(i, k + 2);
            H(i, k + 2) -= p * r;
          }
          H(i, k) -= p;
          H(i, k + 1) -= p * q;
        }
        for (int64_t i = low; i <= high; ++i) {
          p = x * V(i, k) + y * V(i, k + 1);
          if (notlast) {
            p = p + z * V(i, k + 2);
            V(i, k + 2) -= p * r;
          }
          V(i, k) -= p;
          V(i, k + 1) -= p * q;
        }
      }
    }
  }
  if (!v) {
    unscale(n, wr, wi, scale_exp);
    return DATAMUNGE_OK;
  }
  // Back substitution: eigenvectors of the quasi-triangular form.
  for (int64_t c = nn - 1; c >= 0; --c) {
    p = d[c];
    q = e[c];
    if (q == 0) { // real vector
      int64_t l = c;
      H(c, c)   = 1.0;
      for (int64_t i = c - 1; i >= 0; --i) {
        w = H(i, i) - p;
        r = 0.0;
        for (int64_t j = l; j <= c; ++j)
          r += H(i, j) * H(j, c);
        if (e[i] < 0.0) {
          z = w;
          s = r;
        } else {
          l = i;
          if (e[i] == 0.0) {
            H(i, c) = w != 0.0 ? -r / w : -r / (eps * norm);
          } else { // real 2x2 equations
            x           = H(i, i + 1);
            y           = H(i + 1, i);
            q           = (d[i] - p) * (d[i] - p) + e[i] * e[i];
            t           = (x * s - z * r) / q;
            H(i, c)     = t;
            H(i + 1, c) = fabs(x) > fabs(z) ? (-r - w * t) / x : (-s - y * t) / z;
          }
          t = fabs(H(i, c));
          if ((eps * t) * t > 1)
            for (int64_t j = i; j <= c; ++j)
              H(j, c) /= t;
        }
      }
    } else if (q < 0) { // complex vector (columns c-1, c)
      int64_t l = c - 1;
      if (fabs(H(c, c - 1)) > fabs(H(c - 1, c))) {
        H(c - 1, c - 1) = q / H(c, c - 1);
        H(c - 1, c)     = -(H(c, c) - p) / H(c, c - 1);
      } else {
        const Pair cd   = divide(0.0, -H(c - 1, c), H(c - 1, c - 1) - p, q);
        H(c - 1, c - 1) = cd.real;
        H(c - 1, c)     = cd.imag;
      }
      H(c, c - 1) = 0.0;
      H(c, c)     = 1.0;
      for (int64_t i = c - 2; i >= 0; --i) {
        double ra = 0.0, sa = 0.0;
        for (int64_t j = l; j <= c; ++j) {
          ra += H(i, j) * H(j, c - 1);
          sa += H(i, j) * H(j, c);
        }
        w = H(i, i) - p;
        if (e[i] < 0.0) {
          z = w;
          r = ra;
          s = sa;
        } else {
          l = i;
          if (e[i] == 0) {
            const Pair cd = divide(-ra, -sa, w, q);
            H(i, c - 1)   = cd.real;
            H(i, c)       = cd.imag;
          } else { // complex 2x2 equations
            x         = H(i, i + 1);
            y         = H(i + 1, i);
            double vr = (d[i] - p) * (d[i] - p) + e[i] * e[i] - q * q;
            double vi = (d[i] - p) * 2.0 * q;
            if (vr == 0.0 && vi == 0.0)
              vr = eps * norm * (fabs(w) + fabs(q) + fabs(x) + fabs(y) + fabs(z));
            const Pair cd = divide(x * r - z * ra + q * sa, x * s - z * sa - q * ra, vr, vi);
            H(i, c - 1)   = cd.real;
            H(i, c)       = cd.imag;
            if (fabs(x) > (fabs(z) + fabs(q))) {
              H(i + 1, c - 1) = (-ra - w * H(i, c - 1) + q * H(i, c)) / x;
              H(i + 1, c)     = (-sa - w * H(i, c) - q * H(i, c - 1)) / x;
            } else {
              const Pair cd2  = divide(-r - y * H(i, c - 1), -s - y * H(i, c), z, q);
              H(i + 1, c - 1) = cd2.real;
              H(i + 1, c)     = cd2.imag;
            }
          }
          t = max_double(fabs(H(i, c - 1)), fabs(H(i, c)));
          if ((eps * t) * t > 1)
            for (int64_t j = i; j <= c; ++j) {
              H(j, c - 1) /= t;
              H(j, c) /= t;
            }
        }
      }
    }
  }
  // back transformation to the eigenvectors of the original matrix
  for (int64_t j = nn - 1; j >= low; --j)
    for (int64_t i = low; i <= high; ++i) {
      z = 0.0;
      for (int64_t k = low; k <= (j < high ? j : high); ++k)
        z += V(i, k) * H(k, j);
      V(i, j) = z;
    }
  memcpy(v, vbuf, (size_t)(n * n) * sizeof *v);
  unscale(n, wr, wi, scale_exp);
  return DATAMUNGE_OK;
}
#undef H
#undef V

/** @brief Admit enough storage for the largest work matrix and signed loop indices. */
static datamunge_status extent(size_t n) {
  const size_t limit = (size_t)PTRDIFF_MAX / sizeof(Pair);
  if (n && (n > limit / n || n > INT64_MAX / 100))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eig: matrix extent");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_eig_schur_f64(
    const double* matrix,
    size_t        n,
    double*       real,
    double*       imag,
    double*       vectors) {
  if (!n)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(extent(n));
  if (!matrix || !real || !imag)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eig: missing matrix or eigenvalue storage");
  double*                h      = datamunge_alloc(n * n * sizeof *h);
  double*                v      = datamunge_calloc(n * n, sizeof *v);
  double*                ort    = datamunge_calloc(n, sizeof *ort);
  const datamunge_status status = h && v && ort
                                      ? schur(matrix, real, imag, vectors, (int64_t)n, h, v, ort)
                                      : DATAMUNGE_NO_MEMORY;
  datamunge_free(ort);
  datamunge_free(v);
  datamunge_free(h);
  return status;
}

/** @brief Eigenvalue with its modulus and source index for stable ordering. */
typedef struct Order {
  Pair   value;
  double magnitude;
  size_t index;
} Order;

/** @brief Compare finite or infinite numbers, putting NaN last. */
static int compare_number(double a, double b) {
  if (isnan(a) != isnan(b))
    return isnan(a) ? 1 : -1;
  return (a > b) - (a < b);
}

/** @brief Sort by modulus, real part, imaginary part, then original index. */
static int compare_order(const void* lhs, const void* rhs) {
  const Order* a   = lhs;
  const Order* b   = rhs;
  int          cmp = compare_number(a->magnitude, b->magnitude);
  if (!cmp)
    cmp = compare_number(a->value.real, b->value.real);
  if (!cmp)
    cmp = compare_number(a->value.imag, b->value.imag);
  return cmp ? cmp : (a->index > b->index) - (a->index < b->index);
}

/** @brief Normalize a column and orient its largest-magnitude component to the positive real axis.
 */
static void normalize_column(Pair* column, size_t n) {
  double best = -1, norm2 = 0;
  Pair   pivot = {1, 0};
  for (size_t i = 0; i < n; ++i) {
    const Pair   z   = column[i];
    const double mag = z.real * z.real + z.imag * z.imag;
    norm2 += mag;
    if (mag > best) {
      best  = mag;
      pivot = z;
    }
  }
  if (norm2 == 0)
    return;
  const double denominator = hypot(pivot.real, pivot.imag) * sqrt(norm2);
  const Pair   f           = {pivot.real / denominator, -pivot.imag / denominator};
  for (size_t i = 0; i < n; ++i) {
    const Pair z = column[i];
    column[i]    = (Pair){z.real * f.real - z.imag * f.imag, z.real * f.imag + z.imag * f.real};
  }
}

/** @brief Expand GEEV's real layout into complex columns, then normalize each column. */
static void normalized_vectors(size_t n, const double* wi, const double* v, Pair* columns) {
  for (size_t j = 0; j < n; ++j) {
    if (wi[j] > 0 && j + 1 < n) {
      for (size_t i = 0; i < n; ++i) {
        columns[j * n + i]       = (Pair){v[i * n + j], v[i * n + j + 1]};
        columns[(j + 1) * n + i] = (Pair){v[i * n + j], -v[i * n + j + 1]};
      }
      ++j;
    } else
      for (size_t i = 0; i < n; ++i)
        columns[j * n + i] = (Pair){v[i * n + j], 0};
  }
  for (size_t j = 0; j < n; ++j)
    normalize_column(columns + j * n, n);
}

datamunge_status datamunge_nn_eig_normalize_f64(
    size_t        n,
    const double* wr,
    const double* wi,
    const double* v,
    double*       er,
    double*       ei,
    double*       vr,
    double*       vi) {
  if (!n)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(extent(n));
  if (!wr || !wi || !er || !ei || (v && (!vr || !vi)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eig: missing eigenpair storage");
  Order* order   = datamunge_calloc(n, sizeof *order);
  Pair*  columns = v ? datamunge_alloc(n * n * sizeof *columns) : NULL;
  if (!order || (v && !columns)) {
    datamunge_free(order);
    datamunge_free(columns);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t j = 0; j < n; ++j)
    order[j] = (Order){{wr[j], wi[j]}, hypot(wr[j], wi[j]), j};
  if (v)
    normalized_vectors(n, wi, v, columns);
  qsort(order, n, sizeof *order, compare_order);
  for (size_t j = 0; j < n; ++j) {
    er[j] = order[j].value.real;
    ei[j] = order[j].value.imag;
    if (v)
      for (size_t i = 0; i < n; ++i) {
        const Pair z  = columns[order[j].index * n + i];
        vr[i * n + j] = z.real;
        vi[i * n + j] = z.imag;
      }
  }
  datamunge_free(columns);
  datamunge_free(order);
  return DATAMUNGE_OK;
}

/** @brief Factor and normalize a real eigensystem with the selected execution policy. */
static datamunge_status eig_driver(
    const double* matrix,
    size_t        n,
    double*       er,
    double*       ei,
    double*       vr,
    double*       vi,
    bool          dispatch) {
  if (!n)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(extent(n));
  if (!matrix || !er || !ei || ((vr != NULL) != (vi != NULL)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eig: missing eigenpair storage");
  double*          wr     = datamunge_alloc(n * sizeof *wr);
  double*          wi     = datamunge_alloc(n * sizeof *wi);
  double*          v      = vr ? datamunge_alloc(n * n * sizeof *v) : NULL;
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (wr && wi && (!vr || v)) {
    bool done = false;
    status = DATAMUNGE_OK;
#if defined(DATAMUNGE_HAVE_LAPACK)
    if (dispatch && datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_EIG, (int64_t)n))
      status = datamunge_nn_lapack_eig(matrix, wr, wi, v, (int64_t)n, &done);
#else
    (void)dispatch;
#endif
    if (status == DATAMUNGE_OK && !done)
      status = datamunge_nn_eig_schur_f64(matrix, n, wr, wi, v);
    if (status == DATAMUNGE_OK)
      status = datamunge_nn_eig_normalize_f64(n, wr, wi, v, er, ei, vr, vi);
  }
  datamunge_free(v);
  datamunge_free(wi);
  datamunge_free(wr);
  return status;
}

datamunge_status datamunge_nn_eig_f64(
    const double* matrix, size_t n, double* er, double* ei, double* vr, double* vi) {
  return eig_driver(matrix, n, er, ei, vr, vi, false);
}

/** @brief Whether all entries of a row-major double array can be addressed. */
static bool matrix_fits(size_t rows, size_t cols) {
  return !rows || cols <= (size_t)PTRDIFF_MAX / sizeof(double) / rows;
}

/** @brief Fill the given rectangular diagonal with ones and all other entries with zeros. */
static void identity(double* matrix, size_t rows, size_t cols) {
  if (rows && cols)
    memset(matrix, 0, rows * cols * sizeof *matrix);
  for (size_t i = 0; i < rows && i < cols; ++i)
    matrix[i * cols + i] = 1;
}

/** @brief Reflect columns beginning at start, maintaining the historical row-wise accumulation
 * order. */
static void
reflect(double* matrix, size_t rows, size_t cols, size_t start, const double* v, double* dots) {
  memset(dots, 0, cols * sizeof *dots);
  for (size_t i = start; i < rows; ++i)
    for (size_t p = start; p < cols; ++p)
      dots[p] += v[i] * matrix[i * cols + p];
  for (size_t i = start; i < rows; ++i)
    for (size_t p = start; p < cols; ++p)
      matrix[i * cols + p] -= 2 * v[i] * dots[p];
}

/** @brief Build a unit Householder direction, or leave an already reduced column alone. */
static bool reflector(const double* matrix, size_t rows, size_t cols, size_t j, double* v) {
  double tail = 0;
  for (size_t i = j + 1; i < rows; ++i)
    tail += matrix[i * cols + j] * matrix[i * cols + j];
  if (tail == 0)
    return false;
  const double diagonal = matrix[j * cols + j];
  const double xnorm    = sqrt(tail + diagonal * diagonal);
  for (size_t i = j; i < rows; ++i)
    v[i] = matrix[i * cols + j];
  v[j] += diagonal >= 0 ? xnorm : -xnorm;
  double norm2 = 0;
  for (size_t i = j; i < rows; ++i)
    norm2 += v[i] * v[i];
  const double length = sqrt(norm2);
  if (length == 0)
    return false;
  for (size_t i = j; i < rows; ++i)
    v[i] /= length;
  return true;
}

/** @brief Reduce A into R, then apply the saved reflections in reverse to form Q. */
static void householder_qr(
    double* w,
    size_t  m,
    size_t  n,
    double* q,
    double* r,
    size_t  k,
    size_t  qcols,
    double* reflectors,
    bool*   used,
    double* dots) {
  for (size_t j = 0; j < k; ++j) {
    double* v = reflectors + j * m;
    used[j]   = reflector(w, m, n, j, v);
    if (used[j])
      reflect(w, m, n, j, v, dots);
  }
  for (size_t i = 0; i < qcols; ++i)
    for (size_t j = 0; j < n; ++j)
      r[i * n + j] = j >= i ? w[i * n + j] : 0;
  identity(q, m, qcols);
  for (size_t j = k; j-- > 0;)
    if (used[j])
      reflect(q, m, qcols, j, reflectors + j * m, dots);
}

datamunge_status
datamunge_nn_qr_f64(const double* matrix, size_t m, size_t n, bool full, double* q, double* r) {
  const size_t k = m < n ? m : n, qcols = full ? m : k;
  if (!matrix_fits(m, n) || !matrix_fits(m, qcols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "qr: matrix extent");
  if ((m && qcols && !q) || (qcols && n && !r) || (k && !matrix))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "qr: missing matrix or output storage");
  if (!k) {
    identity(q, m, qcols);
    return DATAMUNGE_OK;
  }
  double*          w      = datamunge_alloc(m * n * sizeof *w);
  double*          vs     = datamunge_calloc(m * k, sizeof *vs);
  bool*            used   = datamunge_calloc(k, sizeof *used);
  double*          dots   = datamunge_alloc((m > n ? m : n) * sizeof *dots);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (w && vs && used && dots) {
    memcpy(w, matrix, m * n * sizeof *w);
    householder_qr(w, m, n, q, r, k, qcols, vs, used, dots);
    status = DATAMUNGE_OK;
  }
  datamunge_free(dots);
  datamunge_free(used);
  datamunge_free(vs);
  datamunge_free(w);
  return status;
}

/** @brief Flip a column if its largest-magnitude entry (first on ties) is negative. */
static bool negative_column(const double* matrix, size_t rows, size_t cols, size_t col) {
  double best = -1, value = 0;
  for (size_t i = 0; i < rows; ++i) {
    const double x = matrix[i * cols + col];
    if (fabs(x) > best) {
      best  = fabs(x);
      value = x;
    }
  }
  return value < 0;
}

/** @brief Negate the components of one vector stored as a matrix column. */
static void negate_column(double* matrix, size_t rows, size_t cols, size_t col) {
  for (size_t i = 0; i < rows; ++i)
    matrix[i * cols + col] = -matrix[i * cols + col];
}

void datamunge_nn_eigh_normalize_f64(double* vectors, size_t order) {
  for (size_t j = 0; j < order; ++j)
    if (negative_column(vectors, order, order, j))
      negate_column(vectors, order, order, j);
}

void datamunge_nn_svd_normalize_f64(double* u, double* v, size_t m, size_t n, bool full) {
  const size_t k = m < n ? m : n, ucols = full ? m : k, vcols = full ? n : k;
  for (size_t j = 0; j < ucols; ++j)
    if (negative_column(u, m, ucols, j)) {
      negate_column(u, m, ucols, j);
      if (j < k)
        negate_column(v, n, vcols, j);
    }
  for (size_t j = k; j < vcols; ++j)
    if (negative_column(v, n, vcols, j))
      negate_column(v, n, vcols, j);
}

/** @brief Exchange two entries, retaining their exact bit patterns. */
static void swap_double(double* a, double* b) {
  const double tmp = *a;
  *a               = *b;
  *b               = tmp;
}

#define V(i, j) v[(i) * n + (j)]

/** @brief Symmetric Householder reduction to tridiagonal form, after EISPACK's tred2. */
static void tridiagonalize(double* v, double* d, double* e, int64_t n) {
  // tred2
  for (int64_t j = 0; j < n; ++j)
    d[j] = V(n - 1, j);
  for (int64_t i = n - 1; i > 0; --i) {
    double scale = 0.0, h = 0.0;
    for (int64_t k = 0; k < i; ++k)
      scale += fabs(d[k]);
    if (scale == 0.0) {
      e[i] = d[i - 1];
      for (int64_t j = 0; j < i; ++j) {
        d[j]    = V(i - 1, j);
        V(i, j) = 0.0;
        V(j, i) = 0.0;
      }
    } else {
      for (int64_t k = 0; k < i; ++k) {
        d[k] /= scale;
        h += d[k] * d[k];
      }
      double f = d[i - 1];
      double g = sqrt(h);
      if (f > 0)
        g = -g;
      e[i]     = scale * g;
      h        = h - f * g;
      d[i - 1] = f - g;
      for (int64_t j = 0; j < i; ++j)
        e[j] = 0.0;
      for (int64_t j = 0; j < i; ++j) {
        f       = d[j];
        V(j, i) = f;
        g       = e[j] + V(j, j) * f;
        for (int64_t k = j + 1; k <= i - 1; ++k) {
          g += V(k, j) * d[k];
          e[k] += V(k, j) * f;
        }
        e[j] = g;
      }
      f = 0.0;
      for (int64_t j = 0; j < i; ++j) {
        e[j] /= h;
        f += e[j] * d[j];
      }
      const double hh = f / (h + h);
      for (int64_t j = 0; j < i; ++j)
        e[j] -= hh * d[j];
      for (int64_t j = 0; j < i; ++j) {
        f = d[j];
        g = e[j];
        for (int64_t k = j; k <= i - 1; ++k)
          V(k, j) -= (f * e[k] + g * d[k]);
        d[j]    = V(i - 1, j);
        V(i, j) = 0.0;
      }
    }
    d[i] = h;
  }
  for (int64_t i = 0; i < n - 1; ++i) {
    V(n - 1, i)    = V(i, i);
    V(i, i)        = 1.0;
    const double h = d[i + 1];
    if (h != 0.0) {
      for (int64_t k = 0; k <= i; ++k)
        d[k] = V(k, i + 1) / h;
      for (int64_t j = 0; j <= i; ++j) {
        double g = 0.0;
        for (int64_t k = 0; k <= i; ++k)
          g += V(k, i + 1) * V(k, j);
        for (int64_t k = 0; k <= i; ++k)
          V(k, j) -= g * d[k];
      }
    }
    for (int64_t k = 0; k <= i; ++k)
      V(k, i + 1) = 0.0;
  }
  for (int64_t j = 0; j < n; ++j) {
    d[j]        = V(n - 1, j);
    V(n - 1, j) = 0.0;
  }
  V(n - 1, n - 1) = 1.0;
  e[0]            = 0.0;
}

/** @brief Diagonalize the tridiagonal matrix by implicit QL, accumulating the eigenvectors. */
static datamunge_status ql(double* v, double* d, double* e, int64_t n) {
  // tql2, on the transposed eigenvector matrix (rotations then touch two contiguous rows)
  for (int64_t i = 0; i < n; ++i)
    for (int64_t j = i + 1; j < n; ++j)
      swap_double(&V(i, j), &V(j, i));
  for (int64_t i = 1; i < n; ++i)
    e[i - 1] = e[i];
  e[n - 1]       = 0.0;
  double       f = 0.0, tst1 = 0.0;
  const double eps = ldexp(1.0, -52);
  for (int64_t l = 0; l < n; ++l) {
    tst1      = max_double(tst1, fabs(d[l]) + fabs(e[l]));
    int64_t m = l;
    while (m < n) {
      if (fabs(e[m]) <= eps * tst1)
        break;
      ++m;
    }
    if (m == n)
      m = n - 1; // e[n-1] == 0, never reached for finite input
    if (m > l) {
      int iter = 0;
      do {
        if (++iter > 300)
          return datamunge_error(
              DATAMUNGE_RUNTIME_ERROR, "eigh: QL iteration did not converge (non-finite input?)");
        double g = d[l];
        double p = (d[l + 1] - g) / (2.0 * e[l]);
        double r = hypot(p, 1.0);
        if (p < 0)
          r = -r;
        d[l]             = e[l] / (p + r);
        d[l + 1]         = e[l] * (p + r);
        const double dl1 = d[l + 1];
        double       h   = g - d[l];
        for (int64_t i = l + 2; i < n; ++i)
          d[i] -= h;
        f              = f + h;
        p              = d[m];
        double       c = 1.0, c2 = c, c3 = c;
        const double el1 = e[l + 1];
        double       s = 0.0, s2 = 0.0;
        for (int64_t i = m - 1; i >= l; --i) {
          c3          = c2;
          c2          = c;
          s2          = s;
          g           = c * e[i];
          h           = c * p;
          r           = hypot(p, e[i]);
          e[i + 1]    = s * r;
          s           = e[i] / r;
          c           = p / r;
          p           = c * d[i] - s * g;
          d[i + 1]    = h + s * (c * g + s * d[i]);
          double* vi  = &V(i, 0);
          double* vi1 = &V(i + 1, 0);
          for (int64_t k = 0; k < n; ++k) {
            h      = vi1[k];
            vi1[k] = s * vi[k] + c * h;
            vi[k]  = c * vi[k] - s * h;
          }
        }
        p    = -s * s2 * c3 * el1 * e[l] / dl1;
        e[l] = s * p;
        d[l] = c * p;
      } while (fabs(e[l]) > eps * tst1);
    }
    d[l] = d[l] + f;
    e[l] = 0.0;
  }
  return DATAMUNGE_OK;
}

/** @brief Order eigenvalues and corresponding transposed eigenvector rows. */
static void order_symmetric(double* v, double* d, int64_t n, double* v_out) {
  // sort ascending (selection sort keeps the pairing)
  for (int64_t i = 0; i < n - 1; ++i) {
    int64_t k = i;
    double  p = d[i];
    for (int64_t j = i + 1; j < n; ++j)
      if (d[j] < p)
        k = j, p = d[j];
    if (k != i) {
      d[k] = d[i];
      d[i] = p;
      for (int64_t j = 0; j < n; ++j)
        swap_double(&V(i, j), &V(k, j));
    }
  }
  for (int64_t i = 0; i < n; ++i) {
    if (v_out)
      for (int64_t j = 0; j < n; ++j)
        v_out[i * n + j] = V(j, i);
  }
}
#undef V

datamunge_status
datamunge_nn_eigh_f64(const double* matrix, size_t n, double* values, double* vectors) {
  if (!n)
    return DATAMUNGE_OK;
  if (!matrix_fits(n, n) || n > INT64_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "eigh: matrix extent");
  if (!matrix || !values)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "eigh: missing matrix or output storage");
  double*          v      = datamunge_alloc(n * n * sizeof *v);
  double*          e      = datamunge_alloc(n * sizeof *e);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if (v && e) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j <= i; ++j)
        v[i * n + j] = v[j * n + i] = matrix[i * n + j];
    tridiagonalize(v, values, e, (int64_t)n);
    status = ql(v, values, e, (int64_t)n);
    if (status == DATAMUNGE_OK) {
      order_symmetric(v, values, (int64_t)n, vectors);
      if (vectors)
        datamunge_nn_eigh_normalize_f64(vectors, n);
    }
  }
  datamunge_free(e);
  datamunge_free(v);
  return status;
}

/** @brief Column completion workspace for null singular values and full rectangular bases. */
static datamunge_status complete_basis(double* q, size_t rows, size_t cols, bool* missing) {
  double* candidate = datamunge_alloc(rows * sizeof *candidate);
  double* best      = datamunge_calloc(rows, sizeof *best);
  if (!candidate || !best) {
    datamunge_free(best);
    datamunge_free(candidate);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t c = 0; c < cols; ++c) {
    if (!missing[c])
      continue;
    double best_norm = -1;
    for (size_t e = 0; e < rows; ++e) {
      memset(candidate, 0, rows * sizeof *candidate);
      candidate[e] = 1;
      for (int pass = 0; pass < 2; ++pass)
        for (size_t o = 0; o < cols; ++o) {
          if (missing[o])
            continue;
          double dot = 0;
          for (size_t i = 0; i < rows; ++i)
            dot += q[i * cols + o] * candidate[i];
          for (size_t i = 0; i < rows; ++i)
            candidate[i] -= dot * q[i * cols + o];
        }
      double norm = 0;
      for (size_t i = 0; i < rows; ++i)
        norm += candidate[i] * candidate[i];
      if (norm > best_norm) {
        best_norm = norm;
        memcpy(best, candidate, rows * sizeof *best);
      }
      if (norm > 0.5)
        break;
    }
    const double inverse = 1 / sqrt(best_norm);
    for (size_t i = 0; i < rows; ++i)
      q[i * cols + c] = best[i] * inverse;
    missing[c] = false;
  }
  datamunge_free(best);
  datamunge_free(candidate);
  return DATAMUNGE_OK;
}

/** @brief Transpose packed row-major arrays into separate storage. */
static void transpose(const double* input, double* output, size_t rows, size_t cols) {
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j)
      output[j * rows + i] = input[i * cols + j];
}

/** @brief Apply one Jacobi rotation to two columns stored as contiguous rows. */
static void rotate(double* a, double* b, size_t n, double c, double s) {
  for (size_t i = 0; i < n; ++i) {
    const double x = a[i], y = b[i];
    a[i] = c * x - s * y;
    b[i] = s * x + c * y;
  }
}

/** @brief Orthogonalize a pair of columns; apply successful rotations to the right basis. */
static bool jacobi_pair(double* a, double* b, double* v, double* w, size_t n) {
  double alpha = 0, beta = 0, gamma = 0;
  for (size_t i = 0; i < n; ++i) {
    alpha += a[i] * a[i];
    beta += b[i] * b[i];
    gamma += a[i] * b[i];
  }
  if (gamma == 0 || fabs(gamma) <= 1e-15 * sqrt(alpha * beta))
    return false;
  const double zeta = (beta - alpha) / (2 * gamma);
  const double t    = (zeta >= 0 ? 1.0 : -1.0) / (fabs(zeta) + sqrt(1 + zeta * zeta));
  const double c = 1 / sqrt(1 + t * t), s = c * t;
  rotate(a, b, n, c, s);
  rotate(v, w, n, c, s);
  return true;
}

/** @brief Bounded one-sided Jacobi sweeps with the original column-pair ordering. */
static void jacobi(double* bt, double* vt, size_t n) {
  identity(vt, n, n);
  for (int sweep = 0; sweep < 80; ++sweep) {
    bool rotated = false;
    for (size_t p = 0; p < n - 1; ++p)
      for (size_t q = p + 1; q < n; ++q)
        rotated |= jacobi_pair(bt + p * n, bt + q * n, vt + p * n, vt + q * n, n);
    if (!rotated)
      break;
  }
}

/** @brief A singular value and its pre-sort column index. */
typedef struct SingularValue {
  double value;
  size_t index;
} SingularValue;

/** @brief Stable decreasing order, with missing values after numeric values. */
static int compare_singular(const void* lhs, const void* rhs) {
  const SingularValue* a = lhs;
  const SingularValue* b = rhs;
  if (isnan(a->value) != isnan(b->value))
    return isnan(a->value) ? 1 : -1;
  if (a->value != b->value && !isnan(a->value))
    return a->value > b->value ? -1 : 1;
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Count, sort and publish the singular values of the orthogonalized columns. */
static void singular_values(const double* bt, size_t n, SingularValue* order, double* values) {
  for (size_t j = 0; j < n; ++j) {
    double norm2 = 0;
    for (size_t i = 0; i < n; ++i)
      norm2 += bt[j * n + i] * bt[j * n + i];
    order[j] = (SingularValue){sqrt(norm2), j};
  }
  qsort(order, n, sizeof *order, compare_singular);
  for (size_t j = 0; j < n; ++j)
    values[j] = order[j].value;
}

/** @brief Form the sorted bases and complete any missing left singular vectors. */
static datamunge_status singular_vectors(
    size_t               m,
    size_t               n,
    bool                 full,
    const double*        q,
    const double*        bt,
    const double*        vt,
    const SingularValue* order,
    double*              u,
    double*              v) {
  const size_t ucols   = full ? m : n;
  double*      ub      = datamunge_alloc(n * n * sizeof *ub);
  bool*        missing = datamunge_calloc(ucols, sizeof *missing);
  if (!ub || !missing) {
    datamunge_free(missing);
    datamunge_free(ub);
    return DATAMUNGE_NO_MEMORY;
  }
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i < n; ++i)
      v[i * n + j] = vt[order[j].index * n + i];

  const double smax = order[0].value;
  for (size_t j = 0; j < n; ++j) {
    const double s = order[j].value;
    if (!(s > smax * 1e-14 * (double)n)) {
      missing[j] = true;
      continue;
    }
    for (size_t i = 0; i < n; ++i)
      ub[i * n + j] = bt[order[j].index * n + i] / s;
  }
  memset(u, 0, m * ucols * sizeof *u);
  for (size_t i = 0; i < m; ++i)
    for (size_t j = 0; j < n; ++j) {
      if (missing[j])
        continue;
      double acc = 0;
      if (q)
        for (size_t l = 0; l < n; ++l)
          acc += q[i * n + l] * ub[l * n + j];
      else
        acc = ub[i * n + j];
      u[i * ucols + j] = acc;
    }
  for (size_t j = n; j < ucols; ++j)
    missing[j] = true;
  const datamunge_status status = complete_basis(u, m, ucols, missing);
  datamunge_free(missing);
  datamunge_free(ub);
  return status;
}

/** @brief SVD of a tall or square problem, reducing tall matrices by thin QR. */
static datamunge_status tall_svd(
    const double* matrix,
    size_t        m,
    size_t        n,
    bool          full,
    double*       values,
    double*       u,
    double*       v) {
  double*          q      = m > n ? datamunge_calloc(m * n, sizeof *q) : NULL;
  double*          r      = m > n ? datamunge_calloc(n * n, sizeof *r) : NULL;
  double*          bt     = datamunge_alloc(n * n * sizeof *bt);
  double*          vt     = datamunge_alloc(n * n * sizeof *vt);
  SingularValue*   order  = datamunge_calloc(n, sizeof *order);
  datamunge_status status = DATAMUNGE_NO_MEMORY;
  if ((m == n || (q && r)) && bt && vt && order) {
    status = r ? datamunge_nn_qr_f64(matrix, m, n, false, q, r) : DATAMUNGE_OK;
    if (status == DATAMUNGE_OK) {
      transpose(r ? r : matrix, bt, n, n);
      jacobi(bt, vt, n);
      singular_values(bt, n, order, values);
      if (u)
        status = singular_vectors(m, n, full, q, bt, vt, order, u, v);
    }
  }
  datamunge_free(order);
  datamunge_free(vt);
  datamunge_free(bt);
  datamunge_free(r);
  datamunge_free(q);
  return status;
}

/** @brief Wide matrices use the transposed problem with exchanged left and right outputs. */
static datamunge_status rectangular_svd(
    const double* matrix,
    size_t        m,
    size_t        n,
    bool          full,
    double*       values,
    double*       u,
    double*       v) {
  if (m >= n)
    return tall_svd(matrix, m, n, full, values, u, v);
  double* transposed = datamunge_alloc(m * n * sizeof *transposed);
  if (!transposed)
    return DATAMUNGE_NO_MEMORY;
  transpose(matrix, transposed, m, n);
  const datamunge_status status = tall_svd(transposed, n, m, full, values, v, u);
  datamunge_free(transposed);
  return status;
}

datamunge_status datamunge_nn_svd_f64(
    const double* matrix,
    size_t        m,
    size_t        n,
    bool          full,
    double*       values,
    double*       u,
    double*       v) {
  const size_t k = m < n ? m : n, ucols = full ? m : k, vcols = full ? n : k;
  if (!matrix_fits(m, n) || (u && !matrix_fits(m, ucols)) || (v && !matrix_fits(n, vcols)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "svd: matrix extent");
  if (k && (!matrix || !values || ((u != NULL) != (v != NULL))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "svd: missing matrix or output storage");
  if (!k) {
    if (u)
      identity(u, m, ucols);
    if (v)
      identity(v, n, vcols);
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(rectangular_svd(matrix, m, n, full, values, u, v));
  if (u)
    datamunge_nn_svd_normalize_f64(u, v, m, n, full);
  return DATAMUNGE_OK;
}

/** @brief Packed scalar dot in coordinate order. */
static double
scalar_dot(int64_t length, const double* a, int64_t a_stride, const double* b, int64_t b_stride) {
  double result = 0;
  for (int64_t i = 0; i < length; ++i)
    result += a[i * a_stride] * b[i * b_stride];
  return result;
}

/** @brief Solve one right-hand side by row dot products. */
static void vector_rows(
    const double*       a,
    double*             x,
    size_t              order,
    bool                lower,
    bool                unit_diagonal,
    datamunge_nn_DotF64 dot) {
  const size_t first = lower ? 0 : order - 1;
  if (!unit_diagonal || !lower) {
    x[first] -= 0.0;
    if (!unit_diagonal)
      x[first] /= a[first * order + first];
  }
  if (lower) {
    for (size_t i = 1; i < order; ++i) {
      const double* row = a + i * order;
      x[i] -= dot((int64_t)i, row, 1, x, 1);
      if (!unit_diagonal)
        x[i] /= row[i];
    }
  } else {
    for (size_t i = first; i-- > 0;) {
      const double* row = a + i * order;
      x[i] -= dot((int64_t)(first - i), row + i + 1, 1, x + i + 1, 1);
      if (!unit_diagonal)
        x[i] /= row[i];
    }
  }
}

/** @brief Solve one transposed right-hand side by updating the unsolved rows from a contiguous
 * column. */
static void
vector_columns(const double* a, double* x, size_t order, bool lower, bool unit_diagonal) {
  for (size_t step = 0; step < order; ++step) {
    const size_t  j   = lower ? order - 1 - step : step;
    const double* row = a + j * order;
    if (!unit_diagonal)
      x[j] /= row[j];
    const double value = x[j];
    const size_t first = lower ? 0 : j + 1, end = lower ? j : order;
    for (size_t i = first; i < end; ++i)
      x[i] -= row[i] * value;
  }
}

/** @brief Substitute one packed block row at a time, updating all right-hand sides together. */
static void matrix_rows(
    const double* a,
    double*       x,
    size_t        order,
    size_t        cols,
    bool          lower,
    bool          adjoint,
    bool          unit_diagonal) {
  const bool ascending = lower != adjoint;
  for (size_t step = 0; step < order; ++step) {
    const size_t i      = ascending ? step : order - 1 - step;
    double*      target = x + i * cols;
    const size_t first = ascending ? 0 : i + 1, end = ascending ? i : order;
    for (size_t j = first; j < end; ++j) {
      const double  coefficient = adjoint ? a[j * order + i] : a[i * order + j];
      const double* source      = x + j * cols;
      for (size_t col = 0; col < cols; ++col)
        target[col] -= coefficient * source[col];
    }
    if (!unit_diagonal) {
      const double diagonal = a[i * order + i];
      for (size_t col = 0; col < cols; ++col)
        target[col] /= diagonal;
    }
  }
}

/** @brief Shared in-place substitution after the right-hand sides have been copied or permuted. */
static void substitute(
    const double*       a,
    double*             x,
    size_t              order,
    size_t              cols,
    bool                lower,
    bool                adjoint,
    bool                unit_diagonal,
    datamunge_nn_DotF64 dot) {
  if (cols != 1)
    matrix_rows(a, x, order, cols, lower, adjoint, unit_diagonal);
  else if (adjoint)
    vector_columns(a, x, order, lower, unit_diagonal);
  else
    vector_rows(a, x, order, lower, unit_diagonal, dot ? dot : scalar_dot);
}

/** @brief Check matrix and right-hand side extents before copying packed buffers. */
static datamunge_status solve_extent(size_t order, size_t cols) {
  if (!matrix_fits(order, order) || !matrix_fits(order, cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "solve: matrix extent");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_triangular_solve_f64(
    const double*       a,
    const double*       b,
    double*             x,
    size_t              order,
    size_t              cols,
    bool                lower,
    bool                adjoint,
    bool                unit_diagonal,
    datamunge_nn_DotF64 dot) {
  if (!order || !cols)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(solve_extent(order, cols));
  if (!a || !b || !x)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "triangular_solve: missing matrix or output storage");
  if (x != b)
    memcpy(x, b, order * cols * sizeof *x);
  substitute(a, x, order, cols, lower, adjoint, unit_diagonal, dot);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_lu_factor_f64(double* lu, int64_t* perm, size_t n, int* sign) {
  if (!sign || (n && (!lu || !perm)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lu: missing matrix or permutation storage");
  if (!matrix_fits(n, n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "lu: matrix extent");
  int parity = 1;
  for (size_t i = 0; i < n; ++i)
    perm[i] = (int64_t)i;
  for (size_t col = 0; col < n; ++col) {
    size_t pivot     = col;
    double magnitude = fabs(lu[col * n + col]);
    for (size_t row = col + 1; row < n; ++row) {
      const double candidate = fabs(lu[row * n + col]);
      if (candidate > magnitude) {
        magnitude = candidate;
        pivot     = row;
      }
    }
    if (magnitude == 0) {
      *sign = 0;
      return DATAMUNGE_OK;
    }
    if (pivot != col) {
      for (size_t j = 0; j < n; ++j)
        swap_double(&lu[col * n + j], &lu[pivot * n + j]);
      const int64_t p = perm[col];
      perm[col]       = perm[pivot];
      perm[pivot]     = p;
      parity          = -parity;
    }
    const double* pivot_row = lu + col * n;
    for (size_t i = col + 1; i < n; ++i) {
      double*      row    = lu + i * n;
      const double factor = row[col] / pivot_row[col];
      row[col]            = factor;
      if (factor == 0)
        continue;
      for (size_t j = col + 1; j < n; ++j)
        row[j] -= factor * pivot_row[j];
    }
  }
  *sign = parity;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_lu_permute_f64(
    const int64_t* perm,
    const double*  b,
    double*        x,
    size_t         order,
    size_t         cols) {
  if (!order || !cols)
    return DATAMUNGE_OK;
  if (!perm || !b || !x)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "lu: missing permutation or right-hand sides");
  if (!matrix_fits(order, cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "lu: right-hand side extent");
  for (size_t i = 0; i < order; ++i)
    if (perm[i] < 0 || (uint64_t)perm[i] >= order)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lu: permutation index out of range");
  double* copy = NULL;
  if (b == x) {
    copy = datamunge_alloc(order * cols * sizeof *copy);
    if (!copy)
      return DATAMUNGE_NO_MEMORY;
    memcpy(copy, b, order * cols * sizeof *copy);
    b = copy;
  }
  for (size_t i = 0; i < order; ++i)
    memcpy(x + i * cols, b + (size_t)perm[i] * cols, cols * sizeof *x);
  datamunge_free(copy);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_lu_solve_factored_f64(
    const double*       lu,
    const int64_t*      perm,
    const double*       b,
    double*             x,
    size_t              order,
    size_t              cols,
    datamunge_nn_DotF64 dot) {
  if (!order || !cols)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(solve_extent(order, cols));
  if (!lu)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "solve: missing LU factors");
  DATAMUNGE_TRY(datamunge_nn_lu_permute_f64(perm, b, x, order, cols));
  substitute(lu, x, order, cols, true, false, true, dot);
  substitute(lu, x, order, cols, false, false, false, dot);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_solve_f64(
    const double* a,
    const double* b,
    double*       x,
    size_t        order,
    size_t        cols,
    bool          adjoint) {
  if (!order)
    return DATAMUNGE_OK;
  DATAMUNGE_TRY(solve_extent(order, cols));
  if (!a || (cols && (!b || !x)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "solve: missing matrix or output storage");
  double*          lu          = datamunge_alloc(order * order * sizeof *lu);
  int64_t*         permutation = datamunge_calloc(order, sizeof *permutation);
  datamunge_status status      = DATAMUNGE_NO_MEMORY;
  if (lu && permutation) {
    if (adjoint)
      transpose(a, lu, order, order);
    else
      memcpy(lu, a, order * order * sizeof *lu);
    int sign = 0;
    status   = datamunge_nn_lu_factor_f64(lu, permutation, order, &sign);
    if (status == DATAMUNGE_OK)
      status = sign ? datamunge_nn_lu_solve_factored_f64(lu, permutation, b, x, order, cols, NULL)
                    : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "solve: matrix is singular");
  }
  datamunge_free(permutation);
  datamunge_free(lu);
  return status;
}

datamunge_nn_DeterminantF64
datamunge_nn_lu_determinant_f64(const double* lu, size_t order, int parity) {
  if (!parity)
    return (datamunge_nn_DeterminantF64){0, -INFINITY, 0};
  datamunge_nn_DeterminantF64 result = {parity, 0, parity};
  for (size_t i = 0; i < order; ++i) {
    const double value = lu[i * order + i];
    if (value < 0)
      result.sign = -result.sign;
    result.logabs += log(fabs(value));
    result.value *= value;
  }
  return result;
}

/** @brief Right-looking Cholesky on the transposed lower triangle, with contiguous updates. */
static bool upper_cholesky(double* u, size_t order) {
  for (size_t k = 0; k < order; ++k) {
    double* row = u + k * order;
    if (!(row[k] > 0))
      return false;
    row[k] = sqrt(row[k]);
    for (size_t j = k + 1; j < order; ++j)
      row[j] /= row[k];
    for (size_t i = k + 1; i < order; ++i) {
      double*      target = u + i * order;
      const double factor = -row[i];
      for (size_t j = i; j < order; ++j)
        target[j] += factor * row[j];
    }
  }
  return true;
}

datamunge_status datamunge_nn_cholesky_lower_work_f64(
    const double* matrix,
    size_t        lda,
    double*       lower,
    size_t        ldl,
    size_t        n,
    double*       u,
    bool*         ok) {
  if (!ok || (n && (!matrix || !lower || !u || lda < n || ldl < n)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "cholesky: missing matrix or output storage");
  if (!matrix_fits(n, lda) || !matrix_fits(n, ldl))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cholesky: matrix extent");
  for (size_t j = 0; j < n; ++j)
    for (size_t i = 0; i <= j; ++i)
      u[i * n + j] = matrix[j * lda + i];
  *ok = upper_cholesky(u, n);
  if (*ok)
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i <= j; ++i)
        lower[j * ldl + i] = u[i * n + j];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_cholesky_f64(const double* matrix, size_t n, double* lower) {
  if (!n)
    return DATAMUNGE_OK;
  if (!matrix_fits(n, n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cholesky: matrix extent");
  if (!matrix || !lower)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "cholesky: missing matrix or output storage");
  double* u = datamunge_alloc(n * n * sizeof *u);
  if (!u)
    return DATAMUNGE_NO_MEMORY;
  bool                   ok = false;
  const datamunge_status status =
      datamunge_nn_cholesky_lower_work_f64(matrix, n, lower, n, n, u, &ok);
  datamunge_free(u);
  DATAMUNGE_TRY(status);
  if (!ok)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "cholesky: matrix is not positive definite");
  for (size_t j = 0; j + 1 < n; ++j)
    memset(lower + j * n + j + 1, 0, (n - j - 1) * sizeof *lower);
  return DATAMUNGE_OK;
}

/** @brief Default contiguous rank-one update. */
static void panel_axpy(size_t length, double scale, const double* x, double* y) {
  for (size_t i = 0; i < length; ++i)
    y[i] += scale * x[i];
}

/** @brief Default packed panel trailing update, with independent output dot products. */
static void panel_subtract(
    size_t        rows,
    size_t        cols,
    size_t        inner,
    const double* a,
    size_t        a_stride,
    const double* b,
    size_t        b_stride,
    double*       c,
    size_t        c_stride) {
  for (size_t i = 0; i < rows; ++i)
    for (size_t j = 0; j < cols; ++j) {
      double sum = 0;
      for (size_t k = 0; k < inner; ++k)
        sum += a[i * a_stride + k] * b[k * b_stride + j];
      c[i * c_stride + j] -= sum;
    }
}

/** @brief One recursive panel uses the caller's arrays through every factorization step. */
typedef struct Panel {
  double*                    data;          /**< Columns stored contiguously. */
  size_t                     rows, cols;    /**< Panel extents. */
  int64_t *                  pivots, *perm; /**< Borrowed pivot and permutation arrays. */
  int*                       parity;        /**< Running sign or singularity. */
  datamunge_nn_LuPanelOpsF64 kernels;       /**< Selected panel update kernels. */
  const datamunge_nn_BlockOpsF64* block;    /**< Blocked driver kernels when present. */
} Panel;

/** @brief Find and apply a partial pivot, then update the rest of the leaf. */
static bool panel_leaf(const Panel* panel, size_t first, size_t last) {
  const size_t rows = panel->rows;
  double*      t    = panel->data;
  for (size_t j = first; j < last; ++j) {
    double* col   = t + j * rows;
    size_t  pivot = j;
    double  best  = fabs(col[j]);
    for (size_t r = j + 1; r < rows; ++r) {
      const double candidate = fabs(col[r]);
      if (candidate > best) {
        best  = candidate;
        pivot = r;
      }
    }
    if (best == 0)
      return false;
    panel->pivots[j] = (int64_t)pivot;
    if (pivot != j) {
      for (size_t q = 0; q < panel->cols; ++q)
        swap_double(t + q * rows + j, t + q * rows + pivot);
      const int64_t saved = panel->perm[j];
      panel->perm[j]      = panel->perm[pivot];
      panel->perm[pivot]  = saved;
      *panel->parity      = -*panel->parity;
    }
    const double diagonal = col[j];
    for (size_t r = j + 1; r < rows; ++r)
      col[r] /= diagonal;
    for (size_t q = j + 1; q < last; ++q) {
      double*      next  = t + q * rows;
      const double scale = next[j];
      if (scale == 0)
        continue;
      if (panel->block)
        panel->block->panel_axpy((int64_t)(rows - j - 1), -scale, col + j + 1, 1, next + j + 1, 1);
      else
        panel->kernels.axpy(rows - j - 1, -scale, col + j + 1, next + j + 1);
    }
  }
  return true;
}

/** @brief Recursive LU: factor the left half, solve its unit lower block, update and factor the
 * right half. */
static datamunge_status panel_factor(const Panel* panel, size_t first, size_t last) {
  if (last - first <= 8) {
    if (!panel_leaf(panel, first, last))
      *panel->parity = 0;
    return DATAMUNGE_OK;
  }
  const size_t mid = first + (last - first + 1) / 2;
  DATAMUNGE_TRY(panel_factor(panel, first, mid));
  if (!*panel->parity)
    return DATAMUNGE_OK;
  const size_t rows = panel->rows;
  double*      t    = panel->data;
  for (size_t q = mid; q < last; ++q) {
    double* col = t + q * rows;
    for (size_t r = first + 1; r < mid; ++r) {
      double sum = col[r];
      for (size_t p = first; p < r; ++p)
        sum -= t[p * rows + r] * col[p];
      col[r] = sum;
    }
  }
  const double* a = t + mid * rows + first;
  const double* b = t + first * rows + mid;
  double* c = t + mid * rows + mid;
  if (panel->block) {
    DATAMUNGE_TRY(panel->block->subtract_product(
        false, false, (int64_t)(last - mid), (int64_t)(rows - mid), (int64_t)(mid - first),
        a, (int64_t)rows, b, (int64_t)rows, c, (int64_t)rows));
  } else {
    panel->kernels.subtract_product(last - mid, rows - mid, mid - first, a, rows, b, rows, c, rows);
  }
  return panel_factor(panel, mid, last);
}

datamunge_status datamunge_nn_lu_panel_f64(
    double*                           panel,
    size_t                            rows,
    size_t                            columns,
    size_t                            first,
    size_t                            last,
    int64_t*                          pivots,
    int64_t*                          perm,
    int*                              parity,
    const datamunge_nn_LuPanelOpsF64* ops) {
  if (columns > rows || first > last || last > columns || !parity || *parity < -1 || *parity > 1 ||
      (first != last && (!panel || !pivots || !perm)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lu: invalid panel shape or storage");
  if (!matrix_fits(rows, columns) || rows > INT64_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "lu: panel extent");
  if (!*parity || first == last)
    return DATAMUNGE_OK;
  const Panel work = {
      panel,
      rows,
      columns,
      pivots,
      perm,
      parity,
      {ops && ops->axpy ? ops->axpy : panel_axpy,
       ops && ops->subtract_product ? ops->subtract_product : panel_subtract},
      NULL};
  return panel_factor(&work, first, last);
}

/* Split Cholesky and triangular solves recursively so the dependent halves couple through
 * one deep GEMM. LU uses fixed-width panels so pivot searches and rank-one updates stay
 * contiguous. Whole column blocks keep each entry's arithmetic independent of thread count. */
enum {
  linalg_block = 64,         /**< Diagonal leaf or LU panel width. */
  leaf_split_flops = 1 << 17 /**< Minimum work for parallel Cholesky leaf batches. */
};

/** @brief Split rows at half the order, rounded up to whole blocks. */
static int64_t block_split(int64_t order) {
  return (order / 2 + linalg_block - 1) / linalg_block * linalg_block;
}

/** @brief Cap an index to the end of its range. */
static int64_t min_index(int64_t index, int64_t end) {
  return index < end ? index : end;
}

/** @brief Round a nonnegative count up to the number of chunks of the given width. */
static int64_t block_count(int64_t count, int64_t width) {
  return (count + width - 1) / width;
}

/** @brief Portable C matrix product update for all transpose combinations. */
static datamunge_status block_subtract(
    bool trans_a, bool trans_b, int64_t rows, int64_t cols, int64_t inner,
    const double* a, int64_t lda, const double* b, int64_t ldb, double* c, int64_t ldc) {
  const int64_t ar = trans_a ? 1 : lda, ac = trans_a ? lda : 1;
  const int64_t br = trans_b ? 1 : ldb, bc = trans_b ? ldb : 1;
  for (int64_t i = 0; i < rows; ++i)
    for (int64_t j = 0; j < cols; ++j) {
      double sum = 0;
      for (int64_t k = 0; k < inner; ++k)
        sum += a[i * ar + k * ac] * b[k * br + j * bc];
      c[i * ldc + j] -= sum;
    }
  return DATAMUNGE_OK;
}

/** @brief Portable forward substitution over independent right-hand-side columns. */
static void block_solve_rows(
    int64_t order, int64_t cols, const double* l, int64_t row, int64_t col, bool unit,
    double* x, int64_t stride) {
  for (int64_t i = 0; i < order; ++i) {
    const double* lower = l + i * row;
    double* current = x + i * stride;
    for (int64_t j = 0; j < cols; ++j) {
      double value = current[j];
      for (int64_t k = 0; k < i; ++k)
        value -= lower[k * col] * x[k * stride + j];
      current[j] = unit ? value : value / lower[i * col];
    }
  }
}

/** @brief Factor a small lower Cholesky block with scratch local to the leaf. */
static datamunge_status block_cholesky_leaf(double* a, int64_t stride, int64_t n, bool* ok) {
  double work[linalg_block * linalg_block];
  return datamunge_nn_cholesky_lower_work_f64(
      a, (size_t)stride, a, (size_t)stride, (size_t)n, work, ok);
}

/** @brief Execute a complete task on the current thread. */
static datamunge_status block_run_serial(int64_t count, datamunge_nn_BlockTask task, void* data) {
  return task(0, count, data);
}

/** @brief Report the thread count for the portable serial executor. */
static datamunge_status block_one_thread(int* count) {
  *count = 1;
  return DATAMUNGE_OK;
}

/** @brief Apply the portable LU panel update; the blocked driver passes unit strides. */
static void block_panel_axpy(
    int64_t length, double scale, const double* x, int64_t xs, double* y, int64_t ys) {
  (void)xs;
  (void)ys;
  panel_axpy((size_t)length, scale, x, y);
}

/** @brief Fill in absent execution hooks with their portable implementations. */
static datamunge_nn_BlockOpsF64 block_ops(const datamunge_nn_BlockOpsF64* ops) {
  return (datamunge_nn_BlockOpsF64){
      ops && ops->subtract_product ? ops->subtract_product : block_subtract,
      ops && ops->solve_rows ? ops->solve_rows : block_solve_rows,
      ops && ops->cholesky_leaf ? ops->cholesky_leaf : block_cholesky_leaf,
      ops && ops->transpose ? ops->transpose : datamunge_nn_transpose_into_f64,
      ops && ops->run ? ops->run : block_run_serial,
      ops && ops->threads ? ops->threads : block_one_thread,
      ops && ops->panel_axpy ? ops->panel_axpy : block_panel_axpy};
}

/** @brief Shared packed data and options for the recursive triangular solve. */
typedef struct BlockSolve {
  const double* a;                     /**< Packed triangular matrix. */
  double* x;                           /**< In-place right-hand sides. */
  int64_t n, cols;                     /**< Matrix order and RHS column count. */
  bool transpose, lower, unit;         /**< Transpose, effective triangle and diagonal flags. */
  const datamunge_nn_BlockOpsF64* ops; /**< Synchronous execution kernels. */
} BlockSolve;

/** @brief One row leaf of a solve, split over independent RHS column blocks. */
typedef struct BlockSolveLeaf {
  const BlockSolve* solve;  /**< Owning solve call. */
  int64_t first, end;       /**< Row limits in original matrix order. */
} BlockSolveLeaf;

/** @brief Solve a chunk of RHS columns for a contiguous diagonal block of rows. */
static datamunge_status solve_leaf_columns(int64_t first, int64_t end, void* data) {
  const BlockSolveLeaf* leaf = data;
  const BlockSolve* solve = leaf->solve;
  const int64_t lo = first * linalg_block, hi = min_index(solve->cols, end * linalg_block);
  const int64_t row = solve->lower ? leaf->first : leaf->end - 1;
  const int64_t dir = solve->lower ? 1 : -1;
  const int64_t rs = solve->transpose ? 1 : solve->n, cs = solve->transpose ? solve->n : 1;
  solve->ops->solve_rows(leaf->end - leaf->first, hi - lo, solve->a + row * (rs + cs),
                         dir * rs, dir * cs, solve->unit, solve->x + row * solve->cols + lo,
                         dir * solve->cols);
  return DATAMUNGE_OK;
}

/** @brief Split the solve by rows, applying one matrix update between the dependent halves. */
static datamunge_status triangular_recurse(const BlockSolve* solve, int64_t first, int64_t end) {
  if (end - first <= linalg_block) {
    BlockSolveLeaf leaf = {solve, first, end};
    const int64_t count = block_count(solve->cols, linalg_block);
    return count > 1 ? solve->ops->run(count, solve_leaf_columns, &leaf)
                     : solve_leaf_columns(0, count, &leaf);
  }
  const int64_t mid = first + block_split(end - first);
  const int64_t src = solve->lower ? first : mid, src_end = solve->lower ? mid : end;
  const int64_t dst = solve->lower ? mid : first, dst_end = solve->lower ? end : mid;
  const int64_t n = solve->n, cols = solve->cols;
  DATAMUNGE_TRY(triangular_recurse(solve, src, src_end));
  DATAMUNGE_TRY(solve->ops->subtract_product(
      solve->transpose, false, dst_end - dst, cols, src_end - src,
      solve->a + (solve->transpose ? src * n + dst : dst * n + src), n,
      solve->x + src * cols, cols, solve->x + dst * cols, cols));
  return triangular_recurse(solve, dst, dst_end);
}

datamunge_status datamunge_nn_triangular_solve_blocked_f64(
    const double* a, const double* b, double* x, size_t n, size_t cols, bool lower, bool adjoint,
    bool unit, const datamunge_nn_BlockOpsF64* ops) {
  if (!n || !cols)
    return DATAMUNGE_OK;
  if (!a || !b || !x)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "triangular solve: missing matrix storage");
  if (!matrix_fits(n, n) || !matrix_fits(n, cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "triangular solve: matrix extent");
  if (x != b)
    memcpy(x, b, n * cols * sizeof *x);
  const datamunge_nn_BlockOpsF64 kernels = block_ops(ops);
  const BlockSolve solve = {a, x, (int64_t)n, (int64_t)cols, adjoint, lower != adjoint, unit, &kernels};
  return triangular_recurse(&solve, 0, (int64_t)n);
}

/** @brief Independent Cholesky right-solve chunks sharing the same triangular block. */
typedef struct RightSolve {
  const double* l;                     /**< Lower triangular coefficient block. */
  double* b;                           /**< Block being solved in place. */
  int64_t ldl, ldb, rows, order;       /**< Block strides and RHS shape. */
  const datamunge_nn_BlockOpsF64* ops; /**< Synchronous execution kernels. */
} RightSolve;

/** @brief Transpose each local RHS chunk for the row kernel and copy the result back. */
static datamunge_status right_solve_leaf(int64_t first, int64_t end, void* data) {
  const RightSolve* solve = data;
  double work[linalg_block * linalg_block];
  const int64_t m = solve->order, ldb = solve->ldb;
  for (int64_t chunk = first; chunk < end; ++chunk) {
    const int64_t offset = chunk * linalg_block;
    const int64_t rows = min_index(linalg_block, solve->rows - offset);
    double* b = solve->b + offset * ldb;
    for (int64_t i = 0; i < rows; ++i)
      for (int64_t j = 0; j < m; ++j)
        work[j * rows + i] = b[i * ldb + j];
    solve->ops->solve_rows(m, rows, solve->l, solve->ldl, 1, false, work, rows);
    for (int64_t i = 0; i < rows; ++i)
      for (int64_t j = 0; j < m; ++j)
        b[i * ldb + j] = work[j * rows + i];
  }
  return DATAMUNGE_OK;
}

/** @brief Solve X L^T = B in place for a Cholesky off-diagonal block. */
static datamunge_status right_lower_solve(
    const double* l, int64_t ldl, double* b, int64_t ldb, int64_t rows, int64_t m,
    const datamunge_nn_BlockOpsF64* ops) {
  if (m > linalg_block) {
    const int64_t mid = block_split(m);
    DATAMUNGE_TRY(right_lower_solve(l, ldl, b, ldb, rows, mid, ops));
    DATAMUNGE_TRY(ops->subtract_product(
        false, true, rows, m - mid, mid, b, ldb, l + mid * ldl, ldl, b + mid, ldb));
    return right_lower_solve(l + mid * ldl + mid, ldl, b + mid, ldb, rows, m - mid, ops);
  }
  const int64_t chunks = block_count(rows, linalg_block);
  RightSolve solve = {l, b, ldl, ldb, rows, m, ops};
  return chunks > 1 && rows >= block_count(leaf_split_flops, m * m)
             ? ops->run(chunks, right_solve_leaf, &solve)
             : right_solve_leaf(0, chunks, &solve);
}

/** @brief Update the blocks below the diagonal leaves of C -= A A^T. */
static datamunge_status syrk_off_diagonal(
    double* c, int64_t stride, const double* a, int64_t n, int64_t inner,
    const datamunge_nn_BlockOpsF64* ops) {
  if (n <= linalg_block)
    return DATAMUNGE_OK;
  const int64_t mid = block_split(n);
  DATAMUNGE_TRY(syrk_off_diagonal(c, stride, a, mid, inner, ops));
  DATAMUNGE_TRY(ops->subtract_product(
      false, true, n - mid, mid, inner, a + mid * stride, stride, a, stride, c + mid * stride, stride));
  return syrk_off_diagonal(c + mid * stride + mid, stride, a + mid * stride, n - mid, inner, ops);
}

/** @brief Shared matrix and dimensions for the independent diagonal product updates. */
typedef struct DiagonalUpdate {
  double* c;                           /**< Trailing Cholesky block. */
  const double* a;                     /**< Solved block to the left of C. */
  int64_t stride, order, inner;       /**< Common row stride, C order and product depth. */
  const datamunge_nn_BlockOpsF64* ops; /**< Synchronous execution kernels. */
} DiagonalUpdate;

/** @brief Update whole diagonal tiles of C; the upper triangle is scratch. */
static datamunge_status syrk_diag_tiles(int64_t first, int64_t end, void* data) {
  const DiagonalUpdate* update = data;
  const int64_t stride = update->stride;
  for (int64_t block = first; block < end; ++block) {
    const int64_t offset = block * linalg_block;
    const int64_t rows = min_index(linalg_block, update->order - offset);
    const double* a = update->a + offset * stride;
    double* c = update->c + offset * stride + offset;
    /* GEMM reads the strict upper part of this tile even though the factorization does not. */
    for (int64_t i = 0; i + 1 < rows; ++i)
      memset(c + i * stride + i + 1, 0, (size_t)(rows - i - 1) * sizeof *c);
    DATAMUNGE_TRY(update->ops->subtract_product(
        false, true, rows, rows, update->inner, a, stride, a, stride, c, stride));
  }
  return DATAMUNGE_OK;
}

/** @brief Lower-triangular product update, followed by independent diagonal tiles. */
static datamunge_status syrk_lower(
    double* c, int64_t stride, const double* a, int64_t n, int64_t inner,
    const datamunge_nn_BlockOpsF64* ops) {
  DATAMUNGE_TRY(syrk_off_diagonal(c, stride, a, n, inner, ops));
  DiagonalUpdate update = {c, a, stride, n, inner, ops};
  const int64_t blocks = block_count(n, linalg_block);
  return blocks > 1 && n * inner >= leaf_split_flops / linalg_block
             ? ops->run(blocks, syrk_diag_tiles, &update)
             : syrk_diag_tiles(0, blocks, &update);
}

/** @brief Factor the leading half, solve and update the trailing half, and recurse. */
static datamunge_status cholesky_recurse(
    double* a, int64_t stride, int64_t n, bool* positive, const datamunge_nn_BlockOpsF64* ops) {
  if (n <= linalg_block)
    return ops->cholesky_leaf(a, stride, n, positive);
  const int64_t mid = block_split(n);
  DATAMUNGE_TRY(cholesky_recurse(a, stride, mid, positive, ops));
  if (!*positive)
    return DATAMUNGE_OK;
  double* a21 = a + mid * stride;
  DATAMUNGE_TRY(right_lower_solve(a, stride, a21, stride, n - mid, mid, ops));
  DATAMUNGE_TRY(syrk_lower(a21 + mid, stride, a21, n - mid, mid, ops));
  return cholesky_recurse(a21 + mid, stride, n - mid, positive, ops);
}

datamunge_status datamunge_nn_cholesky_blocked_f64(
    const double* matrix, size_t n, double* lower, bool* positive,
    const datamunge_nn_BlockOpsF64* ops) {
  if (!positive || (n && (!matrix || !lower)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cholesky: missing matrix or output storage");
  if (!matrix_fits(n, n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cholesky: matrix extent");
  *positive = true;
  if (!n)
    return DATAMUNGE_OK;
  if (lower != matrix)
    for (size_t i = 0; i < n; ++i)
      memcpy(lower + i * n, matrix + i * n, (i + 1) * sizeof *lower);
  const datamunge_nn_BlockOpsF64 kernels = block_ops(ops);
  DATAMUNGE_TRY(cholesky_recurse(lower, (int64_t)n, (int64_t)n, positive, &kernels));
  if (*positive)
    for (size_t i = 0; i + 1 < n; ++i)
      memset(lower + i * n + i + 1, 0, (n - i - 1) * sizeof *lower);
  return DATAMUNGE_OK;
}

/** @brief Shared matrix, transposed panel workspace and permutation for blocked LU. */
typedef struct BlockLu {
  double *lu, *panel;                  /**< Packed factors and temporary transposed panel. */
  int64_t n, *perm;                    /**< Matrix order and user-visible row permutation. */
  int* parity;                         /**< Running permutation sign; zero at a singularity. */
  const datamunge_nn_BlockOpsF64* ops; /**< Synchronous execution kernels. */
} BlockLu;

/** @brief Transpose and factor one panel, then transpose its factors back. */
static datamunge_status blocked_factor_panel(const BlockLu* lu, int64_t start, int64_t* pivots) {
  const int64_t rows = lu->n - start, cols = min_index(linalg_block, rows);
  double* a = lu->lu + start * lu->n + start;
  DATAMUNGE_TRY(lu->ops->transpose(a, lu->n, lu->panel, rows, rows, cols));
  const Panel panel = {
      lu->panel, (size_t)rows, (size_t)cols, pivots, lu->perm + start, lu->parity,
      {NULL, NULL}, lu->ops};
  DATAMUNGE_TRY(panel_factor(&panel, 0, (size_t)cols));
  return *lu->parity ? lu->ops->transpose(lu->panel, rows, a, lu->n, cols, rows) : DATAMUNGE_OK;
}

/** @brief Work covered by the current panel's pivoting or triangular solve. */
typedef struct BlockLuColumns {
  const BlockLu* lu;    /**< Owning factorization. */
  int64_t start, stop;  /**< Current panel boundaries. */
  const int64_t* piv;   /**< Pivots local to the panel. */
  int64_t first, end;   /**< Columns outside the panel for this phase. */
} BlockLuColumns;

/** @brief Apply the current panel's swaps to a range of columns, in pivot order. */
static void lu_swap_columns(const BlockLuColumns* cols, int64_t first, int64_t end) {
  const int64_t n = cols->lu->n;
  for (int64_t j = 0; j < cols->stop - cols->start; ++j) {
    if (cols->piv[j] == j)
      continue;
    double* alt = cols->lu->lu + (cols->start + cols->piv[j]) * n;
    double* row = cols->lu->lu + (cols->start + j) * n;
    for (int64_t c = first; c < end; ++c)
      swap_double(row + c, alt + c);
  }
}

/** @brief Solve U12 = L11^-1 A12 for a range of packed columns. */
static void lu_solve_columns(const BlockLuColumns* cols, int64_t first, int64_t end) {
  const int64_t n = cols->lu->n;
  double* rows = cols->lu->lu + cols->start * n;
  cols->lu->ops->solve_rows(
      cols->stop - cols->start, end - first, rows + cols->start, n, 1, true, rows + first, n);
}

/** @brief Apply A22 -= L21 U12 to a range of packed columns. */
static datamunge_status lu_update_columns(const BlockLuColumns* cols, int64_t first, int64_t end) {
  const int64_t n = cols->lu->n;
  double* a = cols->lu->lu;
  return cols->lu->ops->subtract_product(
      false, false, n - cols->stop, end - first, cols->stop - cols->start,
      a + cols->stop * n + cols->start, n, a + cols->start * n + first, n,
      a + cols->stop * n + first, n);
}

/** @brief Task for the pivot phase, partitioned in aligned 64-column blocks. */
static datamunge_status lu_swap_task(int64_t first, int64_t end, void* data) {
  const BlockLuColumns* cols = data;
  lu_swap_columns(cols, cols->first + first * linalg_block,
                  min_index(cols->end, cols->first + end * linalg_block));
  return DATAMUNGE_OK;
}

/** @brief Task for the U12 solve phase, partitioned in aligned 64-column blocks. */
static datamunge_status lu_solve_task(int64_t first, int64_t end, void* data) {
  const BlockLuColumns* cols = data;
  lu_solve_columns(cols, cols->first + first * linalg_block,
                    min_index(cols->end, cols->first + end * linalg_block));
  return DATAMUNGE_OK;
}

/** @brief Run a phase on the current column range, using the pool for several blocks. */
static datamunge_status lu_column_phase(BlockLuColumns* cols, datamunge_nn_BlockTask task) {
  const int64_t blocks = block_count(cols->end - cols->first, linalg_block);
  if (!blocks)
    return DATAMUNGE_OK;
  return blocks == 1 ? task(0, 1, cols) : cols->lu->ops->run(blocks, task, cols);
}

/** @brief Look-ahead state shared by the next panel and disjoint trailing updates. */
typedef struct LuLookAhead {
  const BlockLuColumns* cols; /**< Current panel and pivots. */
  int64_t trailing, width;    /**< First trailing column and columns per task. */
  int64_t* next_pivots;        /**< Next panel pivots, written by task zero only. */
} LuLookAhead;

/** @brief Factor the prepared panel on task zero and finish trailing columns on other tasks. */
static datamunge_status lu_look_ahead(int64_t first, int64_t end, void* data) {
  const LuLookAhead* look = data;
  const BlockLuColumns* cols = look->cols;
  if (first == 0) {
    DATAMUNGE_TRY(blocked_factor_panel(cols->lu, cols->stop, look->next_pivots));
    ++first;
  }
  for (int64_t t = first; t < end; ++t) {
    const int64_t lo = look->trailing + (t - 1) * look->width;
    const int64_t hi = min_index(lo + look->width, cols->lu->n);
    lu_swap_columns(cols, lo, hi);
    lu_solve_columns(cols, lo, hi);
    DATAMUNGE_TRY(lu_update_columns(cols, lo, hi));
  }
  return DATAMUNGE_OK;
}

/** @brief Update the matrix after the current panel, overlapping the next panel when worthwhile. */
static datamunge_status lu_next_panel(BlockLuColumns* cols, int64_t* pivots) {
  const int64_t n = cols->lu->n, c1 = cols->stop;
  const int64_t c2 = min_index(n, c1 + linalg_block), rest = n - c2;
  int available = 1;
  if (rest >= 2 * linalg_block)
    DATAMUNGE_TRY(cols->lu->ops->threads(&available));
  const int64_t threads = available;
  if (threads <= 1) {
    cols->first = c1;
    cols->end = n;
    DATAMUNGE_TRY(lu_column_phase(cols, lu_swap_task));
    DATAMUNGE_TRY(lu_column_phase(cols, lu_solve_task));
    DATAMUNGE_TRY(lu_update_columns(cols, c1, n));
    return blocked_factor_panel(cols->lu, c1, pivots);
  }
  lu_swap_columns(cols, c1, c2);
  lu_solve_columns(cols, c1, c2);
  DATAMUNGE_TRY(lu_update_columns(cols, c1, c2));
  const int64_t blocks = min_index(4 * threads - 1, block_count(rest, linalg_block));
  const int64_t width = block_count(block_count(rest, blocks), linalg_block) * linalg_block;
  LuLookAhead look = {cols, c2, width, pivots};
  return cols->lu->ops->run(block_count(rest, width) + 1, lu_look_ahead, &look);
}

/** @brief Iterate across LU panels while retaining their pivots until all column tasks finish. */
static datamunge_status blocked_factor(const BlockLu* lu) {
  int64_t buffers[2][linalg_block];
  int current = 0;
  DATAMUNGE_TRY(blocked_factor_panel(lu, 0, buffers[current]));
  for (int64_t start = 0; start < lu->n && *lu->parity; start += linalg_block) {
    const int64_t stop = min_index(lu->n, start + linalg_block);
    BlockLuColumns cols = {lu, start, stop, buffers[current], 0, start};
    DATAMUNGE_TRY(lu_column_phase(&cols, lu_swap_task));
    if (stop == lu->n)
      break;
    current = 1 - current;
    DATAMUNGE_TRY(lu_next_panel(&cols, buffers[current]));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_lu_blocked_f64(
    double* lu, size_t n, int64_t* perm, int* parity, const datamunge_nn_BlockOpsF64* ops) {
  if (!parity || (n && (!lu || !perm)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "lu: missing matrix or factor storage");
  if (!matrix_fits(n, n))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "lu: matrix extent");
  *parity = 1;
  if (!n)
    return DATAMUNGE_OK;
  const size_t width = n < linalg_block ? n : linalg_block;
  double* panel = datamunge_alloc(n * width * sizeof *panel);
  if (!panel)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i)
    perm[i] = (int64_t)i;
  const datamunge_nn_BlockOpsF64 kernels = block_ops(ops);
  const BlockLu factor = {lu, panel, (int64_t)n, perm, parity, &kernels};
  const datamunge_status status = blocked_factor(&factor);
  datamunge_free(panel);
  return status;
}

enum {
  CHOLESKY_BLOCKED_MIN = 65,
  LU_BLOCKED_MIN = 96,
  TRI_SOLVE_BLOCKED_MIN = 16,
  HOUSEHOLDER_QR_MIN = 48,
  HOUSEHOLDER_EIGH_MIN = 24,
  HOUSEHOLDER_EIGH_VALUES_MIN = 16,
  HOUSEHOLDER_SVD_MIN = 16,
};

/** @brief Configure a blocked call, with portable defaults when no hooks are supplied. */
static datamunge_nn_BlockOpsF64 dispatch_block_ops(const datamunge_nn_LinalgOps* ops) {
  return ops ? ops->blocked() : (datamunge_nn_BlockOpsF64){0};
}

datamunge_status datamunge_nn_qr_dispatch(
    const double* a, double* q, double* r, int64_t m, int64_t n, bool full,
    const datamunge_nn_LinalgOps* ops) {
  const int64_t smaller = m < n ? m : n;
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_QR, smaller)) {
    bool done;
    DATAMUNGE_TRY(datamunge_nn_lapack_qr(a, q, r, m, n, full, &done));
    if (done)
      return DATAMUNGE_OK;
  }
#endif
  if (smaller >= HOUSEHOLDER_QR_MIN)
    return ops ? ops->qr(a, q, r, m, n, full)
               : datamunge_nn_qr_householder_f64(a, q, r, m, n, full, NULL);
  return datamunge_nn_qr_f64(a, (size_t)m, (size_t)n, full, q, r);
}

datamunge_status datamunge_nn_eigh_dispatch(
    const double* a, double* e, double* v, int64_t n, const datamunge_nn_LinalgOps* ops) {
  bool done = false;
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(v ? DATAMUNGE_NN_LAPACK_EIGH : DATAMUNGE_NN_LAPACK_EIGH_VALUES, n))
    DATAMUNGE_TRY(datamunge_nn_lapack_eigh(a, e, v, n, &done));
#endif
  if (!done) {
    if (n < (v ? HOUSEHOLDER_EIGH_MIN : HOUSEHOLDER_EIGH_VALUES_MIN))
      return datamunge_nn_eigh_f64(a, (size_t)n, e, v);
    DATAMUNGE_TRY(ops ? ops->eigh(a, e, v, n)
                     : datamunge_nn_eigh_householder_f64(a, e, v, n, 1, NULL));
  }
  if (v)
    datamunge_nn_eigh_normalize_f64(v, (size_t)n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_svd_dispatch(
    const double* a, double* s, double* u, double* v, int64_t m, int64_t n, bool full,
    const datamunge_nn_LinalgOps* ops) {
  const int64_t smaller = m < n ? m : n;
  bool done = false;
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(u ? DATAMUNGE_NN_LAPACK_SVD : DATAMUNGE_NN_LAPACK_SVD_VALUES, smaller))
    DATAMUNGE_TRY(datamunge_nn_lapack_svd(a, s, u, v, m, n, full, &done));
#endif
  if (!done) {
    if (smaller < HOUSEHOLDER_SVD_MIN)
      return datamunge_nn_svd_f64(a, (size_t)m, (size_t)n, full, s, u, v);
    DATAMUNGE_TRY(ops ? ops->svd(a, s, u, v, m, n, full)
                     : datamunge_nn_svd_householder_f64(a, s, u, v, m, n, full, 1, NULL));
  }
  if (u)
    datamunge_nn_svd_normalize_f64(u, v, (size_t)m, (size_t)n, full);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_eig_dispatch(
    const double* a, double* er, double* ei, double* vr, double* vi, int64_t n) {
  return eig_driver(a, (size_t)n, er, ei, vr, vi, true);
}

datamunge_status datamunge_nn_cholesky_dispatch(
    const double* a, double* l, int64_t n, bool* positive, const datamunge_nn_LinalgOps* ops) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_CHOLESKY, n)) {
    *positive = datamunge_nn_lapack_cholesky(a, l, n);
    return DATAMUNGE_OK;
  }
#endif
  const size_t order = (size_t)n;
  if (!order) {
    *positive = true;
    return DATAMUNGE_OK;
  }
  if (n > 0 && n < CHOLESKY_BLOCKED_MIN) {
    memset(l, 0, order * order * sizeof *l);
    if (ops)
      return ops->cholesky_leaf(a, n, l, n, n, positive);
    double* work = datamunge_alloc(order * order * sizeof *work);
    if (!work)
      return DATAMUNGE_NO_MEMORY;
    const datamunge_status status =
        datamunge_nn_cholesky_lower_work_f64(a, order, l, order, order, work, positive);
    datamunge_free(work);
    return status;
  }
  const datamunge_nn_BlockOpsF64 blocked = dispatch_block_ops(ops);
  return datamunge_nn_cholesky_blocked_f64(a, order, l, positive, &blocked);
}

datamunge_status datamunge_nn_triangular_solve_dispatch(
    const double* a, const double* b, double* x, int64_t n, int64_t k, bool lower, bool adjoint,
    const datamunge_nn_LinalgOps* ops) {
#if defined(DATAMUNGE_HAVE_CBLAS) || (defined(DATAMUNGE_HAVE_LAPACK) && !defined(__APPLE__))
  // Auto uses the built-in dot and axpy paths for a single right-hand side.
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_TRSM, n) && k > 0 &&
      (k > 1 || datamunge_nn_linalg_backend_get() == DATAMUNGE_NN_LINALG_LAPACK)) {
    datamunge_nn_lapack_trsm(a, b, x, n, k, lower, adjoint);
    return DATAMUNGE_OK;
  }
#endif
  if (n >= TRI_SOLVE_BLOCKED_MIN && k >= 4) {
    const datamunge_nn_BlockOpsF64 blocked = dispatch_block_ops(ops);
    return datamunge_nn_triangular_solve_blocked_f64(
        a, b, x, (size_t)n, (size_t)k, lower, adjoint, false, &blocked);
  }
  return datamunge_nn_triangular_solve_f64(
      a, b, x, (size_t)n, (size_t)k, lower, adjoint, false,
      ops && k == 1 && !adjoint ? ops->solve_dot(n) : NULL);
}

/** @brief Owned in-house LU data, or provider factors for a broadcast solve. */
struct datamunge_nn_SharedLu {
  int64_t n;
  bool adjoint;
  double* lu;
  int64_t* permutation;
  int sign;
#if defined(DATAMUNGE_HAVE_LAPACK)
  datamunge_nn_LapackLu* lapack;
#endif
};

/** @brief Release any buffers initialized by the factorization. */
static void clear_lu(datamunge_nn_SharedLu* factors) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  datamunge_nn_lapack_lu_free(factors->lapack);
#endif
  datamunge_free(factors->permutation);
  datamunge_free(factors->lu);
}

/** @brief Prepare the in-house factors of the matrix or its transpose. */
static datamunge_status factor_lu(
    datamunge_nn_SharedLu* factors, const double* a, int64_t n, bool adjoint,
    const datamunge_nn_LinalgOps* ops) {
  const size_t order = (size_t)n;
  factors->n = n;
  if (!order) {
    factors->sign = 1;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(solve_extent(order, 0));
  factors->lu = datamunge_alloc(order * order * sizeof *a);
  factors->permutation = datamunge_alloc(order * sizeof *factors->permutation);
  if (!factors->lu || !factors->permutation)
    return DATAMUNGE_NO_MEMORY;
  if (adjoint)
    DATAMUNGE_TRY(datamunge_nn_transpose_into_f64(a, n, factors->lu, n, n, n));
  else
    memcpy(factors->lu, a, order * order * sizeof *a);
  if (n >= LU_BLOCKED_MIN) {
    const datamunge_nn_BlockOpsF64 blocked = dispatch_block_ops(ops);
    return datamunge_nn_lu_blocked_f64(factors->lu, order, factors->permutation, &factors->sign, &blocked);
  }
  return datamunge_nn_lu_factor_f64(factors->lu, factors->permutation, order, &factors->sign);
}

/** @brief Solve with in-house factors, blocking the two substitutions for wide inputs. */
static datamunge_status solve_lu(
    const datamunge_nn_SharedLu* factors, const double* b, double* x, int64_t k,
    const datamunge_nn_LinalgOps* ops) {
  const int64_t n = factors->n;
  const size_t order = (size_t)n, cols = (size_t)k;
  if (n >= TRI_SOLVE_BLOCKED_MIN && k >= 4) {
    const datamunge_nn_BlockOpsF64 blocked = dispatch_block_ops(ops);
    DATAMUNGE_TRY(datamunge_nn_lu_permute_f64(factors->permutation, b, x, order, cols));
    DATAMUNGE_TRY(datamunge_nn_triangular_solve_blocked_f64(
        factors->lu, x, x, order, cols, true, false, true, &blocked));
    return datamunge_nn_triangular_solve_blocked_f64(
        factors->lu, x, x, order, cols, false, false, false, &blocked);
  }
  return datamunge_nn_lu_solve_factored_f64(
      factors->lu, factors->permutation, b, x, order, cols, ops && k == 1 ? ops->solve_dot(n) : NULL);
}

datamunge_status datamunge_nn_lu_solve_dispatch(
    const double* a, const double* b, double* x, int64_t n, int64_t k, bool adjoint, bool* solved,
    const datamunge_nn_LinalgOps* ops) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_LU, n))
    return datamunge_nn_lapack_solve(a, b, x, n, k, adjoint, solved);
#endif
  datamunge_nn_SharedLu factors = {0};
  datamunge_status status = factor_lu(&factors, a, n, adjoint, ops);
  *solved = factors.sign != 0;
  if (status == DATAMUNGE_OK && *solved)
    status = solve_lu(&factors, b, x, k, ops);
  clear_lu(&factors);
  return status;
}

datamunge_status datamunge_nn_lu_det_dispatch(
    const double* a, int64_t n, double* sign, double* logabs, double* det,
    const datamunge_nn_LinalgOps* ops) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_LU, n))
    return datamunge_nn_lapack_determinant(a, n, sign, logabs, det);
#endif
  datamunge_nn_SharedLu factors = {0};
  const datamunge_status status = factor_lu(&factors, a, n, false, ops);
  if (status == DATAMUNGE_OK) {
    const datamunge_nn_DeterminantF64 result =
        datamunge_nn_lu_determinant_f64(factors.lu, (size_t)n, factors.sign);
    *sign = result.sign;
    *logabs = result.logabs;
    *det = result.value;
  }
  clear_lu(&factors);
  return status;
}

datamunge_status datamunge_nn_shared_lu(
    const double* a, int64_t n, bool adjoint, datamunge_nn_SharedLu** out,
    const datamunge_nn_LinalgOps* ops) {
  *out = NULL;
  datamunge_nn_SharedLu* factors = datamunge_calloc(1, sizeof *factors);
  if (!factors)
    return DATAMUNGE_NO_MEMORY;
  datamunge_status status;
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (datamunge_nn_use_lapack(DATAMUNGE_NN_LAPACK_LU, n)) {
    factors->n = n;
    factors->adjoint = adjoint;
    status = datamunge_nn_lapack_lu(a, n, &factors->lapack);
    factors->sign = factors->lapack != NULL;
  } else
#endif
    status = factor_lu(factors, a, n, adjoint, ops);
  if (status == DATAMUNGE_OK && factors->sign)
    *out = factors;
  else
    datamunge_nn_shared_lu_free(factors);
  return status;
}

void datamunge_nn_shared_lu_free(datamunge_nn_SharedLu* factors) {
  if (factors) {
    clear_lu(factors);
    datamunge_free(factors);
  }
}

size_t datamunge_nn_shared_lu_scratch(const datamunge_nn_SharedLu* factors, int64_t k) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (factors->lapack)
    return (size_t)factors->n * (size_t)k;
#else
  (void)factors;
  (void)k;
#endif
  return 0;
}

datamunge_status datamunge_nn_shared_lu_apply(
    const datamunge_nn_SharedLu* factors, const double* b, double* x, double* scratch, int64_t k,
    bool* solved, const datamunge_nn_LinalgOps* ops) {
#if defined(DATAMUNGE_HAVE_LAPACK)
  if (factors->lapack) {
    *solved = datamunge_nn_lapack_lu_apply(factors->lapack, b, x, scratch, k, factors->adjoint);
    return DATAMUNGE_OK;
  }
#else
  (void)scratch;
#endif
  *solved = true;
  return solve_lu(factors, b, x, k, ops);
}
