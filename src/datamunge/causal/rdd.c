/** @file rdd.c
 *  @brief Local polynomial regression discontinuity estimates, MSE-optimal bandwidths and the McCrary
 *         density test (C port of rdd.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/rdd.h>
#include <datamunge/random/distributions.h>

#include <float.h>
#include <stdint.h>
#include <string.h>

/* ------------------------------------------------------------------ arena */

/* Every allocation of one call is recorded here and released together. */
typedef struct Arena {
  void** blocks;
  size_t count, cap;
} Arena;

static void arena_release(Arena* a) {
  for (size_t i = 0; i < a->count; ++i) datamunge_free(a->blocks[i]);
  datamunge_free(a->blocks);
  memset(a, 0, sizeof *a);
}

/* Zeroed block of count * size bytes (at least one byte), or NULL. */
static void* arena_calloc(Arena* a, size_t count, size_t size) {
  if (size && count > SIZE_MAX / size) return NULL;
  if (a->count == a->cap) {
    const size_t cap = a->cap ? 2 * a->cap : 32;
    void** b = (void**)datamunge_realloc(a->blocks, cap * sizeof(void*));
    if (!b) return NULL;
    a->blocks = b;
    a->cap = cap;
  }
  void* p = datamunge_calloc(count ? count : 1, size ? size : 1);
  if (p) a->blocks[a->count++] = p;
  return p;
}

#define OOM() datamunge_error(DATAMUNGE_NO_MEMORY, "regression_discontinuity: out of memory")
#define ALLOC(var, a, count, type)                              \
  do {                                                          \
    (var) = (type*)arena_calloc((a), (count), sizeof(type));    \
    if (!(var)) return OOM();                                   \
  } while (0)

/* ------------------------------------------------------------------ tables */

typedef struct Table {
  size_t rows, cols;
  double* v;
} Table;

#define AT(t, i, j) ((t).v[(i) * (t).cols + (j)])

static datamunge_status table(Arena* a, size_t r, size_t c, Table* out) {
  out->rows = r;
  out->cols = c;
  out->v = NULL;
  if (c && r > SIZE_MAX / c) return OOM();
  ALLOC(out->v, a, r * c, double);
  return DATAMUNGE_OK;
}

static datamunge_status table_copy(Arena* a, const Table* t, Table* out) {
  DATAMUNGE_TRY(table(a, t->rows, t->cols, out));
  if (t->rows != 0 && t->cols != 0) memcpy(out->v, t->v, t->rows * t->cols * sizeof(double));
  return DATAMUNGE_OK;
}

/* Observations on one side of the cutoff, sorted by the running variable; d(i, m) = d[i * dstride + m]. */
typedef struct Side {
  const double* x;
  size_t n;
  const double* d;
  size_t dcols, dstride;
  const size_t* dups;
  const size_t* dupsid;
} Side;

#define D(s, i, m) ((s)->d[(i) * (s)->dstride + (m)])

static double kernel_weight(double x, double c, double h, datamunge_causal_RdKernel kernel) {
  const double u = (x - c) / h, a = fabs(u);
  if (a > 1) return 0.0;
  switch (kernel) {
    case DATAMUNGE_CAUSAL_RD_EPANECHNIKOV:
      return 0.75 * (1 - u * u) / h;
    case DATAMUNGE_CAUSAL_RD_UNIFORM:
      return 0.5 / h;
    case DATAMUNGE_CAUSAL_RD_TRIANGULAR:
      break;
  }
  return (1 - a) / h;
}

static double pilot_constant(datamunge_causal_RdKernel kernel) {
  switch (kernel) {
    case DATAMUNGE_CAUSAL_RD_EPANECHNIKOV:
      return 2.34;
    case DATAMUNGE_CAUSAL_RD_UNIFORM:
      return 1.843;
    case DATAMUNGE_CAUSAL_RD_TRIANGULAR:
      break;
  }
  return 2.576;
}

/* Gauss-Jordan inverse of the square matrix a (overwritten). */
static datamunge_status invert(Arena* ar, Table a, Table* out) {
  const size_t k = a.rows;
  Table inv;
  DATAMUNGE_TRY(table(ar, k, k, &inv));
  for (size_t i = 0; i < k; ++i) AT(inv, i, i) = 1;
  double scale = 0;
  for (size_t i = 0; i < k * k; ++i) {
    const double e = fabs(a.v[i]);
    scale = scale < e ? e : scale;
  }
  for (size_t col = 0; col < k; ++col) {
    size_t piv = col;
    for (size_t r = col + 1; r < k; ++r)
      if (fabs(AT(a, r, col)) > fabs(AT(a, piv, col))) piv = r;
    if (!(fabs(AT(a, piv, col)) > 1e-14 * scale))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "regression_discontinuity: singular local polynomial fit "
                             "(too few distinct running-variable values in a bandwidth)");
    for (size_t j = 0; j < k; ++j) {
      double t = AT(a, col, j);
      AT(a, col, j) = AT(a, piv, j);
      AT(a, piv, j) = t;
      t = AT(inv, col, j);
      AT(inv, col, j) = AT(inv, piv, j);
      AT(inv, piv, j) = t;
    }
    const double p = AT(a, col, col);
    for (size_t j = 0; j < k; ++j) {
      AT(a, col, j) /= p;
      AT(inv, col, j) /= p;
    }
    for (size_t r = 0; r < k; ++r) {
      if (r == col) continue;
      const double f = AT(a, r, col);
      for (size_t j = 0; j < k; ++j) {
        AT(a, r, j) -= f * AT(a, col, j);
        AT(inv, r, j) -= f * AT(inv, col, j);
      }
    }
  }
  *out = inv;
  return DATAMUNGE_OK;
}

static datamunge_status rows_within(Arena* a, const Side* s, double c, double h, datamunge_causal_RdKernel kernel,
                                    size_t** rows, size_t* count) {
  size_t* r;
  ALLOC(r, a, s->n, size_t);
  size_t m = 0;
  for (size_t i = 0; i < s->n; ++i)
    if (kernel_weight(s->x[i], c, h, kernel) > 0) r[m++] = i;
  *rows = r;
  *count = m;
  return DATAMUNGE_OK;
}

static datamunge_status design(Arena* a, const Side* s, const size_t* rows, size_t nr, double c, int order,
                               Table* out) {
  DATAMUNGE_TRY(table(a, nr, (size_t)order + 1, out));
  for (size_t i = 0; i < nr; ++i) {
    double p = 1;
    for (size_t j = 0; j < out->cols; ++j, p *= s->x[rows[i]] - c) AT(*out, i, j) = p;
  }
  return DATAMUNGE_OK;
}

static datamunge_status inverse_gram(Arena* a, const Table* r, const double* w, Table* out) {
  Table g = {0, 0, NULL};
  DATAMUNGE_TRY(table(a, r->cols, r->cols, &g));
  for (size_t i = 0; i < r->rows; ++i)
    for (size_t p = 0; p < r->cols; ++p)
      for (size_t q = 0; q < r->cols; ++q) AT(g, p, q) += w[i] * AT(*r, i, p) * AT(*r, i, q);
  return invert(a, g, out);
}

static datamunge_status solve_weighted(Arena* ar, const Table* inv, const Table* x, const Side* s,
                                       const size_t* rows, size_t nr, Table* out) {
  Table xd = {0, 0, NULL};
  DATAMUNGE_TRY(table(ar, x->cols, s->dcols, &xd));
  DATAMUNGE_TRY(table(ar, x->cols, s->dcols, out));
  for (size_t i = 0; i < nr; ++i)
    for (size_t a = 0; a < x->cols; ++a)
      for (size_t m = 0; m < s->dcols; ++m) AT(xd, a, m) += AT(*x, i, a) * D(s, rows[i], m);
  for (size_t a = 0; a < x->cols; ++a)
    for (size_t m = 0; m < s->dcols; ++m)
      for (size_t b = 0; b < x->cols; ++b) AT(*out, a, m) += AT(*inv, a, b) * AT(xd, b, m);
  return DATAMUNGE_OK;
}

static datamunge_status weighted(Arena* a, const Table* r, const double* w, Table* out) {
  DATAMUNGE_TRY(table_copy(a, r, out));
  for (size_t i = 0; i < r->rows; ++i)
    for (size_t j = 0; j < r->cols; ++j) AT(*out, i, j) *= w[i];
  return DATAMUNGE_OK;
}

typedef struct LocalFit {
  size_t* rows;
  size_t nr;
  Table r;
  double* w;
  Table inv_gram;
  Table beta;
} LocalFit;

static datamunge_status fit_local(Arena* a, const Side* s, double c, double h, int order,
                                  datamunge_causal_RdKernel kernel, LocalFit* f) {
  DATAMUNGE_TRY(rows_within(a, s, c, h, kernel, &f->rows, &f->nr));
  DATAMUNGE_TRY(design(a, s, f->rows, f->nr, c, order, &f->r));
  ALLOC(f->w, a, f->nr, double);
  for (size_t i = 0; i < f->nr; ++i) f->w[i] = kernel_weight(s->x[f->rows[i]], c, h, kernel);
  DATAMUNGE_TRY(inverse_gram(a, &f->r, f->w, &f->inv_gram));
  Table xw;
  DATAMUNGE_TRY(weighted(a, &f->r, f->w, &xw));
  return solve_weighted(a, &f->inv_gram, &xw, s, f->rows, f->nr, &f->beta);
}

static datamunge_status residuals(Arena* a, const Side* s, const size_t* rows, size_t n, const Table* r,
                                  const double* w, const Table* inv_gram, const Table* beta,
                                  datamunge_causal_RdVariance variance, int matches, Table* res) {
  const size_t dim = s->dcols;
  DATAMUNGE_TRY(table(a, n, dim, res));
  if (variance == DATAMUNGE_CAUSAL_RD_NEAREST_NEIGHBOR) {
    const size_t mt = (size_t)matches, nm1 = n - 1;
    const size_t limit = nm1 < mt ? nm1 : mt;
    for (size_t pos = 0; pos < n; ++pos) {
      const size_t i = rows[pos];
      size_t rpos = s->dups[i] - s->dupsid[i], lpos = s->dupsid[i] - 1;
      while (lpos + rpos < limit) {
        const bool no_left = pos <= lpos, no_right = pos + rpos + 1 >= n;
        if (no_left)
          rpos += s->dups[rows[pos + rpos + 1]];
        else if (no_right)
          lpos += s->dups[rows[pos - lpos - 1]];
        else {
          const double dl = s->x[i] - s->x[rows[pos - lpos - 1]];
          const double dr = s->x[rows[pos + rpos + 1]] - s->x[i];
          if (dl > dr)
            rpos += s->dups[rows[pos + rpos + 1]];
          else if (dl < dr)
            lpos += s->dups[rows[pos - lpos - 1]];
          else {
            rpos += s->dups[rows[pos + rpos + 1]];
            lpos += s->dups[rows[pos - lpos - 1]];
          }
        }
      }
      const size_t lo = pos - (lpos < pos ? lpos : pos);
      const size_t hi = pos + rpos < n - 1 ? pos + rpos : n - 1;
      const double ji = (double)(hi - lo);
      for (size_t m = 0; m < dim; ++m) {
        double sum = 0;
        for (size_t k = lo; k <= hi; ++k) sum += D(s, rows[k], m);
        sum -= D(s, i, m);
        AT(*res, pos, m) = sqrt(ji / (ji + 1)) * (D(s, i, m) - sum / ji);
      }
    }
    return DATAMUNGE_OK;
  }
  const double k = (double)r->cols;
  for (size_t pos = 0; pos < n; ++pos) {
    double scale = 1;
    if (variance == DATAMUNGE_CAUSAL_RD_HC1)
      scale = sqrt((double)n / ((double)n - k));
    else if (variance == DATAMUNGE_CAUSAL_RD_HC2 || variance == DATAMUNGE_CAUSAL_RD_HC3) {
      double hii = 0;
      for (size_t p = 0; p < r->cols; ++p)
        for (size_t q = 0; q < r->cols; ++q) hii += AT(*r, pos, p) * AT(*inv_gram, p, q) * AT(*r, pos, q);
      hii *= w[pos];
      scale = variance == DATAMUNGE_CAUSAL_RD_HC2 ? 1 / sqrt(1 - hii) : 1 / (1 - hii);
    }
    for (size_t m = 0; m < dim; ++m) {
      double fitted = 0;
      for (size_t p = 0; p < r->cols; ++p) fitted += AT(*r, pos, p) * AT(*beta, p, m);
      AT(*res, pos, m) = scale * (D(s, rows[pos], m) - fitted);
    }
  }
  return DATAMUNGE_OK;
}

/* Entry [j, j] of inv * (sum_i (combo' e_i)^2 X_i X_i') * inv. */
static double sandwich(const Table* inv, const Table* x, const Table* res, const double* combo, size_t j) {
  double v = 0;
  for (size_t i = 0; i < x->rows; ++i) {
    double e = 0, a = 0;
    for (size_t m = 0; m < res->cols; ++m) e += combo[m] * AT(*res, i, m);
    for (size_t b = 0; b < x->cols; ++b) a += AT(*inv, j, b) * AT(*x, i, b);
    v += e * e * a * a;
  }
  return v;
}

typedef struct BwConstants {
  double v, b, r, rate;
} BwConstants;

static datamunge_status bw_constants(Arena* a, const Side* s, double c, int o, int nu, int ob, double hv, double hb,
                                     double scale, const datamunge_causal_RdOptions* opt, BwConstants* out) {
  LocalFit fv, fb;
  DATAMUNGE_TRY(fit_local(a, s, c, hv, o, opt->kernel, &fv));
  const size_t inu = (size_t)nu;
  double combo[2] = {1.0, 0.0};
  if (s->dcols == 2) {
    const double ty = AT(fv.beta, inu, 0), tt = AT(fv.beta, inu, 1);
    combo[0] = 1 / tt;
    combo[1] = -ty / (tt * tt);
  }
  Table xv, rv;
  DATAMUNGE_TRY(weighted(a, &fv.r, fv.w, &xv));
  DATAMUNGE_TRY(residuals(a, s, fv.rows, fv.nr, &fv.r, fv.w, &fv.inv_gram, &fv.beta, opt->variance, opt->matches, &rv));
  const double vv = sandwich(&fv.inv_gram, &xv, &rv, combo, inu);
  double* mom;
  ALLOC(mom, a, xv.cols, double);
  for (size_t i = 0; i < xv.rows; ++i) {
    const double u = pow((s->x[fv.rows[i]] - c) / hv, (double)(o + 1));
    for (size_t p = 0; p < xv.cols; ++p) mom[p] += AT(xv, i, p) * u;
  }
  double bconst = 0;
  for (size_t p = 0; p < xv.cols; ++p) bconst += AT(fv.inv_gram, inu, p) * mom[p];
  bconst *= pow(hv, (double)nu);
  DATAMUNGE_TRY(fit_local(a, s, c, hb, ob, opt->kernel, &fb));
  const size_t ib = (size_t)o + 1;
  double bwreg = 0;
  if (scale > 0) {
    Table rb, xb;
    DATAMUNGE_TRY(residuals(a, s, fb.rows, fb.nr, &fb.r, fb.w, &fb.inv_gram, &fb.beta, opt->variance, opt->matches, &rb));
    DATAMUNGE_TRY(weighted(a, &fb.r, fb.w, &xb));
    bwreg = 3 * bconst * bconst * sandwich(&fb.inv_gram, &xb, &rb, combo, ib);
  }
  double lead = 0;
  for (size_t m = 0; m < s->dcols; ++m) lead += combo[m] * AT(fb.beta, ib, m);
  out->b = sqrt(2.0 * (o + 1 - nu)) * bconst * lead;
  out->v = (2.0 * nu + 1) * pow(hv, (double)(2 * nu + 1)) * vv;
  out->r = scale * 2.0 * (o + 1 - nu) * bwreg;
  out->rate = 1.0 / (2.0 * o + 3);
  return DATAMUNGE_OK;
}

/* R's type-2 sample quantile of an ascending sample. */
static double quantile_type2(const double* sorted, size_t size, double p) {
  const double np = (double)size * p;
  const double j = floor(np + 4 * DBL_EPSILON * np);
#define QAT(k)                                                               \
  sorted[(size_t)((k) < 1.0 ? 1.0 : ((double)size < (k) ? (double)size : (k))) - 1]
  if (fabs(np - j) <= 4 * DBL_EPSILON * np) return 0.5 * (QAT(j) + QAT(j + 1));
  return QAT(j + 1);
#undef QAT
}

typedef struct Prepared {
  Side left, right;
  double* x;
  size_t n;
  int p, q;
} Prepared;

/* Stable merge sort of indices by key[index] ascending. */
static void sort_by_key(size_t* o, size_t* tmp, size_t n, const double* key) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = key[o[j]] < key[o[i]] ? o[j++] : o[i++];
      while (i < mid) tmp[k++] = o[i++];
      while (j < hi) tmp[k++] = o[j++];
    }
    memcpy(o, tmp, n * sizeof(size_t));
    if (width > SIZE_MAX / 2) break;
  }
}

static datamunge_status fill_side(Arena* a, Side* s, const size_t* idx, size_t count, const double* running,
                                  const double* outcome, const double* treatment, size_t dim) {
  double *x, *d;
  size_t *dups, *dupsid;
  ALLOC(x, a, count, double);
  ALLOC(d, a, count * dim, double);
  ALLOC(dups, a, count, size_t);
  ALLOC(dupsid, a, count, size_t);
  for (size_t k = 0; k < count; ++k) {
    x[k] = running[idx[k]];
    d[k * dim] = outcome[idx[k]];
    if (dim == 2) d[k * dim + 1] = treatment[idx[k]];
  }
  for (size_t p = 0; p < count;) {
    size_t q = p;
    while (q < count && x[q] == x[p]) ++q;
    for (size_t k = p; k < q; ++k) {
      dups[k] = q - p;
      dupsid[k] = k - p + 1;
    }
    p = q;
  }
  s->x = x;
  s->n = count;
  s->d = d;
  s->dcols = s->dstride = dim;
  s->dups = dups;
  s->dupsid = dupsid;
  return DATAMUNGE_OK;
}

static datamunge_status prepare(Arena* a, const double* outcome, size_t outcome_count, const double* running,
                                size_t n, const double* treatment, size_t treatment_count,
                                const datamunge_causal_RdOptions* o, Prepared* out) {
  const bool fuzzy = treatment_count != 0;
  if (outcome_count != n || (fuzzy && treatment_count != n))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: input sizes differ");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(outcome[i]) || !isfinite(running[i]) || (fuzzy && !isfinite(treatment[i])))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: inputs must be finite");
  out->p = o->order;
  out->q = o->bias_order < 0 ? o->order + 1 : o->bias_order;
  if (out->p < 0 || out->q <= out->p || o->derivative < 0 || o->derivative > out->p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "regression_discontinuity: need 0 <= derivative <= order < bias_order");
  if (o->matches < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: matches must be at least 1");
  if (!(o->confidence > 0 && o->confidence < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: confidence must be in (0, 1)");
  if (!isfinite(o->cutoff))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: cutoff must be finite");
  size_t *order, *tmp, *li, *ri;
  ALLOC(order, a, n, size_t);
  ALLOC(tmp, a, n, size_t);
  ALLOC(li, a, n, size_t);
  ALLOC(ri, a, n, size_t);
  ALLOC(out->x, a, n, double);
  out->n = n;
  for (size_t i = 0; i < n; ++i) order[i] = i;
  sort_by_key(order, tmp, n, running);
  const size_t dim = fuzzy ? 2 : 1;
  size_t nl = 0, nr = 0;
  for (size_t k = 0; k < n; ++k) {
    const size_t i = order[k];
    out->x[k] = running[i];
    if (running[i] < o->cutoff)
      li[nl++] = i;
    else
      ri[nr++] = i;
  }
  DATAMUNGE_TRY(fill_side(a, &out->left, li, nl, running, outcome, treatment, dim));
  DATAMUNGE_TRY(fill_side(a, &out->right, ri, nr, running, outcome, treatment, dim));
  const size_t need = (size_t)out->q + 2;
  if (nl < need || nr < need)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "regression_discontinuity: too few observations on a side of the cutoff");
  return DATAMUNGE_OK;
}

static size_t distinct(const double* x, size_t n) {
  size_t m = 0;
  for (size_t i = 0; i < n; ++i) m += i == 0 || x[i] != x[i - 1];
  return m;
}

static double column_spread(const Side* s, size_t m) {
  double mean = 0, ss = 0;
  for (size_t i = 0; i < s->n; ++i) mean += D(s, i, m) / (double)s->n;
  for (size_t i = 0; i < s->n; ++i) ss += (D(s, i, m) - mean) * (D(s, i, m) - mean);
  return ss;
}

static double dmin(double a, double b) { return b < a ? b : a; } /* std::min(a, b) */
static double dmax(double a, double b) { return a < b ? b : a; } /* std::max(a, b) */

static datamunge_status select_bandwidths(Arena* a, const Prepared* prep, const datamunge_causal_RdOptions* o,
                                          datamunge_causal_RdBandwidths* out) {
  const double c = o->cutoff;
  Side left = prep->left, right = prep->right;
  if (left.dcols == 2 && (o->sharp_bandwidth || column_spread(&left, 1) == 0 || column_spread(&right, 1) == 0)) {
    left.dcols = 1;
    right.dcols = 1;
  }
  const double* x = prep->x;
  const double n = (double)prep->n;
  double mean = 0, ss = 0;
  for (size_t i = 0; i < prep->n; ++i) mean += x[i] / n;
  for (size_t i = 0; i < prep->n; ++i) ss += (x[i] - mean) * (x[i] - mean);
  const double sd = sqrt(ss / (n - 1));
  const double iqr = quantile_type2(x, prep->n, 0.75) - quantile_type2(x, prep->n, 0.25);
  const double spread = dmin(sd, iqr / 1.349);
  datamunge_causal_RdBandwidths r;
  memset(&r, 0, sizeof r);
  r.distinct_left = distinct(left.x, left.n);
  r.distinct_right = distinct(right.x, right.n);
  double count = n;
  double bw_min = 0;
  if (o->mass_point_adjust) {
    count = (double)(r.distinct_left + r.distinct_right);
    const double mass_l = 1 - (double)r.distinct_left / (double)left.n;
    const double mass_r = 1 - (double)r.distinct_right / (double)right.n;
    r.mass_points = mass_l >= 0.2 || mass_r >= 0.2;
    if (r.mass_points) {
      /* The 10th closest distinct value on each side (or the farthest when fewer). */
      size_t cl = 0, cr = 0;
      double ml_v = 0, mr_v = 0;
      for (size_t i = left.n; i-- > 0;)
        if (cl == 0 || left.x[i] != ml_v) {
          if (cl < 10) ml_v = left.x[i];
          if (cl < 10) ++cl;
          else break;
        }
      for (size_t i = 0; i < right.n; ++i)
        if (cr == 0 || right.x[i] != mr_v) {
          if (cr < 10) mr_v = right.x[i];
          if (cr < 10) ++cr;
          else break;
        }
      const double ml = fabs(ml_v - c) + 1e-8;
      const double mr = fabs(mr_v - c) + 1e-8;
      bw_min = dmax(ml, mr);
    }
  }
  const double bw_max = dmax(fabs(c - x[0]), fabs(c - x[prep->n - 1]));
  double pilot = pilot_constant(o->kernel) * spread * pow(count, -0.2);
  pilot = dmax(dmin(pilot, bw_max), bw_min);
  const double range_l = fabs(c - left.x[0]), range_r = fabs(c - right.x[right.n - 1]);
  const int p = prep->p, q = prep->q;
  BwConstants cl, cr, bl, br, hl, hr;
  DATAMUNGE_TRY(bw_constants(a, &left, c, q + 1, q + 1, q + 2, pilot, range_l, 0, o, &cl));
  DATAMUNGE_TRY(bw_constants(a, &right, c, q + 1, q + 1, q + 2, pilot, range_r, 0, o, &cr));
  double d = pow((cl.v + cr.v) / ((cr.b - cl.b) * (cr.b - cl.b)), cl.rate);
  d = dmax(dmin(d, bw_max), bw_min);
  DATAMUNGE_TRY(bw_constants(a, &left, c, q, p + 1, q + 1, pilot, d, 1, o, &bl));
  DATAMUNGE_TRY(bw_constants(a, &right, c, q, p + 1, q + 1, pilot, d, 1, o, &br));
  double b = pow((bl.v + br.v) / ((br.b - bl.b) * (br.b - bl.b) + (br.r + bl.r)), bl.rate);
  b = dmin(b, bw_max);
  DATAMUNGE_TRY(bw_constants(a, &left, c, p, o->derivative, q, pilot, b, 1, o, &hl));
  DATAMUNGE_TRY(bw_constants(a, &right, c, p, o->derivative, q, pilot, b, 1, o, &hr));
  double h = pow((hl.v + hr.v) / ((hr.b - hl.b) * (hr.b - hl.b) + (hr.r + hl.r)), hl.rate);
  h = dmin(h, bw_max);
  r.h = h;
  r.b = b;
  r.pilot = pilot;
  r.d = d;
  *out = r;
  return DATAMUNGE_OK;
}

typedef struct SideEstimate {
  Table beta_p, beta_bc, inv_p, score_p, score_q, res_h, res_b;
  size_t effective;
} SideEstimate;

static datamunge_status estimate_side(Arena* a, const Side* s, double c, double h, double b, int p, int q,
                                      const datamunge_causal_RdOptions* o, SideEstimate* out) {
  size_t *eff_rows, *rows, nr;
  DATAMUNGE_TRY(rows_within(a, s, c, h, o->kernel, &eff_rows, &out->effective));
  DATAMUNGE_TRY(rows_within(a, s, c, h > b ? h : b, o->kernel, &rows, &nr));
  Table rq, rp;
  DATAMUNGE_TRY(design(a, s, rows, nr, c, q, &rq));
  DATAMUNGE_TRY(design(a, s, rows, nr, c, p, &rp));
  double *wh, *wb;
  ALLOC(wh, a, nr, double);
  ALLOC(wb, a, nr, double);
  for (size_t i = 0; i < nr; ++i) {
    wh[i] = kernel_weight(s->x[rows[i]], c, h, o->kernel);
    wb[i] = kernel_weight(s->x[rows[i]], c, b, o->kernel);
  }
  const size_t kp = rp.cols;
  Table inv_q;
  DATAMUNGE_TRY(inverse_gram(a, &rq, wb, &inv_q));
  DATAMUNGE_TRY(inverse_gram(a, &rp, wh, &out->inv_p));
  DATAMUNGE_TRY(weighted(a, &rp, wh, &out->score_p));
  double* l;
  ALLOC(l, a, kp, double);
  for (size_t i = 0; i < nr; ++i) {
    const double u = pow((s->x[rows[i]] - c) / h, (double)(p + 1));
    for (size_t k = 0; k < kp; ++k) l[k] += AT(out->score_p, i, k) * u;
  }
  const double hp = pow(h, (double)(p + 1));
  DATAMUNGE_TRY(table_copy(a, &out->score_p, &out->score_q));
  for (size_t i = 0; i < nr; ++i) {
    double g = 0;
    for (size_t k = 0; k < rq.cols; ++k) g += AT(inv_q, kp, k) * AT(rq, i, k);
    for (size_t k = 0; k < kp; ++k) AT(out->score_q, i, k) -= hp * l[k] * g * wb[i];
  }
  DATAMUNGE_TRY(solve_weighted(a, &out->inv_p, &out->score_p, s, rows, nr, &out->beta_p));
  DATAMUNGE_TRY(solve_weighted(a, &out->inv_p, &out->score_q, s, rows, nr, &out->beta_bc));
  Table wq, beta_q;
  DATAMUNGE_TRY(weighted(a, &rq, wb, &wq));
  DATAMUNGE_TRY(solve_weighted(a, &inv_q, &wq, s, rows, nr, &beta_q));
  DATAMUNGE_TRY(residuals(a, s, rows, nr, &rp, wh, &out->inv_p, &out->beta_p, o->variance, o->matches, &out->res_h));
  if (o->variance == DATAMUNGE_CAUSAL_RD_NEAREST_NEIGHBOR)
    out->res_b = out->res_h;
  else
    DATAMUNGE_TRY(residuals(a, s, rows, nr, &rq, wb, &inv_q, &beta_q, o->variance, o->matches, &out->res_b));
  return DATAMUNGE_OK;
}

static datamunge_status make_estimate(double est, double se, double z, datamunge_causal_RdEstimate* out) {
  const double t = est / se;
  double cdf = 0;
  DATAMUNGE_TRY(datamunge_random_normal_cdf(-fabs(t), 0.0, 1.0, &cdf));
  out->estimate = est;
  out->standard_error = se;
  out->z = t;
  out->p_value = 2 * cdf;
  out->lower = est - z * se;
  out->upper = est + z * se;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_rd_bandwidths(const double* outcome, size_t outcome_count, const double* running,
                                                size_t n, const double* treatment, size_t treatment_count,
                                                const datamunge_causal_RdOptions* options,
                                                datamunge_causal_RdBandwidths* out) {
  const datamunge_causal_RdOptions o = options ? *options : datamunge_causal_RdOptions_default();
  Arena a = {NULL, 0, 0};
  Prepared prep;
  datamunge_status s = prepare(&a, outcome, outcome_count, running, n, treatment, treatment_count, &o, &prep);
  if (s == DATAMUNGE_OK) s = select_bandwidths(&a, &prep, &o, out);
  arena_release(&a);
  return s;
}

/* Which fitted table of a side. */
typedef enum Which { BETA_P, BETA_BC } Which;

static datamunge_status discontinuity(Arena* a, const double* outcome, size_t outcome_count, const double* running,
                                      size_t n, const double* treatment, size_t treatment_count,
                                      const datamunge_causal_RdOptions* o, datamunge_causal_RdResult* out) {
  Prepared prep;
  DATAMUNGE_TRY(prepare(a, outcome, outcome_count, running, n, treatment, treatment_count, o, &prep));
  const bool given_h = !isnan(o->bandwidth), given_b = !isnan(o->bias_bandwidth);
  if ((given_h && !(o->bandwidth > 0 && isfinite(o->bandwidth))) ||
      (given_b && !(o->bias_bandwidth > 0 && isfinite(o->bias_bandwidth))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "regression_discontinuity: bandwidths must be positive");
  double h = o->bandwidth, b = o->bias_bandwidth;
  if (!given_h) {
    datamunge_causal_RdBandwidths bw;
    DATAMUNGE_TRY(select_bandwidths(a, &prep, o, &bw));
    h = bw.h;
    if (!given_b) b = bw.b;
  } else if (!given_b)
    b = h;
  const double c = o->cutoff;
  SideEstimate el, er;
  DATAMUNGE_TRY(estimate_side(a, &prep.left, c, h, b, prep.p, prep.q, o, &el));
  DATAMUNGE_TRY(estimate_side(a, &prep.right, c, h, b, prep.p, prep.q, o, &er));
  const size_t j = (size_t)o->derivative;
  double fact = 1;
  for (int k = 2; k <= o->derivative; ++k) fact *= k;
#define JUMP(member, col) (fact * (AT(er.member, j, col) - AT(el.member, j, col)))
#define SE(score, res, combo)                                                                     \
  (fact * sqrt(sandwich(&el.inv_p, &el.score, &el.res, combo, j) +                                \
               sandwich(&er.inv_p, &er.score, &er.res, combo, j)))
  double z = 0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(0.5 + o->confidence / 2, 0.0, 1.0, &z));
  datamunge_causal_RdResult r;
  memset(&r, 0, sizeof r);
  r.fuzzy = treatment_count != 0;
  const double y_cl = JUMP(beta_p, 0), y_bc = JUMP(beta_bc, 0);
  double tau_cl = y_cl, tau_bc = y_bc;
  double combo[2] = {1.0, 0.0};
  if (r.fuzzy) {
    const double t_cl = JUMP(beta_p, 1), t_bc = JUMP(beta_bc, 1);
    if (t_cl == 0)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "regression_discontinuity: the treatment does not jump at the cutoff");
    tau_cl = y_cl / t_cl;
    combo[0] = 1 / t_cl;
    combo[1] = -y_cl / (t_cl * t_cl);
    tau_bc = tau_cl - (combo[0] * (y_cl - y_bc) + combo[1] * (t_cl - t_bc));
    const double first[2] = {0.0, 1.0};
    const double t_se_cl = SE(score_p, res_h, first);
    const double t_se_rb = SE(score_q, res_b, first);
    DATAMUNGE_TRY(make_estimate(t_cl, t_se_cl, z, &r.first_stage_conventional));
    DATAMUNGE_TRY(make_estimate(t_bc, t_se_rb, z, &r.first_stage_robust));
  }
  const double se_cl = SE(score_p, res_h, combo);
  const double se_rb = SE(score_q, res_b, combo);
#undef JUMP
#undef SE
  DATAMUNGE_TRY(make_estimate(tau_cl, se_cl, z, &r.conventional));
  DATAMUNGE_TRY(make_estimate(tau_bc, se_cl, z, &r.bias_corrected));
  DATAMUNGE_TRY(make_estimate(tau_bc, se_rb, z, &r.robust));
  r.h_left = r.h_right = h;
  r.b_left = r.b_right = b;
  r.left_limit = fact * AT(el.beta_p, j, 0);
  r.right_limit = fact * AT(er.beta_p, j, 0);
  r.n_left = prep.left.n;
  r.n_right = prep.right.n;
  r.effective_left = el.effective;
  r.effective_right = er.effective;
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_regression_discontinuity(const double* outcome, size_t outcome_count,
                                                           const double* running, size_t n, const double* treatment,
                                                           size_t treatment_count,
                                                           const datamunge_causal_RdOptions* options,
                                                           datamunge_causal_RdResult* out) {
  const datamunge_causal_RdOptions o = options ? *options : datamunge_causal_RdOptions_default();
  Arena a = {NULL, 0, 0};
  const datamunge_status s = discontinuity(&a, outcome, outcome_count, running, n, treatment, treatment_count, &o, out);
  arena_release(&a);
  return s;
}

/* ------------------------------------------------------------------ density test */

/* Weighted least squares of y on (1, u, ..., u^p) over rows with positive weight; beta has p + 1 entries. */
static datamunge_status poly_fit(const double* u, const double* y, const double* w, size_t n, int p, double* beta,
                                 double* mean_square) {
  enum { K = 5 };
  const size_t k = (size_t)(p + 1);
  double a[K][K + 1];
  memset(a, 0, sizeof a);
  for (size_t i = 0; i < n; ++i) {
    if (w[i] <= 0) continue;
    double pw[K];
    pw[0] = 1;
    for (size_t r = 1; r < k; ++r) pw[r] = pw[r - 1] * u[i];
    for (size_t r = 0; r < k; ++r) {
      for (size_t c = 0; c < k; ++c) a[r][c] += w[i] * pw[r] * pw[c];
      a[r][k] += w[i] * pw[r] * y[i];
    }
  }
  for (size_t c = 0; c < k; ++c) {
    size_t piv = c;
    for (size_t r = c + 1; r < k; ++r)
      if (fabs(a[r][c]) > fabs(a[piv][c])) piv = r;
    if (piv != c)
      for (size_t j = 0; j <= k; ++j) {
        const double t = a[c][j];
        a[c][j] = a[piv][j];
        a[piv][j] = t;
      }
    if (fabs(a[c][c]) < 1e-300) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rd_density_test: singular local fit");
    for (size_t r = 0; r < k; ++r)
      if (r != c) {
        const double f = a[r][c] / a[c][c];
        for (size_t j = c; j <= k; ++j) a[r][j] -= f * a[c][j];
      }
  }
  for (size_t r = 0; r < k; ++r) beta[r] = a[r][k] / a[r][r];
  double rss = 0;
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    if (w[i] <= 0) continue;
    double fit = 0, pw = 1;
    for (size_t r = 0; r < k; ++r) fit += beta[r] * pw, pw *= u[i];
    rss += w[i] * (y[i] - fit) * (y[i] - fit);
    ++used;
  }
  *mean_square = used > k ? rss / (double)(used - k) : 0.0;
  return DATAMUNGE_OK;
}

void datamunge_causal_RdDensityTest_free(datamunge_causal_RdDensityTest* t) {
  if (!t) return;
  datamunge_free(t->bin_centers);
  datamunge_free(t->bin_heights);
  memset(t, 0, sizeof *t);
}

#define DOOM() datamunge_error(DATAMUNGE_NO_MEMORY, "rd_density_test: out of memory")

static datamunge_status local_density(Arena* ar, const double* u, const double* y, size_t n, double h,
                                      double* out) {
  double* w = (double*)arena_calloc(ar, n, sizeof(double));
  if (!w) return DOOM();
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    const double v = 1 - fabs(u[i]) / h;
    w[i] = 0.0 < v ? v : 0.0;
    used += w[i] > 0;
  }
  if (used < 2)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "rd_density_test: fewer than two bins within the bandwidth on a side");
  double beta[2], s2;
  DATAMUNGE_TRY(poly_fit(u, y, w, n, 1, beta, &s2));
  *out = beta[0];
  return DATAMUNGE_OK;
}

static datamunge_status density_test(Arena* ar, const double* running, size_t n, double cutoff, double bin_width,
                                     double bandwidth, datamunge_causal_RdDensityTest* out) {
  bool finite = isfinite(cutoff);
  for (size_t i = 0; finite && i < n; ++i) finite = isfinite(running[i]);
  if (!finite) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rd_density_test: values must be finite");
  size_t right = 0;
  for (size_t i = 0; i < n; ++i) right += running[i] >= cutoff;
  if (right < 10 || n - right < 10)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rd_density_test: need at least 10 observations on each side");
  if ((!isnan(bin_width) && !(bin_width > 0)) || (!isnan(bandwidth) && !(bandwidth > 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rd_density_test: widths must be positive");
  const double nd = (double)n;
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) total += running[i];
  const double mean = total / nd;
  double ss = 0;
  for (size_t i = 0; i < n; ++i) ss += (running[i] - mean) * (running[i] - mean);
  const double sd = sqrt(ss / (nd - 1));
  datamunge_causal_RdDensityTest r;
  memset(&r, 0, sizeof r);
  r.bin_width = isnan(bin_width) ? 2 * sd / sqrt(nd) : bin_width;
  const double b = r.bin_width;
  double lo = running[0], hi = running[0];
  for (size_t i = 1; i < n; ++i) {
    if (running[i] < lo) lo = running[i];
    if (!(running[i] < hi)) hi = running[i];
  }
  const long first = (long)floor((lo - cutoff) / b);
  const long last = (long)floor((hi - cutoff) / b);
  const size_t bins = (size_t)(last - first + 1);
  if (bins > SIZE_MAX / (6 * sizeof(double))) return DOOM();
  double* counts = (double*)arena_calloc(ar, bins, sizeof(double));
  double *ul = (double*)arena_calloc(ar, bins, sizeof(double)), *yl = (double*)arena_calloc(ar, bins, sizeof(double));
  double *ur = (double*)arena_calloc(ar, bins, sizeof(double)), *yr = (double*)arena_calloc(ar, bins, sizeof(double));
  r.bin_centers = (double*)datamunge_alloc(bins * sizeof(double));
  r.bin_heights = (double*)datamunge_alloc(bins * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!counts || !ul || !yl || !ur || !yr || !r.bin_centers || !r.bin_heights) {
    s = DOOM();
    goto fail;
  }
  r.bin_count = bins;
  for (size_t i = 0; i < n; ++i) counts[(size_t)((long)floor((running[i] - cutoff) / b) - first)] += 1;
  size_t nl = 0, nr = 0;
  for (long k = first; k <= last; ++k) {
    const double centre = cutoff + ((double)k + 0.5) * b;
    const double height = counts[(size_t)(k - first)] / (nd * b);
    r.bin_centers[k - first] = centre;
    r.bin_heights[k - first] = height;
    if (k < 0) {
      ul[nl] = centre - cutoff;
      yl[nl++] = height;
    } else {
      ur[nr] = centre - cutoff;
      yr[nr++] = height;
    }
  }
  if (isnan(bandwidth)) {
    double hsum = 0;
    int sides = 0;
    for (int side = 0; side < 2; ++side) {
      const double* u = side ? ur : ul;
      const double* y = side ? yr : yl;
      const size_t m = side ? nr : nl;
      if (m < 6) continue;
      double* ones = (double*)arena_calloc(ar, m, sizeof(double));
      if (!ones) {
        s = DOOM();
        goto fail;
      }
      for (size_t i = 0; i < m; ++i) ones[i] = 1.0;
      double beta[5] = {0}, s2 = 0;
      if ((s = poly_fit(u, y, ones, m, 4, beta, &s2)) != DATAMUNGE_OK) goto fail;
      double f2 = 0;
      for (size_t i = 0; i < m; ++i) {
        const double x = u[i];
        const double d2 = 2 * beta[2] + 6 * beta[3] * x + 12 * beta[4] * x * x;
        f2 += d2 * d2;
      }
      const double range = side ? hi - cutoff : cutoff - lo;
      if (f2 > 0 && s2 > 0) hsum += 3.348 * pow(s2 * range / f2, 0.2), ++sides;
    }
    if (sides == 0) {
      s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rd_density_test: cannot select a bandwidth; pass one");
      goto fail;
    }
    r.bandwidth = hsum / sides;
  } else {
    r.bandwidth = bandwidth;
  }
  const double h = r.bandwidth;
  if ((s = local_density(ar, ul, yl, nl, h, &r.density_left)) != DATAMUNGE_OK) goto fail;
  if ((s = local_density(ar, ur, yr, nr, h, &r.density_right)) != DATAMUNGE_OK) goto fail;
  if (!(r.density_left > 0) || !(r.density_right > 0)) {
    s = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "rd_density_test: zero density estimate on a side");
    goto fail;
  }
  r.log_difference = log(r.density_right) - log(r.density_left);
  r.standard_error = sqrt(24.0 / 5.0 * (1 / r.density_right + 1 / r.density_left) / (nd * h));
  r.z = r.log_difference / r.standard_error;
  double cdf = 0;
  if ((s = datamunge_random_normal_cdf(-fabs(r.z), 0.0, 1.0, &cdf)) != DATAMUNGE_OK) goto fail;
  r.p_value = 2 * cdf;
  *out = r;
  return DATAMUNGE_OK;
fail:
  datamunge_causal_RdDensityTest_free(&r);
  return s;
}

datamunge_status datamunge_causal_rd_density_test(const double* running, size_t n, double cutoff, double bin_width,
                                                  double bandwidth, datamunge_causal_RdDensityTest* out) {
  Arena a = {NULL, 0, 0};
  const datamunge_status s = density_test(&a, running, n, cutoff, bin_width, bandwidth, out);
  arena_release(&a);
  return s;
}
