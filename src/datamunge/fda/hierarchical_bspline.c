/** @file hierarchical_bspline.c
 *  @brief C implementation of tensor B-splines, Oslo knot refinement, tensor P-spline fits and
 *         the HB / THB hierarchical splines (see datamunge/fda/hierarchical_bspline.h).
 *
 *  Literal port of the former C++ implementation (same floating-point operation order). The
 *  sparse vectors of the THB truncation and propagation steps are visited in ascending key order
 *  (the C++ code used std::unordered_map, whose iteration order is unspecified).
 */
#include <datamunge/fda/hierarchical_bspline.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/sparse.h>
#include <datamunge/linalg/solvers.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../base/u64map.h"

typedef datamunge_fda_BSplineBasisView basis_t;

/* ── Small utilities ─────────────────────────────────────────────────────── */

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "hierarchical spline: out of memory"); }

/** Capacity growth: returns the reallocated buffer (cap updated) or NULL (buffer untouched). */
static void* grow_buf(void* p, size_t* cap, size_t need, size_t elem) {
  size_t c = *cap ? *cap : 8;
  while (c < need) c = c > SIZE_MAX / 2 ? need : c * 2;
  if (c > SIZE_MAX / elem) return NULL;
  void* q = datamunge_realloc(p, c * elem);
  if (q) *cap = c;
  return q;
}

#define GROW_OR(arr, cap, need, on_fail)                         \
  do {                                                           \
    if ((size_t)(need) > (cap)) {                                \
      void* grow_q_ = grow_buf((arr), &(cap), (need), sizeof *(arr)); \
      if (!grow_q_) { on_fail; }                                 \
      (arr) = grow_q_;                                           \
    }                                                            \
  } while (0)

static void* alloc_n(size_t n, size_t elem) {
  if (n && n > SIZE_MAX / elem) return NULL;
  return datamunge_alloc(n ? n * elem : 1);
}

static void* calloc_n(size_t n, size_t elem) { return datamunge_calloc(n ? n : 1, elem); }

/** (key, value) entry of a sparse vector or design row. */
typedef struct kv {
  size_t key;
  double val;
} kv;

static int size_cmp(const void* a, const void* b) {
  const size_t x = *(const size_t*)a, y = *(const size_t*)b;
  return x < y ? -1 : (x > y ? 1 : 0);
}

static void u64map_clear(datamunge_u64map* m) {
  if (m->capacity) memset(m->used, 0, m->capacity);
  m->size = 0;
}

static datamunge_status u64map_copy(datamunge_u64map* dst, const datamunge_u64map* src) {
  datamunge_u64map_init(dst);
  if (!src->capacity) return DATAMUNGE_OK;
  dst->keys = (uint64_t*)alloc_n(src->capacity, sizeof(uint64_t));
  dst->values = (size_t*)alloc_n(src->capacity, sizeof(size_t));
  dst->used = (unsigned char*)alloc_n(src->capacity, 1);
  if (!dst->keys || !dst->values || !dst->used) {
    datamunge_u64map_free(dst);
    return oom();
  }
  memcpy(dst->keys, src->keys, src->capacity * sizeof(uint64_t));
  memcpy(dst->values, src->values, src->capacity * sizeof(size_t));
  memcpy(dst->used, src->used, src->capacity);
  dst->capacity = src->capacity;
  dst->size = src->size;
  return DATAMUNGE_OK;
}

/** Sparse accumulator over a dense slot table: adds in insertion order per key, then sorts by
 *  key. slot[key] is the entry index of key, or SIZE_MAX (restored by sacc_finish()). */
typedef struct sacc {
  kv* e;
  size_t n, cap;
  kv* tmp;
  size_t tcap;
} sacc;

static void sacc_init(sacc* a) {
  a->e = a->tmp = NULL;
  a->n = a->cap = a->tcap = 0;
}

static void sacc_free(sacc* a) {
  datamunge_free(a->e);
  datamunge_free(a->tmp);
  sacc_init(a);
}

static void sacc_reset(sacc* a) { a->n = 0; }

static datamunge_status sacc_add(sacc* a, size_t* slot, size_t key, double x) {
  const size_t at = slot[key];
  if (at != SIZE_MAX) {
    a->e[at].val += x;
    return DATAMUNGE_OK;
  }
  GROW_OR(a->e, a->cap, a->n + 1, return oom());
  slot[key] = a->n;
  a->e[a->n].key = key;
  a->e[a->n].val = 0.0 + x;
  ++a->n;
  return DATAMUNGE_OK;
}

static void kv_merge_sort(kv* x, kv* tmp, size_t n) {
  if (n < 2) return;
  if (n <= 16) {
    for (size_t i = 1; i < n; ++i) {
      const kv v = x[i];
      size_t j = i;
      while (j > 0 && v.key < x[j - 1].key) {
        x[j] = x[j - 1];
        --j;
      }
      x[j] = v;
    }
    return;
  }
  const size_t h = n / 2;
  kv_merge_sort(x, tmp, h);
  kv_merge_sort(x + h, tmp, n - h);
  if (x[h - 1].key < x[h].key) return;
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = x[j].key < x[i].key ? x[j++] : x[i++];
  while (i < h) tmp[k++] = x[i++];
  while (j < n) tmp[k++] = x[j++];
  memcpy(x, tmp, n * sizeof(kv));
}

/** Restores the slots of the entries and sorts them by key (keys are distinct). */
static datamunge_status sacc_finish(sacc* a, size_t* slot) {
  for (size_t i = 0; i < a->n; ++i) slot[a->e[i].key] = SIZE_MAX;
  if (a->n < 2) return DATAMUNGE_OK;
  GROW_OR(a->tmp, a->tcap, a->n, return oom());
  kv_merge_sort(a->e, a->tmp, a->n);
  return DATAMUNGE_OK;
}

/* ── Points, lambdas, boxes ──────────────────────────────────────────────── */

typedef struct pts_t {
  const double* const* rows;
  const size_t* sizes;
  const double* flat;
  size_t count;
  size_t dim;
} pts_t;

static pts_t pts_of(datamunge_fda_PointList p) {
  pts_t r = {p.points, p.sizes, NULL, p.count, 0};
  return r;
}

static const double* pt_at(const pts_t* p, size_t i) { return p->flat ? p->flat + i * p->dim : p->rows[i]; }

static size_t pt_size(const pts_t* p, size_t i, size_t d) {
  if (p->flat) return p->dim;
  return p->sizes ? p->sizes[i] : d;
}

static datamunge_status validate_points(const pts_t* p, const double* values, size_t value_count, size_t d,
                                        const char* who) {
  if (p->count == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: requires at least one point", who);
  if (value_count != p->count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: points and values must have the same length", who);
  for (size_t i = 0; i < p->count; ++i) {
    if (pt_size(p, i, d) != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: point dimension mismatch", who);
    const double* x = pt_at(p, i);
    for (size_t k = 0; k < d; ++k)
      if (!isfinite(x[k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: values must be finite", who);
  }
  for (size_t i = 0; i < value_count; ++i)
    if (!isfinite(values[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: values must be finite", who);
  return DATAMUNGE_OK;
}

static datamunge_status validate_lambdas(const double* lambdas, size_t count, size_t d, const char* who) {
  if (count != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: lambdas must have one entry per dimension", who);
  for (size_t k = 0; k < count; ++k)
    if (!isfinite(lambdas[k]) || lambdas[k] < 0.0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: lambdas must be finite and nonnegative", who);
  return DATAMUNGE_OK;
}

static datamunge_status validate_box(const double* lo, size_t nlo, const double* hi, size_t nhi, size_t d,
                                     const char* who) {
  if (nlo != d || nhi != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: region corners must have one entry per dimension", who);
  for (size_t k = 0; k < d; ++k)
    if (!isfinite(lo[k]) || !isfinite(hi[k]) || !(lo[k] < hi[k]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: region bounds must be finite with min < max", who);
  return DATAMUNGE_OK;
}

/* ── Options ─────────────────────────────────────────────────────────────── */

datamunge_fda_SplineSolveOptions datamunge_fda_spline_solve_options_default(void) {
  datamunge_fda_SplineSolveOptions o;
  o.method = DATAMUNGE_FDA_SPLINE_SOLVER_AUTOMATIC;
  o.direct_limit = 2000;
  o.tolerance = 1e-12;
  o.max_iterations = 0;
  return o;
}

/* ── Owned tensor splines ────────────────────────────────────────────────── */

/** Owned tensor spline (coef may be NULL when the net lives elsewhere). bases == NULL: empty. */
typedef struct tensor_t {
  size_t dims;
  basis_t* bases;
  double* knots;
  size_t* strides;
  double* coef;
  size_t count;
} tensor_t;

static void tensor_free(tensor_t* t) {
  datamunge_free(t->bases);
  datamunge_free(t->knots);
  datamunge_free(t->strides);
  datamunge_free(t->coef);
  memset(t, 0, sizeof *t);
}

/** Row-major strides (unchecked product, as the C++ strides_for()). */
static size_t strides_for(const size_t* shape, size_t d, size_t* strides) {
  size_t s = 1;
  for (size_t k = d; k-- > 0;) {
    strides[k] = s;
    s *= shape[k];
  }
  return s;
}

/** Builds an owned tensor from bases (+ optional net). */
static datamunge_status tensor_make(tensor_t* t, const basis_t* bases, size_t d, const double* coef, size_t count,
                                    const size_t* strides) {
  memset(t, 0, sizeof *t);
  size_t knots = 0;
  for (size_t k = 0; k < d; ++k) knots += bases[k].knot_count;
  t->bases = (basis_t*)alloc_n(d, sizeof(basis_t));
  t->knots = (double*)alloc_n(knots, sizeof(double));
  t->strides = (size_t*)alloc_n(d, sizeof(size_t));
  t->coef = coef ? (double*)alloc_n(count, sizeof(double)) : NULL;
  if (!t->bases || !t->knots || !t->strides || (coef && !t->coef)) {
    tensor_free(t);
    return oom();
  }
  size_t at = 0;
  for (size_t k = 0; k < d; ++k) {
    memcpy(t->knots + at, bases[k].knots, bases[k].knot_count * sizeof(double));
    t->bases[k] = bases[k];
    t->bases[k].knots = t->knots + at;
    at += bases[k].knot_count;
  }
  if (strides)
    memcpy(t->strides, strides, d * sizeof(size_t));
  else {
    size_t shape[64];
    size_t* sh = d <= 64 ? shape : (size_t*)alloc_n(d, sizeof(size_t));
    if (!sh) {
      tensor_free(t);
      return oom();
    }
    for (size_t k = 0; k < d; ++k) sh[k] = bases[k].basis_size;
    strides_for(sh, d, t->strides);
    if (sh != shape) datamunge_free(sh);
  }
  if (coef) memcpy(t->coef, coef, count * sizeof(double));
  t->dims = d;
  t->count = count;
  return DATAMUNGE_OK;
}

static datamunge_fda_TensorBSplineView tensor_view(const tensor_t* t, const double* coef) {
  datamunge_fda_TensorBSplineView v;
  v.dims = t->dims;
  v.bases = t->bases;
  v.strides = t->strides;
  v.coefficients = coef;
  v.coefficient_count = t->count;
  return v;
}

void datamunge_fda_TensorBSpline_clear(datamunge_fda_TensorBSpline* s) {
  if (!s) return;
  datamunge_free(s->degrees);
  datamunge_free(s->knot_counts);
  datamunge_free(s->knot_offsets);
  datamunge_free(s->basis_sizes);
  datamunge_free(s->knots);
  datamunge_free(s->coefficients);
  memset(s, 0, sizeof *s);
}

void datamunge_fda_BSplineRefinement_clear(datamunge_fda_BSplineRefinement* r) {
  if (!r) return;
  datamunge_free(r->knots);
  datamunge_free(r->row_ptr);
  datamunge_free(r->col_idx);
  datamunge_free(r->values);
  memset(r, 0, sizeof *r);
}

/* ── Tensor rows (local tensor evaluation) ───────────────────────────────── */

#define TROW_STACK 64
#define TROW_LSTACK 32

typedef struct trow_ws {
  kv* a;
  kv* b;
  size_t cap;
  size_t* li;
  double* lv;
  size_t lcap;
  kv sa[TROW_STACK], sb[TROW_STACK];
  size_t sli[TROW_LSTACK];
  double slv[TROW_LSTACK];
} trow_ws;

static void trow_init(trow_ws* w) {
  w->a = w->sa;
  w->b = w->sb;
  w->cap = TROW_STACK;
  w->li = w->sli;
  w->lv = w->slv;
  w->lcap = TROW_LSTACK;
}

static void trow_free(trow_ws* w) {
  if (w->a != w->sa && w->a != w->sb) datamunge_free(w->a);
  if (w->b != w->sa && w->b != w->sb) datamunge_free(w->b);
  if (w->li != w->sli) datamunge_free(w->li);
  if (w->lv != w->slv) datamunge_free(w->lv);
  trow_init(w);
}

static datamunge_status trow_reserve(trow_ws* w, const basis_t* bases, size_t d) {
  size_t need = 1, lneed = 1;
  for (size_t k = 0; k < d; ++k) {
    const size_t p1 = bases[k].degree + 1;
    if (p1 > lneed) lneed = p1;
    if (need > SIZE_MAX / p1) return oom();
    need *= p1;
  }
  if (need > w->cap) {
    kv* a = (kv*)alloc_n(need, sizeof(kv));
    kv* b = (kv*)alloc_n(need, sizeof(kv));
    if (!a || !b) {
      datamunge_free(a);
      datamunge_free(b);
      return oom();
    }
    if (w->a != w->sa && w->a != w->sb) datamunge_free(w->a);
    if (w->b != w->sa && w->b != w->sb) datamunge_free(w->b);
    w->a = a;
    w->b = b;
    w->cap = need;
  }
  if (lneed > w->lcap) {
    size_t* li = (size_t*)alloc_n(lneed, sizeof(size_t));
    double* lv = (double*)alloc_n(lneed, sizeof(double));
    if (!li || !lv) {
      datamunge_free(li);
      datamunge_free(lv);
      return oom();
    }
    if (w->li != w->sli) datamunge_free(w->li);
    if (w->lv != w->slv) datamunge_free(w->lv);
    w->li = li;
    w->lv = lv;
    w->lcap = lneed;
  }
  return DATAMUNGE_OK;
}

/** Nonzero (flat, value) pairs of all tensor functions at @p point, each coordinate clamped into
 *  its basis domain (C++ tensor_row()). The result is in ascending flat order. */
static datamunge_status tensor_row(trow_ws* w, const basis_t* bases, const size_t* strides, size_t d,
                                   const double* point, const kv** row, size_t* count) {
  DATAMUNGE_TRY(trow_reserve(w, bases, d));
  kv* cur = w->a;
  kv* nxt = w->b;
  size_t n = 1;
  cur[0].key = 0;
  cur[0].val = 1.0;
  for (size_t k = 0; k < d; ++k) {
    const double lo = bases[k].knots[bases[k].degree], hi = bases[k].knots[bases[k].basis_size];
    const double t = point[k] < lo ? lo : point[k];
    const double x = hi < t ? hi : t;
    size_t ln = 0;
    DATAMUNGE_TRY(datamunge_fda_bspline_basis_evaluate_point(&bases[k], x, w->li, w->lv, &ln));
    size_t m = 0;
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < ln; ++j) {
        nxt[m].key = cur[i].key + w->li[j] * strides[k];
        nxt[m].val = cur[i].val * w->lv[j];
        ++m;
      }
    kv* tmp = cur;
    cur = nxt;
    nxt = tmp;
    n = m;
  }
  w->a = cur;
  w->b = nxt;
  *row = cur;
  *count = n;
  return DATAMUNGE_OK;
}

static datamunge_status tensor_eval_ws(trow_ws* w, const datamunge_fda_TensorBSplineView* s, const double* point,
                                       size_t point_count, double* value) {
  if (point_count != s->dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TensorBSpline::evaluate: point dimension mismatch");
  for (size_t k = 0; k < point_count; ++k)
    if (!isfinite(point[k]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TensorBSpline::evaluate: values must be finite");
  const kv* row = NULL;
  size_t n = 0;
  DATAMUNGE_TRY(tensor_row(w, s->bases, s->strides, s->dims, point, &row, &n));
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += row[i].val * s->coefficients[row[i].key];
  *value = sum;
  return DATAMUNGE_OK;
}

static datamunge_status tensor_eval(const datamunge_fda_TensorBSplineView* s, const double* point, size_t point_count,
                                    double* value) {
  trow_ws w;
  trow_init(&w);
  const datamunge_status st = tensor_eval_ws(&w, s, point, point_count, value);
  trow_free(&w);
  return st;
}

/* ── Grid evaluation ─────────────────────────────────────────────────────── */

typedef datamunge_status (*point_eval_fn)(const void* ctx, trow_ws* w, const double* point, size_t d, double* out);

static datamunge_status grid_eval(size_t d, const double* const* axes, const size_t* axis_sizes, size_t axis_count,
                                  point_eval_fn eval, const void* ctx, const char* who, double* out) {
  if (axis_count != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: need one axis per dimension", who);
  size_t total = 1;
  for (size_t k = 0; k < d; ++k) {
    if (axis_sizes[k] == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: each axis needs at least one value", who);
    total *= axis_sizes[k];
  }
  size_t* idx = (size_t*)calloc_n(d, sizeof(size_t));
  double* point = (double*)alloc_n(d, sizeof(double));
  if (!idx || !point) {
    datamunge_free(idx);
    datamunge_free(point);
    return oom();
  }
  trow_ws w;
  trow_init(&w);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t flat = 0; flat < total; ++flat) {
    for (size_t k = 0; k < d; ++k) point[k] = axes[k][idx[k]];
    if ((st = eval(ctx, &w, point, d, &out[flat])) != DATAMUNGE_OK) break;
    for (size_t k = d; k-- > 0;) {
      if (++idx[k] < axis_sizes[k]) break;
      idx[k] = 0;
    }
  }
  trow_free(&w);
  datamunge_free(idx);
  datamunge_free(point);
  return st;
}

/* ── Knot refinement ─────────────────────────────────────────────────────── */

int datamunge_fda_bspline_is_clamped(const basis_t* b) {
  const double* t = b->knots;
  const size_t p = b->degree, n = b->knot_count;
  for (size_t i = 1; i <= p; ++i)
    if (t[i] != t[0] || t[n - 1 - i] != t[n - 1]) return 0;
  return 1;
}

static datamunge_status require_clamped(const basis_t* b, const char* who) {
  if (!datamunge_fda_bspline_is_clamped(b))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: basis must be clamped (end knots repeated degree + 1 times)",
                           who);
  return DATAMUNGE_OK;
}

/** Stable merge sort of doubles (no NaN). */
static void merge_sort_d(double* a, double* tmp, size_t n) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort_d(a, tmp, h);
  merge_sort_d(a + h, tmp, n - h);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = (a[j] < a[i]) ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof(double));
}

/** Oslo rows of the operator from clamped @p coarse to the refined knots @p tau (C++ oslo_rows()). */
static datamunge_status oslo_rows(const basis_t* coarse, const double* tau, size_t tau_n, size_t** row_ptr,
                                  size_t** cols, double** vals, size_t* nnz) {
  const double* t = coarse->knots;
  const size_t tn = coarse->knot_count, p = coarse->degree, n = coarse->basis_size;
  const size_t m = tau_n - p - 1;
  if (m && (p + 1) > SIZE_MAX / m) return oom();
  size_t* rp = (size_t*)alloc_n(m + 1, sizeof(size_t));
  size_t* ci = (size_t*)alloc_n(m * (p + 1), sizeof(size_t));
  double* cv = (double*)alloc_n(m * (p + 1), sizeof(double));
  double* b = (double*)alloc_n(p + 1, sizeof(double));
  double* nb = (double*)alloc_n(p + 1, sizeof(double));
  if (!rp || !ci || !cv || !b || !nb) {
    datamunge_free(rp);
    datamunge_free(ci);
    datamunge_free(cv);
    datamunge_free(b);
    datamunge_free(nb);
    return oom();
  }
  size_t at = 0;
  rp[0] = 0;
  for (size_t i = 0; i < m; ++i) {
    /* upper_bound: first knot greater than tau[i] */
    size_t lo = 0, hi = tn;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (tau[i] < t[mid])
        hi = mid;
      else
        lo = mid + 1;
    }
    size_t mu = lo - 1;
    mu = mu < p ? p : mu;
    mu = (n - 1) < mu ? n - 1 : mu;
    while (mu > p && t[mu] == t[mu + 1]) --mu;

    b[0] = 1.0;
    for (size_t k = 1; k <= p; ++k) {
      const double x = tau[i + k];
      for (size_t r = 0; r <= k; ++r) nb[r] = 0.0;
      for (size_t r = 1; r <= k; ++r) {
        const double h = t[mu + r];
        const double l = t[mu + r - k];
        const double denom = h - l;
        if (denom == 0.0) continue;
        nb[r - 1] += b[r - 1] * (h - x) / denom;
        nb[r] += b[r - 1] * (x - l) / denom;
      }
      double* tmp = b;
      b = nb;
      nb = tmp;
    }
    for (size_t s = 0; s <= p; ++s)
      if (b[s] != 0.0) {
        ci[at] = mu - p + s;
        cv[at] = b[s];
        ++at;
      }
    rp[i + 1] = at;
  }
  datamunge_free(b);
  datamunge_free(nb);
  *row_ptr = rp;
  *cols = ci;
  *vals = cv;
  *nnz = at;
  return DATAMUNGE_OK;
}

/** Refined knots and Oslo rows (C++ refine_rows()). */
static datamunge_status refine_rows(const basis_t* basis, const double* inserted, size_t count, const char* who,
                                    datamunge_fda_BSplineRefinement* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(require_clamped(basis, who));
  const double* t = basis->knots;
  const size_t tn = basis->knot_count;
  for (size_t i = 0; i < count; ++i) {
    const double x = inserted[i];
    if (!isfinite(x) || !(x > t[0] && x < t[tn - 1]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: inserted knots must lie strictly inside the domain", who);
  }
  const size_t n = tn + count;
  double* tau = (double*)alloc_n(n, sizeof(double));
  double* tmp = (double*)alloc_n(n, sizeof(double));
  if (!tau || !tmp) {
    datamunge_free(tau);
    datamunge_free(tmp);
    return oom();
  }
  memcpy(tau, t, tn * sizeof(double));
  if (count) memcpy(tau + tn, inserted, count * sizeof(double));
  merge_sort_d(tau, tmp, n);
  datamunge_free(tmp);
  const size_t limit = basis->degree + 1;
  for (size_t i = 0; i < n;) {
    size_t j = i;
    while (j < n && tau[j] == tau[i]) ++j;
    if (j - i > limit) {
      datamunge_free(tau);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: knot multiplicity would exceed degree + 1", who);
    }
    i = j;
  }
  datamunge_status st = oslo_rows(basis, tau, n, &out->row_ptr, &out->col_idx, &out->values, &out->nnz);
  if (st != DATAMUNGE_OK) {
    datamunge_free(tau);
    return st;
  }
  out->degree = basis->degree;
  out->knots = tau;
  out->knot_count = n;
  out->rows = n - basis->degree - 1;
  out->cols = basis->basis_size;
  return DATAMUNGE_OK;
}

/** Midpoints of every positive-length knot span (library-allocated). */
static datamunge_status span_midpoints(const basis_t* b, double** mids, size_t* count) {
  const double* t = b->knots;
  double* m = (double*)alloc_n(b->knot_count, sizeof(double));
  if (!m) return oom();
  size_t c = 0;
  for (size_t i = 0; i + 1 < b->knot_count; ++i)
    if (t[i] < t[i + 1]) m[c++] = 0.5 * (t[i] + t[i + 1]);
  *mids = m;
  *count = c;
  return DATAMUNGE_OK;
}

static datamunge_status dyadic_rows(const basis_t* b, const char* who, datamunge_fda_BSplineRefinement* out) {
  double* mids = NULL;
  size_t count = 0;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(span_midpoints(b, &mids, &count));
  const datamunge_status st = refine_rows(b, mids, count, who, out);
  datamunge_free(mids);
  return st;
}

datamunge_status datamunge_fda_refine_basis(const basis_t* basis, const double* inserted, size_t count,
                                            datamunge_fda_BSplineRefinement* out) {
  return refine_rows(basis, inserted, count, "refine_basis", out);
}

datamunge_status datamunge_fda_dyadic_refine(const basis_t* basis, datamunge_fda_BSplineRefinement* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(require_clamped(basis, "dyadic_refine"));
  double* mids = NULL;
  size_t count = 0;
  DATAMUNGE_TRY(span_midpoints(basis, &mids, &count));
  const datamunge_status st = refine_rows(basis, mids, count, "refine_basis", out);
  datamunge_free(mids);
  return st;
}

datamunge_status datamunge_fda_bspline_refinement_apply(size_t rows, size_t cols, const size_t* row_idx,
                                                        const size_t* col_idx, const double* values, size_t nnz,
                                                        const double* coefficients, size_t count, double* out) {
  if (count != cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "BSplineRefinement::apply: coefficient count must equal the coarse basis size");
  for (size_t i = 0; i < rows; ++i) out[i] = 0.0;
  for (size_t k = 0; k < nnz; ++k) out[row_idx[k]] += values[k] * coefficients[col_idx[k]];
  return DATAMUNGE_OK;
}

/** Applies a per-axis operator (CSR rows) along @p axis of a row-major net (C++ apply_axis()).
 *  @p shape is updated; returns the new net (library-allocated). */
static datamunge_status apply_axis(const double* net, size_t* shape, size_t d, size_t axis, size_t new_size,
                                   const size_t* rptr, const size_t* rcol, const double* rval, double** out) {
  size_t outer = 1, inner = 1;
  for (size_t k = 0; k < axis; ++k) outer *= shape[k];
  for (size_t k = axis + 1; k < d; ++k) inner *= shape[k];
  const size_t total = outer * new_size * inner;
  double* o = (double*)calloc_n(total, sizeof(double));
  if (!o) return oom();
  for (size_t ob = 0; ob < outer; ++ob) {
    const size_t old_base = ob * shape[axis] * inner;
    const size_t new_base = ob * new_size * inner;
    for (size_t i = 0; i < new_size; ++i)
      for (size_t e = rptr[i]; e < rptr[i + 1]; ++e) {
        const double w = rval[e];
        const double* src = &net[old_base + rcol[e] * inner];
        double* dst = &o[new_base + i * inner];
        for (size_t r = 0; r < inner; ++r) dst[r] += w * src[r];
      }
  }
  shape[axis] = new_size;
  *out = o;
  return DATAMUNGE_OK;
}

/* ── Tensor B-spline API ─────────────────────────────────────────────────── */

datamunge_status datamunge_fda_tensor_bspline_check(const size_t* sizes, size_t d, size_t count, size_t* strides) {
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TensorBSpline: at least one basis is required");
  size_t total = 1;
  for (size_t k = 0; k < d; ++k) {
    const size_t s = sizes[k];
    if (s != 0 && total > SIZE_MAX / s)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TensorBSpline: coefficient net is too large");
    total *= s;
  }
  if (count != total)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TensorBSpline: coefficient count must equal the product of the basis sizes");
  strides_for(sizes, d, strides);
  return DATAMUNGE_OK;
}

static datamunge_status flat_index(const basis_t* bases, const size_t* strides, size_t d, const int* index,
                                   size_t n, size_t* flat) {
  if (n != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TensorBSpline: multi-index must have one entry per dimension");
  size_t f = 0;
  for (size_t k = 0; k < n; ++k) {
    if (index[k] < 0 || (size_t)index[k] >= bases[k].basis_size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "TensorBSpline: multi-index component out of range");
    f += (size_t)index[k] * strides[k];
  }
  *flat = f;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_tensor_bspline_flat_index(const datamunge_fda_TensorBSplineView* s, const int* index,
                                                         size_t n, size_t* flat) {
  return flat_index(s->bases, s->strides, s->dims, index, n, flat);
}

datamunge_status datamunge_fda_tensor_bspline_evaluate(const datamunge_fda_TensorBSplineView* s, const double* point,
                                                       size_t n, double* value) {
  return tensor_eval(s, point, n, value);
}

datamunge_status datamunge_fda_tensor_bspline_evaluate_scalar(const datamunge_fda_TensorBSplineView* s, double x,
                                                              double* value) {
  if (s->dims != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TensorBSpline::evaluate: scalar input requires a one-dimensional spline");
  return tensor_eval(s, &x, 1, value);
}

static datamunge_status tensor_point_eval(const void* ctx, trow_ws* w, const double* point, size_t d, double* out) {
  return tensor_eval_ws(w, (const datamunge_fda_TensorBSplineView*)ctx, point, d, out);
}

datamunge_status datamunge_fda_tensor_bspline_evaluate_grid(const datamunge_fda_TensorBSplineView* s,
                                                            const double* const* axes, const size_t* sizes,
                                                            size_t count, double* out) {
  return grid_eval(s->dims, axes, sizes, count, tensor_point_eval, s, "TensorBSpline::evaluate_grid", out);
}

datamunge_status datamunge_fda_tensor_bspline_dyadic_refine(const datamunge_fda_TensorBSplineView* s,
                                                            datamunge_fda_TensorBSpline* out) {
  memset(out, 0, sizeof *out);
  const size_t d = s->dims;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_fda_BSplineRefinement* refs = (datamunge_fda_BSplineRefinement*)calloc_n(d, sizeof *refs);
  size_t* shape = (size_t*)alloc_n(d, sizeof(size_t));
  double* net = (double*)alloc_n(s->coefficient_count, sizeof(double));
  if (!refs || !shape || !net) {
    st = oom();
    goto done;
  }
  for (size_t k = 0; k < d; ++k) shape[k] = s->bases[k].basis_size;
  memcpy(net, s->coefficients, s->coefficient_count * sizeof(double));
  for (size_t k = 0; k < d; ++k) {
    if ((st = dyadic_rows(&s->bases[k], "TensorBSpline::dyadic_refine", &refs[k])) != DATAMUNGE_OK) goto done;
    double* next = NULL;
    if ((st = apply_axis(net, shape, d, k, refs[k].rows, refs[k].row_ptr, refs[k].col_idx, refs[k].values, &next)) !=
        DATAMUNGE_OK)
      goto done;
    datamunge_free(net);
    net = next;
  }
  {
    size_t knots = 0, total = 1;
    for (size_t k = 0; k < d; ++k) {
      knots += refs[k].knot_count;
      total *= refs[k].rows;
    }
    out->degrees = (size_t*)alloc_n(d, sizeof(size_t));
    out->knot_counts = (size_t*)alloc_n(d, sizeof(size_t));
    out->knot_offsets = (size_t*)alloc_n(d, sizeof(size_t));
    out->basis_sizes = (size_t*)alloc_n(d, sizeof(size_t));
    out->knots = (double*)alloc_n(knots, sizeof(double));
    if (!out->degrees || !out->knot_counts || !out->knot_offsets || !out->basis_sizes || !out->knots) {
      datamunge_fda_TensorBSpline_clear(out);
      st = oom();
      goto done;
    }
    size_t at = 0;
    for (size_t k = 0; k < d; ++k) {
      out->degrees[k] = refs[k].degree;
      out->knot_counts[k] = refs[k].knot_count;
      out->knot_offsets[k] = at;
      out->basis_sizes[k] = refs[k].rows;
      memcpy(out->knots + at, refs[k].knots, refs[k].knot_count * sizeof(double));
      at += refs[k].knot_count;
    }
    out->dims = d;
    out->coefficients = net;
    out->coefficient_count = total;
    net = NULL;
  }
done:
  if (refs)
    for (size_t k = 0; k < d; ++k) datamunge_fda_BSplineRefinement_clear(&refs[k]);
  datamunge_free(refs);
  datamunge_free(shape);
  datamunge_free(net);
  return st;
}

/* ── Penalties ───────────────────────────────────────────────────────────── */

typedef struct trip {
  size_t r, c;
  double v;
} trip;

typedef struct trips {
  trip* t;
  size_t n, cap;
} trips;

static datamunge_status trips_push(trips* p, size_t r, size_t c, double v) {
  GROW_OR(p->t, p->cap, p->n + 1, return oom());
  p->t[p->n].r = r;
  p->t[p->n].c = c;
  p->t[p->n].v = v;
  ++p->n;
  return DATAMUNGE_OK;
}

static double binomial(int n, int k) {
  double r = 1.0;
  for (int i = 1; i <= k; ++i) r = r * (double)(n - k + i) / (double)i;
  return r;
}

static double difference_penalty_entry(int n, int q, int a, int b) {
  if (q == 0) return a == b ? 1.0 : 0.0;
  if (abs(a - b) > q) return 0.0;
  int lo = 0;
  if (lo < a - q) lo = a - q;
  if (lo < b - q) lo = b - q;
  int hi = n - q - 1;
  if (a < hi) hi = a;
  if (b < hi) hi = b;
  double sum = 0.0;
  for (int i = lo; i <= hi; ++i) {
    const int ja = a - i, jb = b - i;
    const double da = ((q - ja) % 2 ? -1.0 : 1.0) * binomial(q, ja);
    const double db = ((q - jb) % 2 ? -1.0 : 1.0) * binomial(q, jb);
    sum += da * db;
  }
  return sum;
}

/** Emits every nonzero penalty entry of the rows in @p row_flats (C++ penalty_rows()). */
static datamunge_status penalty_rows(const size_t* shape, size_t d, const double* lambdas, int order,
                                     const size_t* row_flats, size_t nrows, int all_rows, const datamunge_u64map* map,
                                     trips* out) {
  size_t sbuf[32];
  size_t* strides = d <= 32 ? sbuf : (size_t*)alloc_n(d, sizeof(size_t));
  if (!strides) return oom();
  strides_for(shape, d, strides);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < d; ++k)
    if (lambdas[k] != 0.0 && (int)shape[k] <= order) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "difference penalty: each penalized axis needs more than order coefficients");
      goto done;
    }
  for (size_t r = 0; r < nrows; ++r) {
    const size_t f = all_rows ? r : row_flats[r];
    for (size_t k = 0; k < d; ++k) {
      if (lambdas[k] == 0.0) continue;
      const int n = (int)shape[k];
      const int a = (int)((f / strides[k]) % shape[k]);
      const int b0 = a - order < 0 ? 0 : a - order;
      const int b1 = (a + order) < (n - 1) ? a + order : n - 1;
      for (int b = b0; b <= b1; ++b) {
        const double v = difference_penalty_entry(n, order, a, b);
        if (v == 0.0) continue;
        const size_t g = f + (size_t)b * strides[k] - (size_t)a * strides[k];
        if (map) {
          size_t cg = 0, ca = 0;
          if (datamunge_u64map_find(map, g, &cg)) {
            datamunge_u64map_find(map, f, &ca);
            if ((st = trips_push(out, ca, cg, lambdas[k] * v)) != DATAMUNGE_OK) goto done;
          }
        } else if ((st = trips_push(out, f, g, lambdas[k] * v)) != DATAMUNGE_OK)
          goto done;
      }
    }
  }
done:
  if (strides != sbuf) datamunge_free(strides);
  return st;
}

datamunge_status datamunge_fda_tensor_difference_penalty(const int* shape, size_t d, const double* lambdas,
                                                         size_t lambda_count, int order, size_t* size, size_t** rows,
                                                         size_t** cols, double** values, size_t* nnz) {
  *rows = *cols = NULL;
  *values = NULL;
  *nnz = 0;
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor_difference_penalty: shape must not be empty");
  DATAMUNGE_TRY(validate_lambdas(lambdas, lambda_count, d, "tensor_difference_penalty"));
  if (order < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor_difference_penalty: order must be nonnegative");
  size_t* s = (size_t*)alloc_n(d, sizeof(size_t));
  if (!s) return oom();
  size_t n = 1;
  for (size_t k = 0; k < d; ++k) {
    if (shape[k] <= 0) {
      datamunge_free(s);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor_difference_penalty: sizes must be positive");
    }
    s[k] = (size_t)shape[k];
    n *= s[k];
  }
  trips t = {NULL, 0, 0};
  datamunge_status st = penalty_rows(s, d, lambdas, order, NULL, n, 1, NULL, &t);
  datamunge_free(s);
  if (st != DATAMUNGE_OK) {
    datamunge_free(t.t);
    return st;
  }
  size_t* r = (size_t*)alloc_n(t.n, sizeof(size_t));
  size_t* c = (size_t*)alloc_n(t.n, sizeof(size_t));
  double* v = (double*)alloc_n(t.n, sizeof(double));
  if (!r || !c || !v) {
    datamunge_free(r);
    datamunge_free(c);
    datamunge_free(v);
    datamunge_free(t.t);
    return oom();
  }
  for (size_t i = 0; i < t.n; ++i) {
    r[i] = t.t[i].r;
    c[i] = t.t[i].c;
    v[i] = t.t[i].v;
  }
  *size = n;
  *rows = r;
  *cols = c;
  *values = v;
  *nnz = t.n;
  datamunge_free(t.t);
  return DATAMUNGE_OK;
}

/* ── Normal equations ────────────────────────────────────────────────────── */

/** Sparse design rows in compressed row form. */
typedef struct rows_t {
  size_t* ptr;
  size_t nrows, pcap;
  kv* e;
  size_t ne, ecap;
} rows_t;

static void rows_free(rows_t* r) {
  datamunge_free(r->ptr);
  datamunge_free(r->e);
  memset(r, 0, sizeof *r);
}

static datamunge_status rows_begin(rows_t* r) {
  GROW_OR(r->ptr, r->pcap, r->nrows + 2, return oom());
  if (r->nrows == 0) r->ptr[0] = 0;
  return DATAMUNGE_OK;
}

static datamunge_status rows_push(rows_t* r, size_t col, double v) {
  GROW_OR(r->e, r->ecap, r->ne + 1, return oom());
  r->e[r->ne].key = col;
  r->e[r->ne].val = v;
  ++r->ne;
  return DATAMUNGE_OK;
}

static void rows_end(rows_t* r) { r->ptr[++r->nrows] = r->ne; }

typedef struct jacobi_ctx {
  const double* inv;
} jacobi_ctx;

static datamunge_status csr_apply(const double* x, double* y, size_t n, void* user) {
  const datamunge_linalg_SparseCSR_f64* a = (const datamunge_linalg_SparseCSR_f64*)user;
  (void)n;
  datamunge_linalg_SparseCSR_spmv_f64(*a, x, y);
  return DATAMUNGE_OK;
}

static datamunge_status jacobi_apply(const double* r, double* z, size_t n, void* user) {
  const double* inv = ((const jacobi_ctx*)user)->inv;
  for (size_t i = 0; i < n; ++i) z[i] = inv[i] * r[i];
  return DATAMUNGE_OK;
}

/** Solves (sum_r w_r w_r^T + P) c = sum_r y_r w_r (C++ solve_normal()). */
static datamunge_status solve_normal(size_t n, const rows_t* rows, const double* y, const trips* pen,
                                     const datamunge_fda_SplineSolveOptions* opt, const char* who, double** x_out) {
  *x_out = NULL;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: no unknowns to fit", who);
  double* rhs = (double*)calloc_n(n, sizeof(double));
  if (!rhs) return oom();
  for (size_t r = 0; r < rows->nrows; ++r)
    for (size_t e = rows->ptr[r]; e < rows->ptr[r + 1]; ++e) rhs[rows->e[e].key] += rows->e[e].val * y[r];

  datamunge_status st = DATAMUNGE_OK;
  const int direct = opt->method == DATAMUNGE_FDA_SPLINE_SOLVER_CHOLESKY ||
                     (opt->method == DATAMUNGE_FDA_SPLINE_SOLVER_AUTOMATIC && n <= opt->direct_limit);
  if (direct) {
    double* a = NULL;
    double* L = NULL;
    double* x = NULL;
    if (n > SIZE_MAX / n) {
      st = oom();
      goto dense_done;
    }
    a = (double*)calloc_n(n * n, sizeof(double));
    L = (double*)calloc_n(n * n, sizeof(double));
    x = (double*)alloc_n(n, sizeof(double));
    if (!a || !L || !x) {
      st = oom();
      goto dense_done;
    }
    for (size_t r = 0; r < rows->nrows; ++r)
      for (size_t i = rows->ptr[r]; i < rows->ptr[r + 1]; ++i) {
        const size_t ci = rows->e[i].key;
        const double vi = rows->e[i].val;
        for (size_t j = rows->ptr[r]; j < rows->ptr[r + 1]; ++j) a[ci * n + rows->e[j].key] += vi * rows->e[j].val;
      }
    for (size_t e = 0; e < pen->n; ++e) a[pen->t[e].r * n + pen->t[e].c] += pen->t[e].v;
    double max_diag = 0.0;
    for (size_t i = 0; i < n; ++i) max_diag = max_diag < a[i * n + i] ? a[i * n + i] : max_diag;
    int ok = 0;
    if ((st = datamunge_linalg_cholesky_f64(datamunge_cmat_f64_of(a, n, n), datamunge_mat_f64_of(L, n, n), &ok)) !=
        DATAMUNGE_OK)
      goto dense_done;
    int good = ok && max_diag > 0.0;
    for (size_t i = 0; good && i < n; ++i) good = L[i * n + i] * L[i * n + i] > 1e-12 * max_diag;
    if (!good) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "%s: normal equations are singular (too little data for some basis function; add a "
                           "penalty or use fewer functions)",
                           who);
      goto dense_done;
    }
    if ((st = datamunge_linalg_CholeskyDecomposition_solve_f64(datamunge_cmat_f64_of(L, n, n), 1,
                                                                datamunge_cvec_f64_of(rhs, n),
                                                                datamunge_vec_f64_of(x, n))) != DATAMUNGE_OK)
      goto dense_done;
    *x_out = x;
    x = NULL;
  dense_done:
    datamunge_free(a);
    datamunge_free(L);
    datamunge_free(x);
    datamunge_free(rhs);
    return st;
  }

  {
    size_t count = pen->n;
    for (size_t r = 0; r < rows->nrows; ++r) {
      const size_t len = rows->ptr[r + 1] - rows->ptr[r];
      if (len && len > SIZE_MAX / len) {
        datamunge_free(rhs);
        return oom();
      }
      if (count > SIZE_MAX - len * len) {
        datamunge_free(rhs);
        return oom();
      }
      count += len * len;
    }
    size_t* ri = (size_t*)alloc_n(count, sizeof(size_t));
    size_t* ci = (size_t*)alloc_n(count, sizeof(size_t));
    double* vv = (double*)alloc_n(count, sizeof(double));
    size_t* rp = (size_t*)alloc_n(n + 1, sizeof(size_t));
    double* diag = (double*)alloc_n(n, sizeof(double));
    double* inv = (double*)alloc_n(n, sizeof(double));
    double* x = (double*)calloc_n(n, sizeof(double));
    if (!ri || !ci || !vv || !rp || !diag || !inv || !x) {
      st = oom();
      goto cg_done;
    }
    size_t at = 0;
    for (size_t r = 0; r < rows->nrows; ++r)
      for (size_t i = rows->ptr[r]; i < rows->ptr[r + 1]; ++i)
        for (size_t j = rows->ptr[r]; j < rows->ptr[r + 1]; ++j) {
          ri[at] = rows->e[i].key;
          ci[at] = rows->e[j].key;
          vv[at] = rows->e[i].val * rows->e[j].val;
          ++at;
        }
    for (size_t e = 0; e < pen->n; ++e) {
      ri[at] = pen->t[e].r;
      ci[at] = pen->t[e].c;
      vv[at] = pen->t[e].v;
      ++at;
    }
    size_t nnz = 0;
    if ((st = datamunge_linalg_coo_compress_f64(ri, ci, vv, count, &nnz)) != DATAMUNGE_OK) goto cg_done;
    for (size_t i = 0; i <= n; ++i) rp[i] = 0;
    datamunge_linalg_csr_row_ptr_from_coo(ri, nnz, n, rp);
    {
      datamunge_linalg_SparseCSR_f64 csr;
      csr.rows = n;
      csr.cols = n;
      csr.nnz = nnz;
      csr.row_ptr = rp;
      csr.col_idx = ci;
      csr.values = vv;
      datamunge_linalg_SparseCSR_diagonal_f64(csr, diag);
      datamunge_linalg_jacobi_inverse_f64(diag, n, inv);
      datamunge_linalg_SparseCSR_diagonal_f64(csr, diag);
      for (size_t i = 0; i < n; ++i)
        if (diag[i] <= 0.0) {
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: normal equations are singular (an unknown has no data)",
                               who);
          goto cg_done;
        }
      datamunge_linalg_SolverOptions so;
      so.tol = opt->tolerance;
      so.max_iter = opt->max_iterations ? opt->max_iterations : 10 * n;
      jacobi_ctx jc = {inv};
      datamunge_linalg_SolverResult_f64 res;
      memset(&res, 0, sizeof res);
      if ((st = datamunge_linalg_pcg_f64(csr_apply, &csr, jacobi_apply, &jc, rhs, n, x, so, &res)) != DATAMUNGE_OK)
        goto cg_done;
      if (!res.converged) {
        st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                             "%s: conjugate gradient did not converge (system may be singular)", who);
        goto cg_done;
      }
      *x_out = x;
      x = NULL;
    }
  cg_done:
    datamunge_free(ri);
    datamunge_free(ci);
    datamunge_free(vv);
    datamunge_free(rp);
    datamunge_free(diag);
    datamunge_free(inv);
    datamunge_free(x);
    datamunge_free(rhs);
    return st;
  }
}

/* ── Tensor fits ─────────────────────────────────────────────────────────── */

/** Shared worker of the tensor fits (C++ fit_tensor_impl()). */
static datamunge_status fit_tensor_impl(const basis_t* bases, size_t d, const pts_t* pts, const double* values,
                                        size_t value_count, int penalized, const double* lambdas, size_t lambda_count,
                                        int order, const datamunge_fda_SplineSolveOptions* options, const char* who,
                                        double** coef, size_t* count) {
  *coef = NULL;
  *count = 0;
  datamunge_fda_SplineSolveOptions defaults = datamunge_fda_spline_solve_options_default();
  if (!options) options = &defaults;
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: at least one basis is required", who);
  DATAMUNGE_TRY(validate_points(pts, values, value_count, d, who));
  datamunge_status st = DATAMUNGE_OK;
  size_t* shape = (size_t*)alloc_n(d, sizeof(size_t));
  size_t* strides = (size_t*)alloc_n(d, sizeof(size_t));
  rows_t rows;
  trips pen = {NULL, 0, 0};
  trow_ws w;
  memset(&rows, 0, sizeof rows);
  trow_init(&w);
  if (!shape || !strides) {
    st = oom();
    goto done;
  }
  for (size_t k = 0; k < d; ++k) shape[k] = bases[k].basis_size;
  const size_t n = strides_for(shape, d, strides);
  for (size_t i = 0; i < pts->count; ++i) {
    const kv* row = NULL;
    size_t rn = 0;
    if ((st = tensor_row(&w, bases, strides, d, pt_at(pts, i), &row, &rn)) != DATAMUNGE_OK) goto done;
    if ((st = rows_begin(&rows)) != DATAMUNGE_OK) goto done;
    for (size_t j = 0; j < rn; ++j)
      if ((st = rows_push(&rows, row[j].key, row[j].val)) != DATAMUNGE_OK) goto done;
    rows_end(&rows);
  }
  if (penalized) {
    if ((st = validate_lambdas(lambdas, lambda_count, d, who)) != DATAMUNGE_OK) goto done;
    if (order < 0) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: order must be nonnegative", who);
      goto done;
    }
    if ((st = penalty_rows(shape, d, lambdas, order, NULL, n, 1, NULL, &pen)) != DATAMUNGE_OK) goto done;
  }
  if ((st = solve_normal(n, &rows, values, &pen, options, who, coef)) != DATAMUNGE_OK) goto done;
  *count = n;
done:
  trow_free(&w);
  rows_free(&rows);
  datamunge_free(pen.t);
  datamunge_free(shape);
  datamunge_free(strides);
  return st;
}

datamunge_status datamunge_fda_fit_tensor_bspline(const basis_t* bases, size_t d, datamunge_fda_PointList points,
                                                  const double* values, size_t value_count,
                                                  const datamunge_fda_SplineSolveOptions* options, double** coef,
                                                  size_t* count) {
  const pts_t p = pts_of(points);
  return fit_tensor_impl(bases, d, &p, values, value_count, 0, NULL, 0, 0, options, "fit_tensor_bspline", coef, count);
}

datamunge_status datamunge_fda_fit_tensor_pspline(const basis_t* bases, size_t d, datamunge_fda_PointList points,
                                                  const double* values, size_t value_count, const double* lambdas,
                                                  size_t lambda_count, int order,
                                                  const datamunge_fda_SplineSolveOptions* options, double** coef,
                                                  size_t* count) {
  const pts_t p = pts_of(points);
  return fit_tensor_impl(bases, d, &p, values, value_count, 1, lambdas, lambda_count, order, options,
                         "fit_tensor_pspline", coef, count);
}

/* ── Orthant geometry ────────────────────────────────────────────────────── */

void datamunge_fda_orthant_child_box(const double* lo, const double* hi, size_t d, int slot, double* clo,
                                     double* chi) {
  for (size_t k = 0; k < d; ++k) {
    const double mid = 0.5 * (lo[k] + hi[k]);
    clo[k] = lo[k];
    chi[k] = hi[k];
    if ((slot >> k) & 1)
      clo[k] = mid;
    else
      chi[k] = mid;
  }
}

int datamunge_fda_orthant_slot_for(const double* lo, const double* hi, size_t d, const double* point) {
  int slot = 0;
  for (size_t k = 0; k < d; ++k) {
    const double mid = 0.5 * (lo[k] + hi[k]);
    if (point[k] > mid || point[k] == hi[k]) slot |= 1 << k;
  }
  return slot;
}

int datamunge_fda_orthant_contains(const double* lo, const double* hi, size_t d, const double* point) {
  for (size_t k = 0; k < d; ++k)
    if (!(point[k] >= lo[k] && point[k] <= hi[k])) return 0;
  return 1;
}

int datamunge_fda_orthant_overlaps(const double* lo, const double* hi, const double* blo, const double* bhi,
                                   size_t d) {
  for (size_t k = 0; k < d; ++k)
    if (hi[k] <= blo[k] || lo[k] >= bhi[k]) return 0;
  return 1;
}

/* ── Cell tree (C++ detail::OrthantCellTree) ─────────────────────────────── */

#define MAX_DIMS 20
#define NO_CHILDREN SIZE_MAX

typedef struct dm_tree {
  size_t d, arity;
  int count;
  size_t cap;
  double* lo;
  double* hi;
  int* depth;
  int* parent;
  size_t* coff;
  int* slots;
  size_t nslots, slots_cap;
  int** byd;
  size_t* byd_n;
  size_t* byd_cap;
  size_t ndepth, depth_cap;
  int max_depth;
} dm_tree;

static void tree_free(dm_tree* t) {
  datamunge_free(t->lo);
  datamunge_free(t->hi);
  datamunge_free(t->depth);
  datamunge_free(t->parent);
  datamunge_free(t->coff);
  datamunge_free(t->slots);
  for (size_t i = 0; i < t->ndepth; ++i) datamunge_free(t->byd[i]);
  datamunge_free(t->byd);
  datamunge_free(t->byd_n);
  datamunge_free(t->byd_cap);
  memset(t, 0, sizeof *t);
}

static datamunge_status tree_reserve_cells(dm_tree* t, size_t need) {
  if (need <= t->cap) return DATAMUNGE_OK;
  size_t c = t->cap;
  GROW_OR(t->depth, c, need, return oom());
  c = t->cap;
  GROW_OR(t->parent, c, need, return oom());
  c = t->cap;
  GROW_OR(t->coff, c, need, return oom());
  size_t cl = t->cap * t->d, ch = t->cap * t->d;
  if (need > SIZE_MAX / t->d) return oom();
  GROW_OR(t->lo, cl, need * t->d, return oom());
  GROW_OR(t->hi, ch, need * t->d, return oom());
  /* all arrays now hold at least `need` cells; record the smallest common capacity */
  t->cap = c;
  if (cl / t->d < t->cap) t->cap = cl / t->d;
  if (ch / t->d < t->cap) t->cap = ch / t->d;
  return DATAMUNGE_OK;
}

static datamunge_status tree_reserve_depth(dm_tree* t, size_t depth) {
  if (depth < t->ndepth) {
    GROW_OR(t->byd[depth], t->byd_cap[depth], t->byd_n[depth] + 1, return oom());
    return DATAMUNGE_OK;
  }
  /* depth == ndepth (children are one level deeper than an existing cell) */
  size_t c1 = t->depth_cap, c2 = t->depth_cap, c3 = t->depth_cap;
  GROW_OR(t->byd, c1, depth + 1, return oom());
  GROW_OR(t->byd_n, c2, depth + 1, return oom());
  GROW_OR(t->byd_cap, c3, depth + 1, return oom());
  t->depth_cap = c1 < c2 ? (c1 < c3 ? c1 : c3) : (c2 < c3 ? c2 : c3);
  while (t->ndepth <= depth) {
    t->byd[t->ndepth] = NULL;
    t->byd_n[t->ndepth] = 0;
    t->byd_cap[t->ndepth] = 0;
    ++t->ndepth;
  }
  GROW_OR(t->byd[depth], t->byd_cap[depth], 1, return oom());
  return DATAMUNGE_OK;
}

static datamunge_status tree_init(dm_tree* t, const double* lo, size_t nlo, const double* hi, size_t nhi) {
  memset(t, 0, sizeof *t);
  if (nlo == 0 || nlo != nhi)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hierarchical spline: domain corners must be non-empty and equal-sized");
  if (nlo > MAX_DIMS)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hierarchical spline: at most 20 dimensions are supported");
  for (size_t k = 0; k < nlo; ++k)
    if (!isfinite(lo[k]) || !isfinite(hi[k]) || !(lo[k] < hi[k]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "hierarchical spline: domain bounds must be finite with min < max");
  t->d = nlo;
  t->arity = (size_t)1 << nlo;
  datamunge_status st = tree_reserve_cells(t, 4);
  if (st == DATAMUNGE_OK) st = tree_reserve_depth(t, 0);
  if (st != DATAMUNGE_OK) {
    tree_free(t);
    return st;
  }
  memcpy(t->lo, lo, nlo * sizeof(double));
  memcpy(t->hi, hi, nlo * sizeof(double));
  t->depth[0] = 0;
  t->parent[0] = -1;
  t->coff[0] = NO_CHILDREN;
  t->byd[0][0] = 0;
  t->byd_n[0] = 1;
  t->count = 1;
  t->max_depth = 0;
  return DATAMUNGE_OK;
}

static datamunge_status tree_clone(dm_tree* dst, const dm_tree* src) {
  memset(dst, 0, sizeof *dst);
  dst->d = src->d;
  dst->arity = src->arity;
  const size_t n = (size_t)src->count;
  dst->lo = (double*)alloc_n(n * src->d, sizeof(double));
  dst->hi = (double*)alloc_n(n * src->d, sizeof(double));
  dst->depth = (int*)alloc_n(n, sizeof(int));
  dst->parent = (int*)alloc_n(n, sizeof(int));
  dst->coff = (size_t*)alloc_n(n, sizeof(size_t));
  dst->slots = (int*)alloc_n(src->nslots, sizeof(int));
  dst->byd = (int**)calloc_n(src->ndepth, sizeof(int*));
  dst->byd_n = (size_t*)alloc_n(src->ndepth, sizeof(size_t));
  dst->byd_cap = (size_t*)alloc_n(src->ndepth, sizeof(size_t));
  if (!dst->lo || !dst->hi || !dst->depth || !dst->parent || !dst->coff || !dst->slots || !dst->byd || !dst->byd_n ||
      !dst->byd_cap) {
    tree_free(dst);
    return oom();
  }
  dst->cap = n;
  dst->slots_cap = src->nslots;
  dst->depth_cap = src->ndepth;
  memcpy(dst->lo, src->lo, n * src->d * sizeof(double));
  memcpy(dst->hi, src->hi, n * src->d * sizeof(double));
  memcpy(dst->depth, src->depth, n * sizeof(int));
  memcpy(dst->parent, src->parent, n * sizeof(int));
  memcpy(dst->coff, src->coff, n * sizeof(size_t));
  if (src->nslots) memcpy(dst->slots, src->slots, src->nslots * sizeof(int));
  dst->nslots = src->nslots;
  for (size_t i = 0; i < src->ndepth; ++i) {
    dst->byd[i] = (int*)alloc_n(src->byd_n[i], sizeof(int));
    if (!dst->byd[i]) {
      dst->ndepth = i;
      tree_free(dst);
      return oom();
    }
    if (src->byd_n[i]) memcpy(dst->byd[i], src->byd[i], src->byd_n[i] * sizeof(int));
    dst->byd_n[i] = dst->byd_cap[i] = src->byd_n[i];
    dst->ndepth = i + 1;
  }
  dst->count = src->count;
  dst->max_depth = src->max_depth;
  return DATAMUNGE_OK;
}

static const double* tree_lo(const dm_tree* t, int cell) { return t->lo + (size_t)cell * t->d; }
static const double* tree_hi(const dm_tree* t, int cell) { return t->hi + (size_t)cell * t->d; }

static datamunge_status tree_check(const dm_tree* t, int cell) {
  if (cell < 0 || cell >= t->count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "hierarchical spline: invalid cell id");
  return DATAMUNGE_OK;
}

static datamunge_status tree_check_slot(const dm_tree* t, int slot) {
  if (slot < 0 || (size_t)slot >= t->arity)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "hierarchical spline: child slot out of range");
  return DATAMUNGE_OK;
}

static int tree_child(const dm_tree* t, int cell, int slot) {
  const size_t off = t->coff[cell];
  return off == NO_CHILDREN ? -1 : t->slots[off + (size_t)slot];
}

static datamunge_status tree_ensure_child(dm_tree* t, int cell, int slot, int* out) {
  size_t off = t->coff[cell];
  if (off != NO_CHILDREN && t->slots[off + (size_t)slot] >= 0) {
    *out = t->slots[off + (size_t)slot];
    return DATAMUNGE_OK;
  }
  if (t->count == INT32_MAX) return oom();
  if (off == NO_CHILDREN) GROW_OR(t->slots, t->slots_cap, t->nslots + t->arity, return oom());
  DATAMUNGE_TRY(tree_reserve_cells(t, (size_t)t->count + 1));
  const int depth = t->depth[cell] + 1;
  DATAMUNGE_TRY(tree_reserve_depth(t, (size_t)depth));
  if (off == NO_CHILDREN) {
    off = t->nslots;
    for (size_t s = 0; s < t->arity; ++s) t->slots[off + s] = -1;
    t->coff[cell] = off;
    t->nslots += t->arity;
  }
  const int id = t->count;
  datamunge_fda_orthant_child_box(tree_lo(t, cell), tree_hi(t, cell), t->d, slot, t->lo + (size_t)id * t->d,
                                  t->hi + (size_t)id * t->d);
  t->depth[id] = depth;
  t->parent[id] = cell;
  t->coff[id] = NO_CHILDREN;
  t->slots[off + (size_t)slot] = id;
  t->byd[depth][t->byd_n[depth]++] = id;
  if (t->max_depth < depth) t->max_depth = depth;
  ++t->count;
  *out = id;
  return DATAMUNGE_OK;
}

static int tree_contains(const dm_tree* t, int cell, const double* point) {
  return datamunge_fda_orthant_contains(tree_lo(t, cell), tree_hi(t, cell), t->d, point);
}

static int tree_slot_for(const dm_tree* t, int cell, const double* point) {
  return datamunge_fda_orthant_slot_for(tree_lo(t, cell), tree_hi(t, cell), t->d, point);
}

static datamunge_status tree_locate(const dm_tree* t, const double* point, size_t n, int* out) {
  if (n != t->d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hierarchical spline: point dimension mismatch");
  if (!tree_contains(t, 0, point)) {
    *out = -1;
    return DATAMUNGE_OK;
  }
  int cell = 0;
  for (;;) {
    const int c = tree_child(t, cell, tree_slot_for(t, cell, point));
    if (c < 0) break;
    cell = c;
  }
  *out = cell;
  return DATAMUNGE_OK;
}

static int tree_covered_impl(const dm_tree* t, int cell, int target, const double* blo, const double* bhi) {
  if (!datamunge_fda_orthant_overlaps(tree_lo(t, cell), tree_hi(t, cell), blo, bhi, t->d)) return 1;
  if (t->depth[cell] >= target) return 1;
  double clo[MAX_DIMS], chi[MAX_DIMS];
  for (size_t slot = 0; slot < t->arity; ++slot) {
    datamunge_fda_orthant_child_box(tree_lo(t, cell), tree_hi(t, cell), t->d, (int)slot, clo, chi);
    if (!datamunge_fda_orthant_overlaps(clo, chi, blo, bhi, t->d)) continue;
    const int c = tree_child(t, cell, (int)slot);
    if (c < 0 || !tree_covered_impl(t, c, target, blo, bhi)) return 0;
  }
  return 1;
}

static int tree_covered_to_depth(const dm_tree* t, int target, const double* blo, const double* bhi) {
  if (target > t->max_depth) return !datamunge_fda_orthant_overlaps(tree_lo(t, 0), tree_hi(t, 0), blo, bhi, t->d);
  return tree_covered_impl(t, 0, target, blo, bhi);
}

/* ── Hierarchical B-splines ──────────────────────────────────────────────── */

struct datamunge_fda_HierarchicalBSpline {
  dm_tree tree;
  tensor_t* patches; /* per cell; bases == NULL when absent */
  size_t pcap;
};

static datamunge_status hb_reserve(datamunge_fda_HierarchicalBSpline* h, size_t need) {
  if (need <= h->pcap) return DATAMUNGE_OK;
  const size_t old = h->pcap;
  GROW_OR(h->patches, h->pcap, need, return oom());
  memset(h->patches + old, 0, (h->pcap - old) * sizeof(tensor_t));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_create(const double* lo, size_t nlo, const double* hi, size_t nhi,
                                                          datamunge_fda_HierarchicalBSpline** out) {
  *out = NULL;
  datamunge_fda_HierarchicalBSpline* h = (datamunge_fda_HierarchicalBSpline*)datamunge_calloc(1, sizeof *h);
  if (!h) return oom();
  datamunge_status st = tree_init(&h->tree, lo, nlo, hi, nhi);
  if (st == DATAMUNGE_OK) st = hb_reserve(h, 4);
  if (st != DATAMUNGE_OK) {
    datamunge_fda_HierarchicalBSpline_free(h);
    return st;
  }
  *out = h;
  return DATAMUNGE_OK;
}

void datamunge_fda_HierarchicalBSpline_free(datamunge_fda_HierarchicalBSpline* h) {
  if (!h) return;
  for (size_t i = 0; i < h->pcap; ++i) tensor_free(&h->patches[i]);
  datamunge_free(h->patches);
  tree_free(&h->tree);
  datamunge_free(h);
}

datamunge_status datamunge_fda_HierarchicalBSpline_clone(const datamunge_fda_HierarchicalBSpline* src,
                                                         datamunge_fda_HierarchicalBSpline** out) {
  *out = NULL;
  datamunge_fda_HierarchicalBSpline* h = (datamunge_fda_HierarchicalBSpline*)datamunge_calloc(1, sizeof *h);
  if (!h) return oom();
  datamunge_status st = tree_clone(&h->tree, &src->tree);
  if (st == DATAMUNGE_OK) st = hb_reserve(h, (size_t)src->tree.count);
  for (int c = 0; st == DATAMUNGE_OK && c < src->tree.count; ++c) {
    const tensor_t* p = &src->patches[c];
    if (p->bases) st = tensor_make(&h->patches[c], p->bases, p->dims, p->coef, p->count, p->strides);
  }
  if (st != DATAMUNGE_OK) {
    datamunge_fda_HierarchicalBSpline_free(h);
    return st;
  }
  *out = h;
  return DATAMUNGE_OK;
}

size_t datamunge_fda_HierarchicalBSpline_dimensions(const datamunge_fda_HierarchicalBSpline* h) {
  return h ? h->tree.d : 0;
}

int datamunge_fda_HierarchicalBSpline_cell_count(const datamunge_fda_HierarchicalBSpline* h) {
  return h ? h->tree.count : 0;
}

datamunge_status datamunge_fda_HierarchicalBSpline_parent(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                          int* out) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  *out = h->tree.parent[cell];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_child(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                         int slot, int* out) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  DATAMUNGE_TRY(tree_check_slot(&h->tree, slot));
  *out = tree_child(&h->tree, cell, slot);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_depth(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                         int* out) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  *out = h->tree.depth[cell];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_cell_box(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                            double* cmin, double* cmax) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  if (cmin) memcpy(cmin, tree_lo(&h->tree, cell), h->tree.d * sizeof(double));
  if (cmax) memcpy(cmax, tree_hi(&h->tree, cell), h->tree.d * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_locate(const datamunge_fda_HierarchicalBSpline* h,
                                                          const double* point, size_t n, int* out) {
  return tree_locate(&h->tree, point, n, out);
}

datamunge_status datamunge_fda_HierarchicalBSpline_has_spline(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                              int* out) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  *out = h->patches[cell].bases != NULL;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_spline(const datamunge_fda_HierarchicalBSpline* h, int cell,
                                                          datamunge_fda_TensorBSplineView* out) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  const tensor_t* p = &h->patches[cell];
  if (!p->bases) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HierarchicalBSpline::spline: cell has no patch");
  *out = tensor_view(p, p->coef);
  return DATAMUNGE_OK;
}

static datamunge_status hb_check_patch(const datamunge_fda_HierarchicalBSpline* h,
                                       const datamunge_fda_TensorBSplineView* s) {
  if (s->dims != h->tree.d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HierarchicalBSpline: patch dimension does not match the hierarchy");
  return DATAMUNGE_OK;
}

static datamunge_status hb_store(datamunge_fda_HierarchicalBSpline* h, int cell,
                                 const datamunge_fda_TensorBSplineView* s) {
  tensor_t t;
  DATAMUNGE_TRY(tensor_make(&t, s->bases, s->dims, s->coefficients, s->coefficient_count, s->strides));
  tensor_free(&h->patches[cell]);
  h->patches[cell] = t;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_set_spline(datamunge_fda_HierarchicalBSpline* h, int cell,
                                                              const datamunge_fda_TensorBSplineView* s) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  DATAMUNGE_TRY(hb_check_patch(h, s));
  return hb_store(h, cell, s);
}

datamunge_status datamunge_fda_HierarchicalBSpline_clear_spline(datamunge_fda_HierarchicalBSpline* h, int cell) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  tensor_free(&h->patches[cell]);
  return DATAMUNGE_OK;
}

static datamunge_status hb_make_child(datamunge_fda_HierarchicalBSpline* h, int cell, int slot, int* out) {
  DATAMUNGE_TRY(hb_reserve(h, (size_t)h->tree.count + 1));
  return tree_ensure_child(&h->tree, cell, slot, out);
}

datamunge_status datamunge_fda_HierarchicalBSpline_subdivide(datamunge_fda_HierarchicalBSpline* h, int cell,
                                                             int* children) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  for (size_t s = 0; s < h->tree.arity; ++s) DATAMUNGE_TRY(hb_make_child(h, cell, (int)s, &children[s]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_refine(datamunge_fda_HierarchicalBSpline* h, int cell, int slot,
                                                          const datamunge_fda_TensorBSplineView* s, int* child) {
  DATAMUNGE_TRY(tree_check(&h->tree, cell));
  DATAMUNGE_TRY(tree_check_slot(&h->tree, slot));
  if (s) DATAMUNGE_TRY(hb_check_patch(h, s));
  int c = -1;
  DATAMUNGE_TRY(hb_make_child(h, cell, slot, &c));
  if (s) DATAMUNGE_TRY(hb_store(h, c, s));
  *child = c;
  return DATAMUNGE_OK;
}

static datamunge_status hb_refine_region_impl(datamunge_fda_HierarchicalBSpline* h, int cell, const double* lo,
                                              const double* hi, int depth, datamunge_fda_PatchFactory factory,
                                              void* user) {
  if (h->tree.depth[cell] >= depth) return DATAMUNGE_OK;
  double clo[MAX_DIMS], chi[MAX_DIMS];
  for (size_t s = 0; s < h->tree.arity; ++s) {
    datamunge_fda_orthant_child_box(tree_lo(&h->tree, cell), tree_hi(&h->tree, cell), h->tree.d, (int)s, clo, chi);
    if (!datamunge_fda_orthant_overlaps(clo, chi, lo, hi, h->tree.d)) continue;
    int c = -1;
    DATAMUNGE_TRY(hb_make_child(h, cell, (int)s, &c));
    if (factory) {
      datamunge_fda_TensorBSplineView patch;
      int has = 0;
      memset(&patch, 0, sizeof patch);
      DATAMUNGE_TRY(factory(user, c, clo, chi, h->tree.d, &patch, &has));
      if (has) {
        DATAMUNGE_TRY(hb_check_patch(h, &patch));
        DATAMUNGE_TRY(hb_store(h, c, &patch));
      }
    }
    DATAMUNGE_TRY(hb_refine_region_impl(h, c, lo, hi, depth, factory, user));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_refine_region(datamunge_fda_HierarchicalBSpline* h,
                                                                 const double* lo, size_t nlo, const double* hi,
                                                                 size_t nhi, int depth,
                                                                 datamunge_fda_PatchFactory factory, void* user) {
  DATAMUNGE_TRY(validate_box(lo, nlo, hi, nhi, h->tree.d, "HierarchicalBSpline::refine_region"));
  return hb_refine_region_impl(h, 0, lo, hi, depth, factory, user);
}

static datamunge_status hb_eval_ws(const datamunge_fda_HierarchicalBSpline* h, trow_ws* w, const double* point,
                                   size_t n, double* value) {
  const dm_tree* t = &h->tree;
  if (n != t->d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HierarchicalBSpline::evaluate: point dimension mismatch");
  if (!tree_contains(t, 0, point))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HierarchicalBSpline::evaluate: point lies outside the domain");
  double local[MAX_DIMS];
  double v = 0.0;
  int cell = 0;
  while (cell >= 0) {
    const tensor_t* p = &h->patches[cell];
    if (p->bases) {
      const double* lo = tree_lo(t, cell);
      const double* hi = tree_hi(t, cell);
      for (size_t k = 0; k < n; ++k) local[k] = (point[k] - lo[k]) / (hi[k] - lo[k]);
      const datamunge_fda_TensorBSplineView view = tensor_view(p, p->coef);
      double pv = 0.0;
      DATAMUNGE_TRY(tensor_eval_ws(w, &view, local, n, &pv));
      v += pv;
    }
    const int c = tree_child(t, cell, tree_slot_for(t, cell, point));
    cell = (c >= 0 && tree_contains(t, c, point)) ? c : -1;
  }
  *value = v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_HierarchicalBSpline_evaluate(const datamunge_fda_HierarchicalBSpline* h,
                                                            const double* point, size_t n, double* value) {
  trow_ws w;
  trow_init(&w);
  const datamunge_status st = hb_eval_ws(h, &w, point, n, value);
  trow_free(&w);
  return st;
}

static datamunge_status hb_point_eval(const void* ctx, trow_ws* w, const double* point, size_t d, double* out) {
  return hb_eval_ws((const datamunge_fda_HierarchicalBSpline*)ctx, w, point, d, out);
}

datamunge_status datamunge_fda_HierarchicalBSpline_evaluate_grid(const datamunge_fda_HierarchicalBSpline* h,
                                                                 const double* const* axes, const size_t* sizes,
                                                                 size_t count, double* out) {
  return grid_eval(h->tree.d, axes, sizes, count, hb_point_eval, h, "HierarchicalBSpline::evaluate_grid", out);
}

datamunge_status datamunge_fda_HierarchicalBSpline_fit_cell(datamunge_fda_HierarchicalBSpline* h, int cell,
                                                            const basis_t* bases, size_t nb,
                                                            datamunge_fda_PointList points, const double* values,
                                                            size_t value_count, const double* lambdas,
                                                            size_t lambda_count, int order,
                                                            const datamunge_fda_SplineSolveOptions* options) {
  const char* who = lambdas ? "HierarchicalBSpline::fit_cell_penalized" : "HierarchicalBSpline::fit_cell";
  const dm_tree* t = &h->tree;
  DATAMUNGE_TRY(tree_check(t, cell));
  if (h->patches[cell].bases)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: cell already has a patch; clear_spline() first to refit",
                           who);
  const pts_t p = pts_of(points);
  DATAMUNGE_TRY(validate_points(&p, values, value_count, t->d, who));
  const size_t n = p.count, d = t->d;
  double* local = (double*)alloc_n(n * d, sizeof(double));
  double* residual = (double*)alloc_n(n, sizeof(double));
  double* coef = NULL;
  size_t count = 0;
  datamunge_status st = DATAMUNGE_OK;
  trow_ws w;
  trow_init(&w);
  if (!local || !residual || (d && n > SIZE_MAX / d)) {
    st = oom();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    const double* x = pt_at(&p, i);
    if (!tree_contains(t, cell, x)) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: point lies outside the cell", who);
      goto done;
    }
    const double* lo = tree_lo(t, cell);
    const double* hi = tree_hi(t, cell);
    for (size_t k = 0; k < d; ++k) local[i * d + k] = (x[k] - lo[k]) / (hi[k] - lo[k]);
    double e = 0.0;
    if ((st = hb_eval_ws(h, &w, x, d, &e)) != DATAMUNGE_OK) goto done;
    residual[i] = values[i] - e;
  }
  {
    pts_t lp = {NULL, NULL, local, n, d};
    if ((st = fit_tensor_impl(bases, nb, &lp, residual, n, lambdas != NULL, lambdas, lambda_count, order, options, who,
                              &coef, &count)) != DATAMUNGE_OK)
      goto done;
  }
  {
    size_t sbuf[MAX_DIMS + 1];
    size_t* strides = nb <= MAX_DIMS ? sbuf : (size_t*)alloc_n(nb, sizeof(size_t));
    if (!strides) {
      st = oom();
      goto done;
    }
    size_t acc = 1;
    for (size_t k = nb; k-- > 0;) {
      strides[k] = acc;
      acc *= bases[k].basis_size;
    }
    datamunge_fda_TensorBSplineView v = {nb, bases, strides, coef, count};
    st = hb_check_patch(h, &v);
    if (st == DATAMUNGE_OK) st = hb_store(h, cell, &v);
    if (strides != sbuf) datamunge_free(strides);
  }
done:
  trow_free(&w);
  datamunge_free(local);
  datamunge_free(residual);
  datamunge_free(coef);
  return st;
}

/* ── Truncated hierarchical B-splines ────────────────────────────────────── */

/** Refinement operator of one axis between two levels: rows (CSR) and columns (CSC). */
typedef struct axis_op {
  size_t m, n; /* refined size, coarse size */
  size_t* rptr;
  size_t* rcol;
  double* rval;
  size_t* cptr;
  size_t* crow;
  double* cval;
} axis_op;

static void axis_op_free(axis_op* o) {
  datamunge_free(o->rptr);
  datamunge_free(o->rcol);
  datamunge_free(o->rval);
  datamunge_free(o->cptr);
  datamunge_free(o->crow);
  datamunge_free(o->cval);
  memset(o, 0, sizeof *o);
}

static datamunge_status axis_op_copy(axis_op* dst, const axis_op* src) {
  memset(dst, 0, sizeof *dst);
  const size_t nnz = src->rptr[src->m];
  dst->rptr = (size_t*)alloc_n(src->m + 1, sizeof(size_t));
  dst->rcol = (size_t*)alloc_n(nnz, sizeof(size_t));
  dst->rval = (double*)alloc_n(nnz, sizeof(double));
  dst->cptr = (size_t*)alloc_n(src->n + 1, sizeof(size_t));
  dst->crow = (size_t*)alloc_n(nnz, sizeof(size_t));
  dst->cval = (double*)alloc_n(nnz, sizeof(double));
  if (!dst->rptr || !dst->rcol || !dst->rval || !dst->cptr || !dst->crow || !dst->cval) {
    axis_op_free(dst);
    return oom();
  }
  dst->m = src->m;
  dst->n = src->n;
  memcpy(dst->rptr, src->rptr, (src->m + 1) * sizeof(size_t));
  memcpy(dst->cptr, src->cptr, (src->n + 1) * sizeof(size_t));
  if (nnz) {
    memcpy(dst->rcol, src->rcol, nnz * sizeof(size_t));
    memcpy(dst->rval, src->rval, nnz * sizeof(double));
    memcpy(dst->crow, src->crow, nnz * sizeof(size_t));
    memcpy(dst->cval, src->cval, nnz * sizeof(double));
  }
  return DATAMUNGE_OK;
}

/** Builds the operator from refinement rows (takes ownership of the row arrays on success). */
static datamunge_status axis_op_from(axis_op* o, datamunge_fda_BSplineRefinement* r) {
  memset(o, 0, sizeof *o);
  const size_t nnz = r->nnz;
  o->cptr = (size_t*)calloc_n(r->cols + 1, sizeof(size_t));
  o->crow = (size_t*)alloc_n(nnz, sizeof(size_t));
  o->cval = (double*)alloc_n(nnz, sizeof(double));
  if (!o->cptr || !o->crow || !o->cval) {
    axis_op_free(o);
    return oom();
  }
  for (size_t e = 0; e < nnz; ++e) ++o->cptr[r->col_idx[e] + 1];
  for (size_t j = 0; j < r->cols; ++j) o->cptr[j + 1] += o->cptr[j];
  size_t* fill = (size_t*)alloc_n(r->cols, sizeof(size_t));
  if (!fill) {
    axis_op_free(o);
    return oom();
  }
  memcpy(fill, o->cptr, r->cols * sizeof(size_t));
  for (size_t i = 0; i < r->rows; ++i)
    for (size_t e = r->row_ptr[i]; e < r->row_ptr[i + 1]; ++e) {
      const size_t at = fill[r->col_idx[e]]++;
      o->crow[at] = i;
      o->cval[at] = r->values[e];
    }
  datamunge_free(fill);
  o->m = r->rows;
  o->n = r->cols;
  o->rptr = r->row_ptr;
  o->rcol = r->col_idx;
  o->rval = r->values;
  r->row_ptr = NULL;
  r->col_idx = NULL;
  r->values = NULL;
  return DATAMUNGE_OK;
}

struct datamunge_fda_TruncatedHierarchicalBSpline {
  dm_tree tree;
  size_t d;
  int levels;
  size_t lcap;
  tensor_t* lv;            /* per level: bases + strides (coef NULL) */
  axis_op* ops;            /* ops[l * d + k]: axis k, level l -> l + 1 */
  datamunge_u64map* cache; /* per level: flat -> inside(level, flat) */
  size_t* slot;            /* accumulator slot table (SIZE_MAX = free), sized to the finest level */
  size_t slot_cap;
};

/** Makes the slot table cover every level. */
static datamunge_status thb_slots(datamunge_fda_TruncatedHierarchicalBSpline* s) {
  size_t need = 0;
  for (int l = 0; l < s->levels; ++l)
    if (s->lv[l].count > need) need = s->lv[l].count;
  if (need <= s->slot_cap) return DATAMUNGE_OK;
  if (need > SIZE_MAX / sizeof(size_t)) return oom();
  size_t* t = (size_t*)datamunge_realloc(s->slot, need * sizeof(size_t));
  if (!t) return oom();
  for (size_t i = s->slot_cap; i < need; ++i) t[i] = SIZE_MAX;
  s->slot = t;
  s->slot_cap = need;
  return DATAMUNGE_OK;
}

static void thb_free_levels(datamunge_fda_TruncatedHierarchicalBSpline* s) {
  for (int l = 0; l < s->levels; ++l) {
    tensor_free(&s->lv[l]);
    datamunge_u64map_free(&s->cache[l]);
    if (l + 1 < s->levels)
      for (size_t k = 0; k < s->d; ++k) axis_op_free(&s->ops[(size_t)l * s->d + k]);
  }
  datamunge_free(s->lv);
  datamunge_free(s->ops);
  datamunge_free(s->cache);
  s->lv = NULL;
  s->ops = NULL;
  s->cache = NULL;
  s->levels = 0;
  s->lcap = 0;
}

void datamunge_fda_TruncatedHierarchicalBSpline_free(datamunge_fda_TruncatedHierarchicalBSpline* s) {
  if (!s) return;
  thb_free_levels(s);
  tree_free(&s->tree);
  datamunge_free(s->slot);
  datamunge_free(s);
}

static datamunge_status thb_reserve_levels(datamunge_fda_TruncatedHierarchicalBSpline* s, size_t need) {
  if (need <= s->lcap) return DATAMUNGE_OK;
  size_t c1 = s->lcap, c2 = s->lcap, c3 = s->lcap * s->d;
  GROW_OR(s->lv, c1, need, return oom());
  GROW_OR(s->cache, c2, need, return oom());
  if (need > SIZE_MAX / s->d) return oom();
  GROW_OR(s->ops, c3, need * s->d, return oom());
  size_t c = c1 < c2 ? c1 : c2;
  if (c3 / s->d < c) c = c3 / s->d;
  s->lcap = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_create(const datamunge_fda_TensorBSplineView* base,
                                                                   datamunge_fda_TruncatedHierarchicalBSpline** out) {
  *out = NULL;
  const size_t d = base->dims;
  double lo[MAX_DIMS + 1] = {0}, hi[MAX_DIMS + 1] = {0};
  if (d == 0 || d > MAX_DIMS) {
    dm_tree t;
    return tree_init(&t, lo, d, hi, d); /* reports the dimension error */
  }
  for (size_t k = 0; k < d; ++k) {
    lo[k] = base->bases[k].knots[base->bases[k].degree];
    hi[k] = base->bases[k].knots[base->bases[k].basis_size];
  }
  datamunge_fda_TruncatedHierarchicalBSpline* s =
      (datamunge_fda_TruncatedHierarchicalBSpline*)datamunge_calloc(1, sizeof *s);
  if (!s) return oom();
  datamunge_status st = tree_init(&s->tree, lo, d, hi, d);
  for (size_t k = 0; st == DATAMUNGE_OK && k < d; ++k) st = require_clamped(&base->bases[k], "TruncatedHierarchicalBSpline");
  if (st == DATAMUNGE_OK) {
    s->d = d;
    st = thb_reserve_levels(s, 4);
  }
  if (st == DATAMUNGE_OK) st = tensor_make(&s->lv[0], base->bases, d, NULL, base->coefficient_count, base->strides);
  if (st != DATAMUNGE_OK) {
    datamunge_fda_TruncatedHierarchicalBSpline_free(s);
    return st;
  }
  datamunge_u64map_init(&s->cache[0]);
  s->levels = 1;
  *out = s;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_clone(const datamunge_fda_TruncatedHierarchicalBSpline* src,
                                                                  datamunge_fda_TruncatedHierarchicalBSpline** out) {
  *out = NULL;
  datamunge_fda_TruncatedHierarchicalBSpline* s =
      (datamunge_fda_TruncatedHierarchicalBSpline*)datamunge_calloc(1, sizeof *s);
  if (!s) return oom();
  s->d = src->d;
  const size_t d = src->d;
  const int nl = src->levels;
  int made_lv = 0;
  size_t made_ops = 0;
  datamunge_status st = tree_clone(&s->tree, &src->tree);
  if (st == DATAMUNGE_OK) st = thb_reserve_levels(s, (size_t)nl);
  for (int l = 0; st == DATAMUNGE_OK && l < nl; ++l) {
    const tensor_t* L = &src->lv[l];
    st = tensor_make(&s->lv[l], L->bases, L->dims, NULL, L->count, L->strides);
    if (st != DATAMUNGE_OK) break;
    st = u64map_copy(&s->cache[l], &src->cache[l]);
    if (st != DATAMUNGE_OK) {
      tensor_free(&s->lv[l]);
      break;
    }
    made_lv = l + 1;
  }
  const size_t nops = nl > 1 ? (size_t)(nl - 1) * d : 0;
  for (size_t i = 0; st == DATAMUNGE_OK && i < nops; ++i) {
    st = axis_op_copy(&s->ops[i], &src->ops[i]);
    if (st == DATAMUNGE_OK) made_ops = i + 1;
  }
  if (st != DATAMUNGE_OK) {
    for (int l = 0; l < made_lv; ++l) {
      tensor_free(&s->lv[l]);
      datamunge_u64map_free(&s->cache[l]);
    }
    for (size_t i = 0; i < made_ops; ++i) axis_op_free(&s->ops[i]);
    s->levels = 0;
    datamunge_fda_TruncatedHierarchicalBSpline_free(s);
    return st;
  }
  s->levels = nl;
  *out = s;
  return DATAMUNGE_OK;
}

size_t datamunge_fda_TruncatedHierarchicalBSpline_dimensions(const datamunge_fda_TruncatedHierarchicalBSpline* s) {
  return s ? s->d : 0;
}

int datamunge_fda_TruncatedHierarchicalBSpline_level_count(const datamunge_fda_TruncatedHierarchicalBSpline* s) {
  return s ? s->levels : 0;
}

int datamunge_fda_TruncatedHierarchicalBSpline_cell_count(const datamunge_fda_TruncatedHierarchicalBSpline* s) {
  return s ? s->tree.count : 0;
}

size_t datamunge_fda_TruncatedHierarchicalBSpline_level_size(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                             int level) {
  if (!s || level < 0 || level >= s->levels) return 0;
  return s->lv[level].count;
}

static datamunge_status thb_check_level(const datamunge_fda_TruncatedHierarchicalBSpline* s, int level) {
  if (level < 0 || level >= s->levels)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "TruncatedHierarchicalBSpline: level out of range");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_level_view(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const double* net,
    datamunge_fda_TensorBSplineView* out) {
  DATAMUNGE_TRY(thb_check_level(s, level));
  *out = tensor_view(&s->lv[level], net);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine_net(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const double* coarse, double* fine) {
  if (level < 0 || level + 1 >= s->levels)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "TruncatedHierarchicalBSpline: level out of range");
  const tensor_t* L = &s->lv[level];
  const size_t d = s->d;
  size_t shape[MAX_DIMS];
  for (size_t k = 0; k < d; ++k) shape[k] = L->bases[k].basis_size;
  double* net = (double*)alloc_n(L->count, sizeof(double));
  if (!net) return oom();
  memcpy(net, coarse, L->count * sizeof(double));
  for (size_t k = 0; k < d; ++k) {
    const axis_op* o = &s->ops[(size_t)level * d + k];
    double* next = NULL;
    const datamunge_status st = apply_axis(net, shape, d, k, o->m, o->rptr, o->rcol, o->rval, &next);
    datamunge_free(net);
    if (st != DATAMUNGE_OK) return st;
    net = next;
  }
  memcpy(fine, net, s->lv[level + 1].count * sizeof(double));
  datamunge_free(net);
  return DATAMUNGE_OK;
}

/** Adds levels until @p level exists (C++ ensure_level(), without the nets). */
static datamunge_status thb_ensure_level(datamunge_fda_TruncatedHierarchicalBSpline* s, int level) {
  const size_t d = s->d;
  while (s->levels <= level) {
    DATAMUNGE_TRY(thb_reserve_levels(s, (size_t)s->levels + 1));
    const tensor_t* top = &s->lv[s->levels - 1];
    datamunge_fda_BSplineRefinement refs[MAX_DIMS];
    axis_op ops[MAX_DIMS];
    basis_t bases[MAX_DIMS];
    size_t sizes[MAX_DIMS], strides[MAX_DIMS];
    memset(refs, 0, sizeof refs);
    memset(ops, 0, sizeof ops);
    datamunge_status st = DATAMUNGE_OK;
    size_t k = 0;
    for (; k < d; ++k) {
      if ((st = dyadic_rows(&top->bases[k], "TruncatedHierarchicalBSpline", &refs[k])) != DATAMUNGE_OK) break;
      if ((st = axis_op_from(&ops[k], &refs[k])) != DATAMUNGE_OK) break;
      bases[k].degree = refs[k].degree;
      bases[k].knots = refs[k].knots;
      bases[k].knot_count = refs[k].knot_count;
      bases[k].basis_size = refs[k].rows;
      sizes[k] = refs[k].rows;
    }
    size_t total = 1;
    if (st == DATAMUNGE_OK) {
      for (size_t j = 0; j < d; ++j) total *= sizes[j];
      st = datamunge_fda_tensor_bspline_check(sizes, d, total, strides);
    }
    tensor_t lv;
    memset(&lv, 0, sizeof lv);
    if (st == DATAMUNGE_OK) st = tensor_make(&lv, bases, d, NULL, total, strides);
    for (size_t j = 0; j < d; ++j) datamunge_fda_BSplineRefinement_clear(&refs[j]);
    if (st != DATAMUNGE_OK) {
      for (size_t j = 0; j < d; ++j) axis_op_free(&ops[j]);
      return st;
    }
    const int l = s->levels;
    for (size_t j = 0; j < d; ++j) s->ops[(size_t)(l - 1) * d + j] = ops[j];
    s->lv[l] = lv;
    datamunge_u64map_init(&s->cache[l]);
    s->levels = l + 1;
  }
  return DATAMUNGE_OK;
}

static void thb_invalidate(datamunge_fda_TruncatedHierarchicalBSpline* s) {
  for (int l = 0; l < s->levels; ++l) u64map_clear(&s->cache[l]);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_parent(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                   int cell, int* out) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  *out = s->tree.parent[cell];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_child(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                  int cell, int slot, int* out) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  DATAMUNGE_TRY(tree_check_slot(&s->tree, slot));
  *out = tree_child(&s->tree, cell, slot);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_depth(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                  int cell, int* out) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  *out = s->tree.depth[cell];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_cell_box(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, int cell, double* cmin, double* cmax) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  if (cmin) memcpy(cmin, tree_lo(&s->tree, cell), s->d * sizeof(double));
  if (cmax) memcpy(cmax, tree_hi(&s->tree, cell), s->d * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_locate(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                   const double* point, size_t n, int* out) {
  return tree_locate(&s->tree, point, n, out);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                   int cell, int slot, int* child) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  DATAMUNGE_TRY(tree_check_slot(&s->tree, slot));
  DATAMUNGE_TRY(thb_ensure_level(s, s->tree.depth[cell] + 1));
  DATAMUNGE_TRY(tree_ensure_child(&s->tree, cell, slot, child));
  thb_invalidate(s);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_subdivide(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                      int cell, int* children) {
  DATAMUNGE_TRY(tree_check(&s->tree, cell));
  DATAMUNGE_TRY(thb_ensure_level(s, s->tree.depth[cell] + 1));
  datamunge_status st = DATAMUNGE_OK;
  for (size_t k = 0; k < s->tree.arity && st == DATAMUNGE_OK; ++k)
    st = tree_ensure_child(&s->tree, cell, (int)k, &children[k]);
  thb_invalidate(s);
  return st;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_refine_region(
    datamunge_fda_TruncatedHierarchicalBSpline* s, const double* lo, size_t nlo, const double* hi, size_t nhi,
    int depth) {
  DATAMUNGE_TRY(validate_box(lo, nlo, hi, nhi, s->d, "TruncatedHierarchicalBSpline::refine_region"));
  int* stack = NULL;
  size_t sn = 0, scap = 0;
  GROW_OR(stack, scap, 16, return oom());
  stack[sn++] = 0;
  datamunge_status st = DATAMUNGE_OK;
  double clo[MAX_DIMS], chi[MAX_DIMS];
  while (sn > 0 && st == DATAMUNGE_OK) {
    const int cell = stack[--sn];
    if (s->tree.depth[cell] >= depth) continue;
    for (size_t k = 0; k < s->tree.arity; ++k) {
      datamunge_fda_orthant_child_box(tree_lo(&s->tree, cell), tree_hi(&s->tree, cell), s->d, (int)k, clo, chi);
      if (!datamunge_fda_orthant_overlaps(clo, chi, lo, hi, s->d)) continue;
      if ((st = thb_ensure_level(s, s->tree.depth[cell] + 1)) != DATAMUNGE_OK) goto out;
      GROW_OR(stack, scap, sn + 1, st = oom(); goto out);
      int c = -1;
      if ((st = tree_ensure_child(&s->tree, cell, (int)k, &c)) != DATAMUNGE_OK) goto out;
      stack[sn++] = c;
    }
  }
out:
  datamunge_free(stack);
  thb_invalidate(s);
  return st;
}

static void thb_unflat(const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, size_t f, size_t* idx) {
  const tensor_t* L = &s->lv[level];
  for (size_t k = 0; k < s->d; ++k) idx[k] = (f / L->strides[k]) % L->bases[k].basis_size;
}

void datamunge_fda_TruncatedHierarchicalBSpline_unflat(const datamunge_fda_TruncatedHierarchicalBSpline* s, int level,
                                                       size_t f, int* index) {
  size_t idx[MAX_DIMS];
  thb_unflat(s, level, f, idx);
  for (size_t k = 0; k < s->d; ++k) index[k] = (int)idx[k];
}

static void thb_support(const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, size_t f, double* lo,
                        double* hi) {
  size_t idx[MAX_DIMS];
  thb_unflat(s, level, f, idx);
  const tensor_t* L = &s->lv[level];
  for (size_t k = 0; k < s->d; ++k) {
    lo[k] = L->bases[k].knots[idx[k]];
    hi[k] = L->bases[k].knots[idx[k] + L->bases[k].degree + 1];
  }
}

static int thb_inside(datamunge_fda_TruncatedHierarchicalBSpline* s, int level, size_t f) {
  if (level == 0) return 1;
  size_t v = 0;
  if (datamunge_u64map_find(&s->cache[level], f, &v)) return v != 0;
  double lo[MAX_DIMS], hi[MAX_DIMS];
  thb_support(s, level, f, lo, hi);
  const int in = tree_covered_to_depth(&s->tree, level, lo, hi);
  int inserted = 0;
  size_t existing = 0;
  /* The memo is optional: an allocation failure only skips caching. */
  if (datamunge_u64map_emplace(&s->cache[level], f, (size_t)in, &existing, &inserted) != DATAMUNGE_OK)
    datamunge_clear_error();
  return in;
}

static int thb_active(datamunge_fda_TruncatedHierarchicalBSpline* s, int level, size_t f) {
  if (!thb_inside(s, level, f)) return 0;
  if (level + 1 > s->tree.max_depth) return 1;
  double lo[MAX_DIMS], hi[MAX_DIMS];
  thb_support(s, level, f, lo, hi);
  return !tree_covered_to_depth(&s->tree, level + 1, lo, hi);
}

static datamunge_status thb_flat(const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const int* index,
                                 size_t n, size_t* flat) {
  DATAMUNGE_TRY(thb_check_level(s, level));
  const tensor_t* L = &s->lv[level];
  return flat_index(L->bases, L->strides, L->dims, index, n, flat);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_flat_index(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const int* index, size_t n, size_t* flat) {
  return thb_flat(s, level, index, n, flat);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_support(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const int* index, size_t n, double* smin,
    double* smax) {
  size_t f = 0;
  DATAMUNGE_TRY(thb_flat(s, level, index, n, &f));
  double lo[MAX_DIMS], hi[MAX_DIMS];
  thb_support(s, level, f, lo, hi);
  if (smin) memcpy(smin, lo, s->d * sizeof(double));
  if (smax) memcpy(smax, hi, s->d * sizeof(double));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_is_active(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                      int level, const int* index, size_t n,
                                                                      int* out) {
  size_t f = 0;
  DATAMUNGE_TRY(thb_flat(s, level, index, n, &f));
  *out = thb_active(s, level, f);
  return DATAMUNGE_OK;
}

/** Ascending active flats of @p level (C++ active_flat_indices()). */
static datamunge_status thb_active_flats(datamunge_fda_TruncatedHierarchicalBSpline* s, int level, size_t** flats,
                                         size_t* count) {
  *flats = NULL;
  *count = 0;
  DATAMUNGE_TRY(thb_check_level(s, level));
  const tensor_t* L = &s->lv[level];
  size_t* out = NULL;
  size_t n = 0, cap = 0;
  if (level == 0) {
    for (size_t f = 0; f < L->count; ++f)
      if (thb_active(s, 0, f)) {
        GROW_OR(out, cap, n + 1, datamunge_free(out); return oom());
        out[n++] = f;
      }
    *flats = out;
    *count = n;
    return DATAMUNGE_OK;
  }
  const size_t d = s->d;
  size_t* cand = NULL;
  size_t cn = 0, ccap = 0;
  if ((size_t)level < s->tree.ndepth) {
    const int* cells = s->tree.byd[level];
    const size_t ncells = s->tree.byd_n[level];
    size_t first[MAX_DIMS], last[MAX_DIMS], idx[MAX_DIMS];
    for (size_t ci = 0; ci < ncells; ++ci) {
      const int cell = cells[ci];
      int any = 1;
      for (size_t k = 0; k < d; ++k) {
        const double* t = L->bases[k].knots;
        const size_t tn = L->bases[k].knot_count;
        const size_t p = L->bases[k].degree;
        const size_t nb = L->bases[k].basis_size;
        const double lo = tree_lo(&s->tree, cell)[k], hi = tree_hi(&s->tree, cell)[k];
        size_t a0 = 0, a1 = tn;
        while (a0 < a1) {
          const size_t mid = a0 + (a1 - a0) / 2;
          if (lo < t[mid])
            a1 = mid;
          else
            a0 = mid + 1;
        }
        size_t a = a0 >= p + 1 ? a0 - p - 1 : 0;
        while (a < nb && !(t[a + p + 1] > lo)) ++a;
        size_t b = a;
        while (b < nb && t[b] < hi) ++b;
        if (a >= b) {
          any = 0;
          break;
        }
        first[k] = a;
        last[k] = b;
      }
      if (!any) continue;
      for (size_t k = 0; k < d; ++k) idx[k] = first[k];
      for (;;) {
        size_t f = 0;
        for (size_t k = 0; k < d; ++k) f += idx[k] * L->strides[k];
        GROW_OR(cand, ccap, cn + 1, datamunge_free(cand); return oom());
        cand[cn++] = f;
        size_t k = d;
        while (k-- > 0) {
          if (++idx[k] < last[k]) break;
          idx[k] = first[k];
        }
        if (k == (size_t)-1) break;
      }
    }
  }
  if (cn > 1) qsort(cand, cn, sizeof(size_t), size_cmp);
  for (size_t i = 0; i < cn; ++i) {
    if (i > 0 && cand[i] == cand[i - 1]) continue;
    if (thb_active(s, level, cand[i])) cand[n++] = cand[i];
  }
  if (n == 0) {
    datamunge_free(cand);
    cand = NULL;
  }
  *flats = cand;
  *count = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_active_flats(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                         int level, size_t** flats, size_t* count) {
  return thb_active_flats(s, level, flats, count);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_basis_size(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                       size_t* out) {
  size_t n = 0;
  for (int l = 0; l < s->levels; ++l) {
    size_t* f = NULL;
    size_t c = 0;
    DATAMUNGE_TRY(thb_active_flats(s, l, &f, &c));
    datamunge_free(f);
    n += c;
  }
  *out = n;
  return DATAMUNGE_OK;
}

static datamunge_status thb_check_nets(const datamunge_fda_TruncatedHierarchicalBSpline* s, size_t net_count) {
  if (net_count < (size_t)s->levels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline: coefficient nets do not match the levels");
  return DATAMUNGE_OK;
}

/** Pushes a sparse change down the finer levels with truncation (C++ propagate()). @p cur is
 *  consumed (its storage reused). */
static datamunge_status thb_propagate(datamunge_fda_TruncatedHierarchicalBSpline* s, double* const* nets, int level,
                                      sacc* cur) {
  const size_t d = s->d;
  sacc next;
  sacc_init(&next);
  DATAMUNGE_TRY(thb_slots(s));
  datamunge_status st = DATAMUNGE_OK;
  size_t idx[MAX_DIMS], pos[MAX_DIMS], len[MAX_DIMS];
  const size_t* crow[MAX_DIMS];
  const double* cval[MAX_DIMS];
  for (int k = level; k + 1 < s->levels && cur->n > 0; ++k) {
    const tensor_t* fine = &s->lv[k + 1];
    const axis_op* ops = &s->ops[(size_t)k * d];
    sacc_reset(&next);
    for (size_t e = 0; e < cur->n; ++e) {
      const size_t f = cur->e[e].key;
      const double v = cur->e[e].val;
      thb_unflat(s, k, f, idx);
      int empty = 0;
      for (size_t a = 0; a < d; ++a) {
        const size_t j = idx[a];
        crow[a] = ops[a].crow + ops[a].cptr[j];
        cval[a] = ops[a].cval + ops[a].cptr[j];
        len[a] = ops[a].cptr[j + 1] - ops[a].cptr[j];
        empty = empty || len[a] == 0;
      }
      if (empty) continue;
      for (size_t a = 0; a < d; ++a) pos[a] = 0;
      for (;;) {
        size_t g = 0;
        double w = v;
        for (size_t a = 0; a < d; ++a) {
          g += crow[a][pos[a]] * fine->strides[a];
          w *= cval[a][pos[a]];
        }
        if ((st = sacc_add(&next, s->slot, g, w)) != DATAMUNGE_OK) {
          sacc_finish(&next, s->slot);
          goto done;
        }
        size_t a = d;
        while (a-- > 0) {
          if (++pos[a] < len[a]) break;
          pos[a] = 0;
        }
        if (a == (size_t)-1) break;
      }
    }
    if ((st = sacc_finish(&next, s->slot)) != DATAMUNGE_OK) goto done;
    /* Truncation: finer functions inside Omega^(k+1) keep their own coefficients. */
    size_t kept = 0;
    for (size_t e = 0; e < next.n; ++e) {
      if (thb_inside(s, k + 1, next.e[e].key)) continue;
      nets[k + 1][next.e[e].key] += next.e[e].val;
      next.e[kept++] = next.e[e];
    }
    next.n = kept;
    sacc tmp = *cur;
    *cur = next;
    next = tmp;
  }
done:
  sacc_free(&next);
  return st;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(
    datamunge_fda_TruncatedHierarchicalBSpline* s, double* const* nets, size_t net_count, int level, const int* index,
    size_t n, double value) {
  if (!isfinite(value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline::set_coefficient: values must be finite");
  size_t f = 0;
  DATAMUNGE_TRY(thb_flat(s, level, index, n, &f));
  DATAMUNGE_TRY(thb_check_nets(s, net_count));
  if (!thb_active(s, level, f))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline::set_coefficient: function is not active at this level");
  sacc cur;
  sacc_init(&cur);
  GROW_OR(cur.e, cur.cap, 1, return oom());
  double* c = &nets[level][f];
  const double delta = value - *c;
  *c = value;
  cur.e[0].key = f;
  cur.e[0].val = delta;
  cur.n = 1;
  const datamunge_status st = thb_propagate(s, nets, level, &cur);
  sacc_free(&cur);
  return st;
}

/** Truncated rows of @p point for levels min_level..depth (C++ truncated_rows()). out[i] holds
 *  level min_level + i in ascending key order; *levels is 0 when the point is shallower. */
typedef struct trows {
  sacc* lv;
  int n, cap;
} trows;

static void trows_init(trows* r) {
  r->lv = NULL;
  r->n = r->cap = 0;
}

static void trows_free(trows* r) {
  for (int i = 0; i < r->cap; ++i) sacc_free(&r->lv[i]);
  datamunge_free(r->lv);
  trows_init(r);
}

static datamunge_status thb_truncated_rows(datamunge_fda_TruncatedHierarchicalBSpline* s, trow_ws* w,
                                           const double* point, size_t pn, int min_level, trows* out) {
  out->n = 0;
  int cell = -1;
  DATAMUNGE_TRY(tree_locate(&s->tree, point, pn, &cell));
  if (cell < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TruncatedHierarchicalBSpline: point lies outside the domain");
  const int dd = s->tree.depth[cell];
  if (dd < min_level) return DATAMUNGE_OK;
  const int count = dd - min_level + 1;
  if (count > out->cap) {
    sacc* lv = (sacc*)datamunge_realloc(out->lv, (size_t)count * sizeof(sacc));
    if (!lv) return oom();
    for (int i = out->cap; i < count; ++i) sacc_init(&lv[i]);
    out->lv = lv;
    out->cap = count;
  }
  for (int i = 0; i < count; ++i) sacc_reset(&out->lv[i]);
  const size_t d = s->d;
  const tensor_t* top = &s->lv[dd];
  const kv* row = NULL;
  size_t rn = 0;
  DATAMUNGE_TRY(tensor_row(w, top->bases, top->strides, d, point, &row, &rn));
  DATAMUNGE_TRY(thb_slots(s));
  sacc* cur = &out->lv[count - 1];
  for (size_t i = 0; i < rn; ++i) {
    const datamunge_status st = sacc_add(cur, s->slot, row[i].key, row[i].val);
    if (st != DATAMUNGE_OK) {
      sacc_finish(cur, s->slot);
      return st;
    }
  }
  DATAMUNGE_TRY(sacc_finish(cur, s->slot));
  size_t idx[MAX_DIMS], pos[MAX_DIMS], len[MAX_DIMS];
  const size_t* rcol[MAX_DIMS];
  const double* rval[MAX_DIMS];
  for (int k = dd; k > min_level; --k) {
    const tensor_t* coarse = &s->lv[k - 1];
    const axis_op* ops = &s->ops[(size_t)(k - 1) * d];
    sacc* up = &out->lv[k - 1 - min_level];
    for (size_t e = 0; e < cur->n; ++e) {
      const size_t f = cur->e[e].key;
      const double v = cur->e[e].val;
      if (thb_inside(s, k, f)) continue;
      thb_unflat(s, k, f, idx);
      for (size_t a = 0; a < d; ++a) {
        const size_t i = idx[a];
        rcol[a] = ops[a].rcol + ops[a].rptr[i];
        rval[a] = ops[a].rval + ops[a].rptr[i];
        len[a] = ops[a].rptr[i + 1] - ops[a].rptr[i];
        pos[a] = 0;
      }
      for (;;) {
        size_t g = 0;
        double x = v;
        for (size_t a = 0; a < d; ++a) {
          g += rcol[a][pos[a]] * coarse->strides[a];
          x *= rval[a][pos[a]];
        }
        const datamunge_status st = sacc_add(up, s->slot, g, x);
        if (st != DATAMUNGE_OK) {
          sacc_finish(up, s->slot);
          return st;
        }
        size_t a = d;
        while (a-- > 0) {
          if (++pos[a] < len[a]) break;
          pos[a] = 0;
        }
        if (a == (size_t)-1) break;
      }
    }
    DATAMUNGE_TRY(sacc_finish(up, s->slot));
    cur = up;
  }
  out->n = count;
  return DATAMUNGE_OK;
}

static int sacc_find(const sacc* a, size_t key, double* val) {
  size_t lo = 0, hi = a->n;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (a->e[mid].key < key)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (lo < a->n && a->e[lo].key == key) {
    *val = a->e[lo].val;
    return 1;
  }
  return 0;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_truncated_basis(
    datamunge_fda_TruncatedHierarchicalBSpline* s, int level, const int* index, size_t n, const double* point,
    size_t pn, double* value) {
  size_t f = 0;
  DATAMUNGE_TRY(thb_flat(s, level, index, n, &f));
  if (pn != s->d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline::truncated_basis: point dimension mismatch");
  if (!thb_active(s, level, f)) {
    int cell = -1;
    DATAMUNGE_TRY(tree_locate(&s->tree, point, pn, &cell));
    if (cell < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "TruncatedHierarchicalBSpline: point lies outside the domain");
    *value = 0.0;
    return DATAMUNGE_OK;
  }
  trows r;
  trow_ws w;
  trows_init(&r);
  trow_init(&w);
  datamunge_status st = thb_truncated_rows(s, &w, point, pn, level, &r);
  if (st == DATAMUNGE_OK) {
    double v = 0.0;
    *value = (r.n > 0 && sacc_find(&r.lv[0], f, &v)) ? v : 0.0;
  }
  trows_free(&r);
  trow_free(&w);
  return st;
}

static datamunge_status thb_eval_ws(const datamunge_fda_TruncatedHierarchicalBSpline* s, trow_ws* w,
                                    const double* const* nets, const double* point, size_t pn, double* value) {
  if (pn != s->d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline::evaluate: point dimension mismatch");
  for (size_t k = 0; k < pn; ++k)
    if (!isfinite(point[k]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "TruncatedHierarchicalBSpline::evaluate: values must be finite");
  int cell = -1;
  DATAMUNGE_TRY(tree_locate(&s->tree, point, pn, &cell));
  if (cell < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "TruncatedHierarchicalBSpline::evaluate: point lies outside the domain");
  const int l = s->tree.depth[cell];
  const datamunge_fda_TensorBSplineView v = tensor_view(&s->lv[l], nets[l]);
  return tensor_eval_ws(w, &v, point, pn, value);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_evaluate(const datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                     const double* const* nets, size_t net_count,
                                                                     const double* point, size_t pn, double* value) {
  DATAMUNGE_TRY(thb_check_nets(s, net_count));
  trow_ws w;
  trow_init(&w);
  const datamunge_status st = thb_eval_ws(s, &w, nets, point, pn, value);
  trow_free(&w);
  return st;
}

typedef struct thb_eval_ctx {
  const datamunge_fda_TruncatedHierarchicalBSpline* s;
  const double* const* nets;
} thb_eval_ctx;

static datamunge_status thb_point_eval(const void* ctx, trow_ws* w, const double* point, size_t d, double* out) {
  const thb_eval_ctx* c = (const thb_eval_ctx*)ctx;
  return thb_eval_ws(c->s, w, c->nets, point, d, out);
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_evaluate_grid(
    const datamunge_fda_TruncatedHierarchicalBSpline* s, const double* const* nets, size_t net_count,
    const double* const* axes, const size_t* sizes, size_t count, double* out) {
  DATAMUNGE_TRY(thb_check_nets(s, net_count));
  thb_eval_ctx ctx = {s, nets};
  return grid_eval(s->d, axes, sizes, count, thb_point_eval, &ctx, "TruncatedHierarchicalBSpline::evaluate_grid", out);
}

static datamunge_status check_fit_args(const datamunge_fda_TruncatedHierarchicalBSpline* s, const pts_t* p,
                                       const double* values, size_t value_count, const double* lambdas,
                                       size_t lambda_count, int order, const char* who) {
  DATAMUNGE_TRY(validate_points(p, values, value_count, s->d, who));
  if (lambdas) {
    DATAMUNGE_TRY(validate_lambdas(lambdas, lambda_count, s->d, who));
    if (order < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: order must be nonnegative", who);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_fit_level(
    datamunge_fda_TruncatedHierarchicalBSpline* s, double* const* nets, size_t net_count, int level,
    datamunge_fda_PointList points, const double* values, size_t value_count, const double* lambdas,
    size_t lambda_count, int order, const datamunge_fda_SplineSolveOptions* options) {
  const char* who = lambdas ? "TruncatedHierarchicalBSpline::fit_level_penalized" : "TruncatedHierarchicalBSpline::fit_level";
  datamunge_fda_SplineSolveOptions defaults = datamunge_fda_spline_solve_options_default();
  if (!options) options = &defaults;
  DATAMUNGE_TRY(thb_check_level(s, level));
  const pts_t p = pts_of(points);
  DATAMUNGE_TRY(check_fit_args(s, &p, values, value_count, lambdas, lambda_count, order, who));
  DATAMUNGE_TRY(thb_check_nets(s, net_count));
  size_t* active = NULL;
  size_t na = 0;
  DATAMUNGE_TRY(thb_active_flats(s, level, &active, &na));
  if (na == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: level has no active functions", who);
  datamunge_status st = DATAMUNGE_OK;
  datamunge_u64map column;
  datamunge_u64map_init(&column);
  rows_t rows;
  memset(&rows, 0, sizeof rows);
  double* targets = NULL;
  size_t tcap = 0;
  trips pen = {NULL, 0, 0};
  double* delta = NULL;
  trows tr;
  trow_ws w;
  sacc change;
  trows_init(&tr);
  trow_init(&w);
  sacc_init(&change);
  for (size_t c = 0; c < na; ++c) {
    size_t ex = 0;
    int ins = 0;
    if ((st = datamunge_u64map_emplace(&column, active[c], c, &ex, &ins)) != DATAMUNGE_OK) goto done;
  }
  for (size_t i = 0; i < p.count; ++i) {
    const double* x = pt_at(&p, i);
    if ((st = thb_truncated_rows(s, &w, x, s->d, level, &tr)) != DATAMUNGE_OK) goto done;
    if (tr.n == 0) continue;
    if ((st = rows_begin(&rows)) != DATAMUNGE_OK) goto done;
    const sacc* front = &tr.lv[0];
    for (size_t e = 0; e < front->n; ++e) {
      size_t col = 0;
      if (datamunge_u64map_find(&column, front->e[e].key, &col) && front->e[e].val != 0.0)
        if ((st = rows_push(&rows, col, front->e[e].val)) != DATAMUNGE_OK) goto done;
    }
    rows_end(&rows);
    double ev = 0.0;
    if ((st = thb_eval_ws(s, &w, (const double* const*)nets, x, s->d, &ev)) != DATAMUNGE_OK) goto done;
    GROW_OR(targets, tcap, rows.nrows, st = oom(); goto done);
    targets[rows.nrows - 1] = values[i] - ev;
  }
  if (rows.nrows == 0) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: no point lies in the region refined to this level", who);
    goto done;
  }
  if (lambdas) {
    const tensor_t* L = &s->lv[level];
    size_t shape[MAX_DIMS];
    for (size_t k = 0; k < s->d; ++k) shape[k] = L->bases[k].basis_size;
    if ((st = penalty_rows(shape, s->d, lambdas, order, active, na, 0, &column, &pen)) != DATAMUNGE_OK) goto done;
  }
  if ((st = solve_normal(na, &rows, targets, &pen, options, who, &delta)) != DATAMUNGE_OK) goto done;
  GROW_OR(change.e, change.cap, na, st = oom(); goto done);
  for (size_t c = 0; c < na; ++c) {
    nets[level][active[c]] += delta[c];
    change.e[c].key = active[c];
    change.e[c].val = delta[c];
  }
  change.n = na;
  st = thb_propagate(s, nets, level, &change);
done:
  datamunge_free(active);
  datamunge_u64map_free(&column);
  rows_free(&rows);
  datamunge_free(targets);
  datamunge_free(pen.t);
  datamunge_free(delta);
  trows_free(&tr);
  trow_free(&w);
  sacc_free(&change);
  return st;
}

/** Re-derives every inactive finer coefficient from the coarser level (C++ repropagate_all()). */
static datamunge_status thb_repropagate_all(datamunge_fda_TruncatedHierarchicalBSpline* s, double* const* nets) {
  for (int k = 0; k + 1 < s->levels; ++k) {
    const size_t fn = s->lv[k + 1].count;
    double* net = (double*)alloc_n(fn, sizeof(double));
    if (!net) return oom();
    const datamunge_status st = datamunge_fda_TruncatedHierarchicalBSpline_refine_net(s, k, nets[k], net);
    if (st != DATAMUNGE_OK) {
      datamunge_free(net);
      return st;
    }
    double* fine = nets[k + 1];
    for (size_t f = 0; f < fn; ++f)
      if (!thb_inside(s, k + 1, f)) fine[f] = net[f];
    datamunge_free(net);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_TruncatedHierarchicalBSpline_fit(datamunge_fda_TruncatedHierarchicalBSpline* s,
                                                                double* const* nets, size_t net_count,
                                                                datamunge_fda_PointList points, const double* values,
                                                                size_t value_count, const double* lambdas,
                                                                size_t lambda_count, int order,
                                                                const datamunge_fda_SplineSolveOptions* options) {
  const char* who = lambdas ? "TruncatedHierarchicalBSpline::fit_penalized" : "TruncatedHierarchicalBSpline::fit";
  datamunge_fda_SplineSolveOptions defaults = datamunge_fda_spline_solve_options_default();
  if (!options) options = &defaults;
  const pts_t p = pts_of(points);
  DATAMUNGE_TRY(check_fit_args(s, &p, values, value_count, lambdas, lambda_count, order, who));
  DATAMUNGE_TRY(thb_check_nets(s, net_count));
  const int nl = s->levels;
  const size_t d = s->d;
  datamunge_status st = DATAMUNGE_OK;
  size_t** active = (size_t**)calloc_n((size_t)nl, sizeof(size_t*));
  size_t* acount = (size_t*)calloc_n((size_t)nl, sizeof(size_t));
  datamunge_u64map* column = (datamunge_u64map*)calloc_n((size_t)nl, sizeof(datamunge_u64map));
  rows_t rows;
  trips pen = {NULL, 0, 0};
  double* c = NULL;
  double* wts = NULL;
  size_t* run = NULL;
  trows tr;
  trow_ws w;
  memset(&rows, 0, sizeof rows);
  trows_init(&tr);
  trow_init(&w);
  if (!active || !acount || !column) {
    st = oom();
    goto done;
  }
  for (int l = 0; l < nl; ++l) datamunge_u64map_init(&column[l]);
  size_t n = 0;
  for (int l = 0; l < nl; ++l) {
    if ((st = thb_active_flats(s, l, &active[l], &acount[l])) != DATAMUNGE_OK) goto done;
    for (size_t i = 0; i < acount[l]; ++i) {
      size_t ex = 0;
      int ins = 0;
      if ((st = datamunge_u64map_emplace(&column[l], active[l][i], n++, &ex, &ins)) != DATAMUNGE_OK) goto done;
    }
  }
  for (size_t i = 0; i < p.count; ++i) {
    if ((st = thb_truncated_rows(s, &w, pt_at(&p, i), d, 0, &tr)) != DATAMUNGE_OK) goto done;
    if ((st = rows_begin(&rows)) != DATAMUNGE_OK) goto done;
    for (int l = 0; l < tr.n; ++l)
      for (size_t e = 0; e < tr.lv[l].n; ++e) {
        size_t col = 0;
        if (datamunge_u64map_find(&column[l], tr.lv[l].e[e].key, &col) && tr.lv[l].e[e].val != 0.0)
          if ((st = rows_push(&rows, col, tr.lv[l].e[e].val)) != DATAMUNGE_OK) goto done;
      }
    rows_end(&rows);
  }
  if (lambdas) {
    wts = (double*)alloc_n((size_t)order + 1, sizeof(double));
    run = (size_t*)alloc_n((size_t)order + 1, sizeof(size_t));
    if (!wts || !run) {
      st = oom();
      goto done;
    }
    for (int j = 0; j <= order; ++j) wts[j] = ((order - j) % 2 ? -1.0 : 1.0) * binomial(order, j);
    for (int l = 0; l < nl; ++l) {
      const tensor_t* L = &s->lv[l];
      for (size_t k = 0; k < d; ++k) {
        const double lambda = lambdas[k];
        const size_t nb = L->bases[k].basis_size;
        if (lambda == 0.0) continue;
        if (nb <= (size_t)order) {
          st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: each penalized axis needs more than order coefficients",
                               who);
          goto done;
        }
        for (size_t i = 0; i < acount[l]; ++i) {
          const size_t f = active[l][i];
          const size_t a = (f / L->strides[k]) % nb;
          if (a + (size_t)order >= nb) continue;
          size_t rn = 0;
          for (int j = 0; j <= order; ++j) {
            size_t col = 0;
            if (!datamunge_u64map_find(&column[l], f + (size_t)j * L->strides[k], &col)) break;
            run[rn++] = col;
          }
          if (rn != (size_t)order + 1) continue;
          for (size_t x = 0; x < rn; ++x)
            for (size_t y = 0; y < rn; ++y)
              if ((st = trips_push(&pen, run[x], run[y], lambda * wts[x] * wts[y])) != DATAMUNGE_OK) goto done;
        }
      }
    }
  }
  if ((st = solve_normal(n, &rows, values, &pen, options, who, &c)) != DATAMUNGE_OK) goto done;
  for (int l = 0; l < nl; ++l)
    for (size_t i = 0; i < acount[l]; ++i) {
      size_t col = 0;
      datamunge_u64map_find(&column[l], active[l][i], &col);
      nets[l][active[l][i]] = c[col];
    }
  st = thb_repropagate_all(s, nets);
done:
  if (active)
    for (int l = 0; l < nl; ++l) datamunge_free(active[l]);
  if (column)
    for (int l = 0; l < nl; ++l) datamunge_u64map_free(&column[l]);
  datamunge_free(active);
  datamunge_free(acount);
  datamunge_free(column);
  rows_free(&rows);
  datamunge_free(pen.t);
  datamunge_free(c);
  datamunge_free(wts);
  datamunge_free(run);
  trows_free(&tr);
  trow_free(&w);
  return st;
}
