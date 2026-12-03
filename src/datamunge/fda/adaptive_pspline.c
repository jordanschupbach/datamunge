/** @file adaptive_pspline.c
 *  @brief Exact hierarchical-space transfers, common-grid penalties and greedy local-MSE search
 *         (C port of adaptive_pspline.cpp).
 */
#include <datamunge/fda/adaptive_pspline.h>

#include <datamunge/base/alloc.h>
#include <datamunge/fda/hierarchical_bspline.h>
#include <datamunge/linalg/decompositions.h>

#include <math.h>
#include <string.h>

typedef datamunge_fda_AdaptiveSplineFit Fit;              /**< Short name. */
typedef datamunge_fda_AdaptiveSplineOptions Options;      /**< Short name. */
typedef datamunge_fda_AdaptiveSplineCell Cell;            /**< Short name. */
typedef datamunge_fda_AdaptiveSplineCandidate Candidate;  /**< Short name. */
typedef datamunge_fda_AdaptiveSplineStep Step;            /**< Short name. */
typedef datamunge_fda_AdaptiveSplineTuning Tuning;        /**< Short name. */

/* ------------------------------------------------------------------ small helpers */

/** @brief max(n, 1), for allocation sizes. */
static size_t at_least_1(size_t n) { return n ? n : 1; }

/** @brief Out-of-memory status. */
static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "adaptive spline: out of memory"); }

/** @brief Grows @p *data to hold at least @p need elements of @p size bytes. */
static datamunge_status reserve(void** data, size_t* cap, size_t need, size_t size) {
  void* grown;
  size_t c;
  if (need <= *cap) return DATAMUNGE_OK;
  c = *cap ? *cap : 4;
  while (c < need) c *= 2;
  grown = datamunge_realloc(*data, c * size);
  if (!grown) return oom();
  *data = grown;
  *cap = c;
  return DATAMUNGE_OK;
}

/** @brief Library copy of @p n elements of @p size bytes (NULL when empty). */
static datamunge_status dup(const void* src, size_t n, size_t size, void** out) {
  *out = NULL;
  if (n == 0) return DATAMUNGE_OK;
  *out = datamunge_alloc(n * size);
  if (!*out) return oom();
  memcpy(*out, src, n * size);
  return DATAMUNGE_OK;
}

/** @brief Whether a status is a std::runtime_error (or a subclass) of the C++ API. */
static int caught(datamunge_status st) {
  return st == DATAMUNGE_RUNTIME_ERROR || st == DATAMUNGE_OVERFLOW || st == DATAMUNGE_UNDERFLOW_ERROR;
}

/** @brief Test improvement with the documented relative/absolute tie tolerance. */
static int improves(double a, double b) {
  double m = 1.;
  if (m < fabs(a)) m = fabs(a);
  if (m < fabs(b)) m = fabs(b);
  return a < b - 1e-12 * m;
}

/** @brief Rejects malformed domain, size, penalty and bounded-search controls. */
static datamunge_status controls(const Options* o) {
  if (o->degree < 1 || o->degree > 5 || o->root_basis <= o->degree || o->root_basis > 1024 || o->max_depth < 0 ||
      o->max_depth > 9 || o->max_splits < 0 || o->max_splits > 63 || o->min_child_observations < 1 ||
      !isfinite(o->lambda) || o->lambda < 0 || !isfinite(o->lower) || !isfinite(o->upper) || !(o->lower < o->upper) ||
      !isfinite(o->upper - o->lower) || (o->root_basis - o->degree) * (1 << o->max_depth) + o->degree > 1024)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: invalid controls or finest basis exceeds 1024");
  return DATAMUNGE_OK;
}

/** @brief Validates finite paired observations; training coordinates must lie in the domain. */
static datamunge_status data(const double* x, size_t nx, const double* y, size_t ny, const Options* o, int training) {
  size_t i;
  if (nx == 0 || nx != ny) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: paired nonempty data required");
  for (i = 0; i < nx; ++i)
    if (!isfinite(x[i]) || !isfinite(y[i]) || (training && (x[i] < o->lower || x[i] > o->upper)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: nonfinite or out-of-domain training data");
  return DATAMUNGE_OK;
}

/** @brief Mean squared error of aligned nonempty vectors. */
static double mse(const double* a, const double* b, size_t n) {
  double s = 0;
  size_t i;
  for (i = 0; i < n; ++i) {
    const double r = a[i] - b[i];
    s += r * r;
  }
  return s / n;
}

/** @brief libstdc++-form clamp: min(max(v, lo), hi). */
static double clamp(double v, double lo, double hi) {
  const double t = v < lo ? lo : v;
  return hi < t ? hi : t;
}

/** @brief View of a basis given by degree and knots (validated by the caller). */
static datamunge_fda_BSplineBasisView basis_view(size_t degree, const double* knots, size_t knot_count) {
  datamunge_fda_BSplineBasisView v;
  v.degree = degree;
  v.knots = knots;
  v.knot_count = knot_count;
  v.basis_size = knot_count - degree - 1;
  return v;
}

/** @brief sum_j B_j(clamp(x)) c_j over the nonzero basis functions (the C++ evaluate_point loop).
 *  @param idx,val Scratch of degree + 1 entries. */
static datamunge_status eval_sum(const datamunge_fda_BSplineBasisView* b, const double* c, double x, size_t* idx,
                                 double* val, double* out) {
  size_t count = 0, j;
  double f = 0;
  DATAMUNGE_TRY(datamunge_fda_bspline_basis_evaluate_point(b, clamp(x, b->knots[b->degree], b->knots[b->basis_size]),
                                                           idx, val, &count));
  for (j = 0; j < count; ++j) f += val[j] * c[idx[j]];
  *out = f;
  return DATAMUNGE_OK;
}

/** @brief Releases a fit's arrays. */
void datamunge_fda_AdaptiveSplineFit_clear(Fit* f) {
  if (!f) return;
  datamunge_free(f->knots);
  datamunge_free(f->coefficients);
  datamunge_free(f->splits);
  datamunge_free(f->cells);
  datamunge_free(f->path);
  datamunge_free(f->candidates);
  datamunge_free(f->tuning);
  memset(f, 0, sizeof *f);
}

/** @brief The C++ default-constructed AdaptiveSplineFit (default basis degree 0, knots {0, 1}). */
static datamunge_status fit_default(Fit* f) {
  memset(f, 0, sizeof *f);
  f->options = datamunge_fda_AdaptiveSplineOptions_default();
  f->fit_evaluations = 1;
  f->knots = (double*)datamunge_alloc(2 * sizeof(double));
  if (!f->knots) return oom();
  f->knots[0] = 0.0, f->knots[1] = 1.0;
  f->knot_count = 2;
  f->basis_size = 1;
  return DATAMUNGE_OK;
}

/** @brief Deep copy (dst must be clear; it is cleared on failure). */
static datamunge_status fit_copy(const Fit* src, Fit* dst) {
  datamunge_status st;
  *dst = *src;
  dst->knots = NULL, dst->coefficients = NULL, dst->splits = NULL, dst->cells = NULL, dst->path = NULL;
  dst->candidates = NULL, dst->tuning = NULL;
  if ((st = dup(src->knots, src->knot_count, sizeof(double), (void**)&dst->knots)) != DATAMUNGE_OK ||
      (st = dup(src->coefficients, src->n_coefficients, sizeof(double), (void**)&dst->coefficients)) != DATAMUNGE_OK ||
      (st = dup(src->splits, src->n_splits, sizeof(int), (void**)&dst->splits)) != DATAMUNGE_OK ||
      (st = dup(src->cells, src->n_cells, sizeof(Cell), (void**)&dst->cells)) != DATAMUNGE_OK ||
      (st = dup(src->path, src->n_path, sizeof(Step), (void**)&dst->path)) != DATAMUNGE_OK ||
      (st = dup(src->candidates, src->n_candidates, sizeof(Candidate), (void**)&dst->candidates)) != DATAMUNGE_OK ||
      (st = dup(src->tuning, src->n_tuning, sizeof(Tuning), (void**)&dst->tuning)) != DATAMUNGE_OK) {
    datamunge_fda_AdaptiveSplineFit_clear(dst);
    return st;
  }
  return DATAMUNGE_OK;
}

/** @brief Replaces @p dst by @p src (moved; src becomes empty). */
static void fit_move(Fit* dst, Fit* src) {
  datamunge_fda_AdaptiveSplineFit_clear(dst);
  *dst = *src;
  memset(src, 0, sizeof *src);
}

/** @brief Replaces @p dst by a deep copy of @p src. */
static datamunge_status fit_assign(Fit* dst, const Fit* src) {
  Fit tmp;
  DATAMUNGE_TRY(fit_copy(src, &tmp));
  fit_move(dst, &tmp);
  return DATAMUNGE_OK;
}

datamunge_fda_AdaptiveSplineOptions datamunge_fda_AdaptiveSplineOptions_default(void) {
  datamunge_fda_AdaptiveSplineOptions o;
  memset(&o, 0, sizeof o);
  o.degree = 3;
  o.root_basis = 7;
  o.max_depth = 4;
  o.max_splits = 8;
  o.min_child_observations = 12;
  o.lambda = 0.0;
  o.lower = 0.0;
  o.upper = 1.0;
  o.truncated = false;
  return o;
}

datamunge_status datamunge_fda_adaptive_spline_predict(const datamunge_fda_BSplineBasisView* basis,
                                                      const double* coefficients, size_t n_coefficients,
                                                      const double* x, size_t n, double* out) {
  size_t *idx, i;
  double* val;
  datamunge_status st = DATAMUNGE_OK;
  if (n_coefficients != basis->basis_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: coefficient size mismatch");
  idx = (size_t*)datamunge_alloc((basis->degree + 1) * sizeof *idx);
  val = (double*)datamunge_alloc((basis->degree + 1) * sizeof *val);
  if (!idx || !val) {
    datamunge_free(idx);
    datamunge_free(val);
    return oom();
  }
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    if (!isfinite(x[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: nonfinite prediction coordinate");
      break;
    }
    st = eval_sum(basis, coefficients, x[i], idx, val, &out[i]);
  }
  datamunge_free(idx);
  datamunge_free(val);
  return st;
}

/** @brief Predicts a fit at @p n coordinates into a new array. */
static datamunge_status fit_predict(const Fit* f, const double* x, size_t n, double** out) {
  const datamunge_fda_BSplineBasisView b = basis_view(f->degree, f->knots, f->knot_count);
  datamunge_status st;
  *out = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!*out) return oom();
  st = datamunge_fda_adaptive_spline_predict(&b, f->coefficients, f->n_coefficients, x, n, *out);
  if (st != DATAMUNGE_OK) datamunge_free(*out), *out = NULL;
  return st;
}

/** @brief mse(y, predict(x)). */
static datamunge_status fit_mse(const Fit* f, const double* x, const double* y, size_t n, double* out) {
  double* pred;
  DATAMUNGE_TRY(fit_predict(f, x, n, &pred));
  *out = mse(y, pred, n);
  datamunge_free(pred);
  return DATAMUNGE_OK;
}

/** @brief Exact derivative coefficients from repeated B-spline differentiation. Outputs are
 *         library-allocated (knots and coefficients). */
static datamunge_status differentiated(const datamunge_fda_BSplineBasisView* basis, const double* c0, size_t nc,
                                       int order, size_t* degree_out, double** knots_out, size_t* kc_out,
                                       double** c_out, size_t* nc_out) {
  double *t, *c;
  size_t p = basis->degree, kc = basis->knot_count, n = nc, i, bs = 0;
  int q;
  *knots_out = NULL, *c_out = NULL;
  if (order < 0 || order > (int)basis->degree || nc != basis->basis_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: invalid derivative order or coefficients");
  t = (double*)datamunge_alloc(kc * sizeof *t);
  c = (double*)datamunge_alloc((nc ? nc : 1) * sizeof *c);
  if (!t || !c) {
    datamunge_free(t);
    datamunge_free(c);
    return oom();
  }
  memcpy(t, basis->knots, kc * sizeof *t);
  memcpy(c, c0, nc * sizeof *c);
  for (q = 0; q < order; ++q) {
    const int pi = (int)p;
    datamunge_status st;
    /* d has n - 1 entries; computed in place (d[i] reads c[i] and c[i + 1] before overwriting c[i]). */
    for (i = 0; i + 1 < n; ++i) {
      const double width = t[i + p + 1] - t[i + 1];
      c[i] = width > 0 ? pi * (c[i + 1] - c[i]) / width : 0.;
    }
    /* New basis: degree p - 1 on the knots without their first and last entries. */
    memmove(t, t + 1, (kc - 2) * sizeof *t);
    kc -= 2;
    st = datamunge_fda_bspline_basis_check(p - 1, t, kc, &bs);
    if (st != DATAMUNGE_OK) {
      datamunge_free(t);
      datamunge_free(c);
      return st;
    }
    p -= 1;
    n -= 1;
  }
  *degree_out = p, *knots_out = t, *kc_out = kc, *c_out = c, *nc_out = n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_adaptive_spline_derivative(const datamunge_fda_BSplineBasisView* basis,
                                                         const double* coefficients, size_t n_coefficients,
                                                         const double* x, size_t n, int order, double* out) {
  size_t degree = 0, kc = 0, nc = 0, i, *idx = NULL;
  double *knots = NULL, *c = NULL, *val = NULL;
  datamunge_fda_BSplineBasisView b;
  datamunge_status st;
  DATAMUNGE_TRY(differentiated(basis, coefficients, n_coefficients, order, &degree, &knots, &kc, &c, &nc));
  b = basis_view(degree, knots, kc);
  idx = (size_t*)datamunge_alloc((degree + 1) * sizeof *idx);
  val = (double*)datamunge_alloc((degree + 1) * sizeof *val);
  st = idx && val ? DATAMUNGE_OK : oom();
  for (i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    if (!isfinite(x[i])) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: nonfinite coordinate");
      break;
    }
    st = eval_sum(&b, c, x[i], idx, val, &out[i]);
  }
  datamunge_free(idx);
  datamunge_free(val);
  datamunge_free(knots);
  datamunge_free(c);
  return st;
}

/* ------------------------------------------------------------------ hierarchical space */

/** @brief Exact representation of a tree and its HB/THB-to-finest coordinate map. */
typedef struct Space {
  size_t degree;    /**< Finest basis degree. */
  double* knots;    /**< Finest basis knots. */
  size_t knot_count; /**< Number of knots. */
  size_t nf;        /**< Finest basis size. */
  double* R;        /**< nf x m transfer, row-major. */
  size_t m;         /**< Active hierarchical functions. */
  Cell* cells;      /**< Full binary tree in creation order. */
  size_t n_cells;   /**< Number of cells. */
} Space;

/** @brief Releases a space. */
static void space_clear(Space* s) {
  datamunge_free(s->knots);
  datamunge_free(s->R);
  datamunge_free(s->cells);
  memset(s, 0, sizeof *s);
}

/** @brief One dyadic refinement with COO row indices. */
typedef struct Map {
  datamunge_fda_BSplineRefinement r; /**< The refinement. */
  size_t* row_idx;                   /**< Row of each entry. */
} Map;

/** @brief c_out = R c (BSplineRefinement::apply). */
static datamunge_status map_apply(const Map* m, const double* c, size_t n, double* out) {
  return datamunge_fda_bspline_refinement_apply(m->r.rows, m->r.cols, m->row_idx, m->r.col_idx, m->r.values, m->r.nnz,
                                                c, n, out);
}

/** @brief Caller-owned coefficient nets of a THB, one per level. */
typedef struct Nets {
  double** net;  /**< Nets. */
  size_t count;  /**< Number of nets. */
  size_t cap;    /**< Allocated slots. */
} Nets;

/** @brief Releases nets. */
static void nets_clear(Nets* n) {
  size_t i;
  for (i = 0; i < n->count; ++i) datamunge_free(n->net[i]);
  datamunge_free(n->net);
  memset(n, 0, sizeof *n);
}

/** @brief Appends refined nets until there is one per THB level (C++ sync_levels()). */
static datamunge_status nets_sync(datamunge_fda_TruncatedHierarchicalBSpline* t, Nets* n) {
  const int levels = datamunge_fda_TruncatedHierarchicalBSpline_level_count(t);
  while ((int)n->count < levels) {
    const int l = (int)n->count;
    const size_t size = datamunge_fda_TruncatedHierarchicalBSpline_level_size(t, l);
    double* net;
    DATAMUNGE_TRY(reserve((void**)&n->net, &n->cap, n->count + 1, sizeof *n->net));
    net = (double*)datamunge_alloc((size ? size : 1) * sizeof *net);
    if (!net) return oom();
    {
      const datamunge_status st = datamunge_fda_TruncatedHierarchicalBSpline_refine_net(t, l - 1, n->net[l - 1], net);
      if (st != DATAMUNGE_OK) {
        datamunge_free(net);
        return st;
      }
    }
    n->net[n->count++] = net;
  }
  return DATAMUNGE_OK;
}

/** @brief Deep copy of nets of the given sizes. */
static datamunge_status nets_copy(datamunge_fda_TruncatedHierarchicalBSpline* t, const Nets* src, Nets* dst) {
  size_t l;
  memset(dst, 0, sizeof *dst);
  DATAMUNGE_TRY(reserve((void**)&dst->net, &dst->cap, src->count ? src->count : 1, sizeof *dst->net));
  for (l = 0; l < src->count; ++l) {
    const size_t size = datamunge_fda_TruncatedHierarchicalBSpline_level_size(t, (int)l);
    double* net = (double*)datamunge_alloc((size ? size : 1) * sizeof *net);
    if (!net) {
      nets_clear(dst);
      return oom();
    }
    memcpy(net, src->net[l], size * sizeof *net);
    dst->net[dst->count++] = net;
  }
  return DATAMUNGE_OK;
}

/** @brief Builds the active functions of a split sequence and their transfer to the common
 *         uniform finest grid (C++ space()). */
static datamunge_status space(const Options* o, const int* splits, size_t n_splits, Space* out) {
  double* root_knots = NULL;
  size_t root_kc = 0, l, j, cap_cells = 0, n_keys = 0, cap_keys = 0;
  Map* maps = NULL;
  size_t n_maps = 0;
  datamunge_fda_TruncatedHierarchicalBSpline* tree = NULL;
  Nets nets;
  int* key_level = NULL;
  int* key_index = NULL;
  double *zeros = NULL, *c = NULL, *c2 = NULL;
  datamunge_status st;
  const size_t depth = (size_t)o->max_depth;
  memset(out, 0, sizeof *out);
  memset(&nets, 0, sizeof nets);
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  CHECK(datamunge_fda_bspline_open_uniform_knots((size_t)o->degree, (size_t)o->root_basis, o->lower, o->upper,
                                                 &root_knots, &root_kc));
  {
    size_t bs = 0;
    CHECK(datamunge_fda_bspline_basis_check((size_t)o->degree, root_knots, root_kc, &bs));
  }
  maps = (Map*)datamunge_calloc(depth ? depth : 1, sizeof *maps);
  if (!maps) CHECK(oom());
  for (l = 0; l < depth; ++l) {
    const datamunge_fda_BSplineBasisView v =
        l == 0 ? basis_view((size_t)o->degree, root_knots, root_kc)
               : basis_view(maps[l - 1].r.degree, maps[l - 1].r.knots, maps[l - 1].r.knot_count);
    size_t i, e, bs = 0;
    CHECK(datamunge_fda_dyadic_refine(&v, &maps[l].r));
    ++n_maps;
    CHECK(datamunge_fda_bspline_basis_check(maps[l].r.degree, maps[l].r.knots, maps[l].r.knot_count, &bs));
    maps[l].row_idx = (size_t*)datamunge_alloc((maps[l].r.nnz ? maps[l].r.nnz : 1) * sizeof(size_t));
    if (!maps[l].row_idx) CHECK(oom());
    for (i = 0; i < maps[l].r.rows; ++i)
      for (e = maps[l].r.row_ptr[i]; e < maps[l].r.row_ptr[i + 1]; ++e) maps[l].row_idx[e] = i;
  }
  /* Finest basis: the last level. */
  if (depth == 0) {
    CHECK(dup(root_knots, root_kc, sizeof(double), (void**)&out->knots));
    out->degree = (size_t)o->degree, out->knot_count = root_kc;
  } else {
    const Map* last = &maps[depth - 1];
    CHECK(dup(last->r.knots, last->r.knot_count, sizeof(double), (void**)&out->knots));
    out->degree = last->r.degree, out->knot_count = last->r.knot_count;
  }
  out->nf = out->knot_count - out->degree - 1;
  /* Tree over a zero root spline. */
  zeros = (double*)datamunge_calloc((size_t)o->root_basis, sizeof *zeros);
  if (!zeros) CHECK(oom());
  {
    const datamunge_fda_BSplineBasisView rv = basis_view((size_t)o->degree, root_knots, root_kc);
    const size_t stride = 1;
    datamunge_fda_TensorBSplineView tv;
    tv.dims = 1, tv.bases = &rv, tv.strides = &stride, tv.coefficients = zeros, tv.coefficient_count = rv.basis_size;
    CHECK(datamunge_fda_TruncatedHierarchicalBSpline_create(&tv, &tree));
  }
  CHECK(reserve((void**)&nets.net, &nets.cap, 1, sizeof *nets.net));
  nets.net[nets.count++] = zeros;
  zeros = NULL;
  CHECK(reserve((void**)&out->cells, &cap_cells, 1, sizeof(Cell)));
  out->cells[0].id = 0, out->cells[0].parent = -1, out->cells[0].depth = 0;
  out->cells[0].lower = o->lower, out->cells[0].upper = o->upper, out->cells[0].split = false;
  out->n_cells = 1;
  for (j = 0; j < n_splits; ++j) {
    const int id = splits[j];
    Cell parent;
    int ids[2] = {-1, -1};
    double mid;
    if (id < 0 || id >= (int)out->n_cells || out->cells[id].split || out->cells[id].depth >= o->max_depth) {
      st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: invalid leaf split sequence");
      goto done;
    }
    parent = out->cells[id];
    st = datamunge_fda_TruncatedHierarchicalBSpline_subdivide(tree, id, ids);
    {
      const datamunge_status sync = nets_sync(tree, &nets);
      if (sync != DATAMUNGE_OK) CHECK(sync);
    }
    CHECK(st);
    mid = (parent.lower + parent.upper) / 2;
    out->cells[id].split = true;
    CHECK(reserve((void**)&out->cells, &cap_cells, out->n_cells + 2, sizeof(Cell)));
    {
      Cell a, b;
      a.id = ids[0], a.parent = id, a.depth = parent.depth + 1, a.lower = parent.lower, a.upper = mid, a.split = false;
      b.id = ids[1], b.parent = id, b.depth = parent.depth + 1, b.lower = mid, b.upper = parent.upper, b.split = false;
      out->cells[out->n_cells++] = a;
      out->cells[out->n_cells++] = b;
    }
  }
  /* Active functions, level by level. */
  {
    const int levels = datamunge_fda_TruncatedHierarchicalBSpline_level_count(tree);
    int lv;
    for (lv = 0; lv < levels; ++lv) {
      size_t *flats = NULL, nflat = 0, q;
      CHECK(datamunge_fda_TruncatedHierarchicalBSpline_active_flats(tree, lv, &flats, &nflat));
      st = reserve((void**)&key_level, &cap_keys, n_keys + nflat, sizeof(int));
      if (st != DATAMUNGE_OK) {
        datamunge_free(flats);
        goto done;
      }
      {
        int* grown = (int*)datamunge_realloc(key_index, (cap_keys ? cap_keys : 1) * sizeof(int));
        if (!grown) {
          datamunge_free(flats);
          CHECK(oom());
        }
        key_index = grown;
      }
      for (q = 0; q < nflat; ++q) {
        int idx = 0;
        datamunge_fda_TruncatedHierarchicalBSpline_unflat(tree, lv, flats[q], &idx);
        key_level[n_keys] = lv;
        key_index[n_keys] = idx;
        ++n_keys;
      }
      datamunge_free(flats);
    }
  }
  out->m = n_keys;
  out->R = (double*)datamunge_calloc(at_least_1(out->nf * n_keys), sizeof(double));
  c = (double*)datamunge_alloc((out->nf ? out->nf : 1) * sizeof(double));
  c2 = (double*)datamunge_alloc((out->nf ? out->nf : 1) * sizeof(double));
  if (!out->R || !c || !c2) CHECK(oom());
  for (j = 0; j < n_keys; ++j) {
    size_t first = 0, size = 0, i;
    if (o->truncated) {
      datamunge_fda_TruncatedHierarchicalBSpline* unit = NULL;
      Nets un;
      CHECK(datamunge_fda_TruncatedHierarchicalBSpline_clone(tree, &unit));
      st = nets_copy(tree, &nets, &un);
      if (st != DATAMUNGE_OK) {
        datamunge_fda_TruncatedHierarchicalBSpline_free(unit);
        goto done;
      }
      st = datamunge_fda_TruncatedHierarchicalBSpline_set_coefficient(unit, un.net, un.count, key_level[j],
                                                                       &key_index[j], 1, 1.);
      if (st == DATAMUNGE_OK) {
        first = (size_t)datamunge_fda_TruncatedHierarchicalBSpline_level_count(unit) - 1;
        size = datamunge_fda_TruncatedHierarchicalBSpline_level_size(unit, (int)first);
        memcpy(c, un.net[first], size * sizeof(double));
      }
      nets_clear(&un);
      datamunge_fda_TruncatedHierarchicalBSpline_free(unit);
      CHECK(st);
    } else {
      first = (size_t)key_level[j];
      size = first == 0 ? (size_t)o->root_basis : maps[first - 1].r.rows;
      for (i = 0; i < size; ++i) c[i] = 0.;
      c[key_index[j]] = 1.;
    }
    for (l = first; l < depth; ++l) {
      double* t;
      CHECK(map_apply(&maps[l], c, size, c2));
      size = maps[l].r.rows;
      t = c, c = c2, c2 = t;
    }
    for (i = 0; i < size && i < out->nf; ++i) out->R[i * n_keys + j] = c[i];
  }
  st = DATAMUNGE_OK;
#undef CHECK
done:
  datamunge_free(root_knots);
  for (l = 0; l < n_maps; ++l) {
    datamunge_fda_BSplineRefinement_clear(&maps[l].r);
    datamunge_free(maps[l].row_idx);
  }
  if (maps && n_maps < depth) datamunge_free(maps[n_maps].row_idx), datamunge_fda_BSplineRefinement_clear(&maps[n_maps].r);
  datamunge_free(maps);
  datamunge_fda_TruncatedHierarchicalBSpline_free(tree);
  nets_clear(&nets);
  datamunge_free(zeros);
  datamunge_free(key_level);
  datamunge_free(key_index);
  datamunge_free(c);
  datamunge_free(c2);
  if (st != DATAMUNGE_OK) space_clear(out);
  return st;
}

/* ------------------------------------------------------------------ prepared normal equations */

/** @brief Mesh-dependent sufficient statistics reused while tuning smoothing strength. */
typedef struct Prepared {
  Space s;              /**< Transfer and common basis. */
  long double* normal;  /**< m x m restricted training Gram, lower triangle. */
  long double* penalty; /**< m x m restricted difference Gram, lower triangle. */
  long double* delta;   /**< (nf - 2) x m difference operator on the transfer columns. */
  size_t nd;            /**< Rows of delta. */
  long double* rhs;     /**< m restricted response cross-products. */
  double weight;        /**< Finest-spacing inverse cube. */
} Prepared;

/** @brief Releases prepared matrices. */
static void prepared_clear(Prepared* p) {
  space_clear(&p->s);
  datamunge_free(p->normal);
  datamunge_free(p->penalty);
  datamunge_free(p->delta);
  datamunge_free(p->rhs);
  memset(p, 0, sizeof *p);
}

/** @brief Assembles mesh-dependent matrices once (C++ prepare()). */
static datamunge_status prepare(const double* x, const double* y, size_t n, const Options* o, const int* splits,
                                size_t n_splits, int penalized, Prepared* out) {
  Space* s = &out->s;
  size_t m, nf, row, a, b, i, k, j, *idx = NULL, *support = NULL;
  double *gram = NULL, *fine_rhs = NULL, *gr = NULL, *val = NULL, *greville = NULL, h;
  datamunge_fda_BSplineBasisView fine;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(space(o, splits, n_splits, s));
  m = s->m, nf = s->nf;
  fine = basis_view(s->degree, s->knots, s->knot_count);
  gram = (double*)datamunge_calloc(nf * nf, sizeof *gram);
  fine_rhs = (double*)datamunge_calloc(nf, sizeof *fine_rhs);
  gr = (double*)datamunge_calloc(at_least_1(nf * m), sizeof *gr);
  idx = (size_t*)datamunge_alloc((s->degree + 1) * sizeof *idx);
  val = (double*)datamunge_alloc((s->degree + 1) * sizeof *val);
  support = (size_t*)datamunge_alloc(nf * sizeof *support);
  greville = (double*)datamunge_calloc(nf, sizeof *greville);
  out->normal = (long double*)datamunge_calloc(at_least_1(m * m), sizeof(long double));
  out->rhs = (long double*)datamunge_calloc(m ? m : 1, sizeof(long double));
  out->nd = nf - 2;
  out->delta = (long double*)datamunge_calloc(at_least_1(out->nd * m), sizeof(long double));
  out->penalty = (long double*)datamunge_calloc(at_least_1(m * m), sizeof(long double));
  if (!gram || !fine_rhs || !gr || !idx || !val || !support || !greville || !out->normal || !out->rhs || !out->delta ||
      !out->penalty) {
    st = oom();
    goto done;
  }
  /* Sparse finest-grid data Gram, then restrict to the space. */
  for (row = 0; row < n; ++row) {
    size_t count = 0;
    st = datamunge_fda_bspline_basis_evaluate_point(&fine, x[row], idx, val, &count);
    if (st != DATAMUNGE_OK) goto done;
    for (a = 0; a < count; ++a) {
      const size_t ia = idx[a];
      fine_rhs[ia] += val[a] * y[row] / n;
      for (b = 0; b < count; ++b) gram[ia * nf + idx[b]] += val[a] * val[b] / n;
    }
  }
  for (i = 0; i < nf; ++i)
    for (k = 0; k < nf; ++k)
      if (gram[i * nf + k] != 0.)
        for (j = 0; j < m; ++j) gr[i * m + j] += gram[i * nf + k] * s->R[k * m + j];
  for (j = 0; j < m; ++j) {
    size_t ns = 0, q;
    for (i = 0; i < nf; ++i)
      if (s->R[i * m + j] != 0.) {
        support[ns++] = i;
        out->rhs[j] += (long double)s->R[i * m + j] * fine_rhs[i];
      }
    for (k = 0; k <= j; ++k)
      for (q = 0; q < ns; ++q) out->normal[j * m + k] += (long double)s->R[support[q] * m + j] * gr[support[q] * m + k];
  }
  h = (o->upper - o->lower) / (double)(nf - (size_t)o->degree);
  out->weight = 1 / (h * h * h);
  for (i = 0; i < nf; ++i) {
    int q;
    for (q = 1; q <= o->degree; ++q) greville[i] += s->knots[i + (size_t)q] / o->degree;
  }
  for (i = 0; i + 2 < nf; ++i) {
    const long double left = greville[i + 1] - greville[i], right = greville[i + 2] - greville[i + 1];
    const long double scale = 2 * (long double)h * h / (left + right);
    for (j = 0; j < m; ++j)
      out->delta[i * m + j] = scale * ((s->R[(i + 2) * m + j] - s->R[(i + 1) * m + j]) / right -
                                       (s->R[(i + 1) * m + j] - s->R[i * m + j]) / left);
  }
  if (penalized)
    for (j = 0; j < m; ++j) {
      size_t ns = 0, q;
      for (i = 0; i < out->nd; ++i)
        if (out->delta[i * m + j] != 0.) support[ns++] = i;
      for (k = 0; k <= j; ++k)
        for (q = 0; q < ns; ++q)
          out->penalty[j * m + k] += out->delta[support[q] * m + j] * out->delta[support[q] * m + k];
    }
  st = DATAMUNGE_OK;
done:
  datamunge_free(gram);
  datamunge_free(fine_rhs);
  datamunge_free(gr);
  datamunge_free(idx);
  datamunge_free(val);
  datamunge_free(support);
  datamunge_free(greville);
  if (st != DATAMUNGE_OK) prepared_clear(out);
  return st;
}

/** @brief Solves one prepared space at a multiplier (C++ solve_prepared()). */
static datamunge_status solve_prepared(const Prepared* P, const double* x, const double* y, size_t n, const Options* o,
                                       const int* splits, size_t n_splits, Fit* result) {
  const Space* s = &P->s;
  const size_t m = s->m, nf = s->nf;
  long double *normal = NULL, *L = NULL, *beta = NULL;
  double* c = NULL;
  double rough = 0;
  size_t i, j, k;
  int ok = 0;
  datamunge_status st;
  memset(result, 0, sizeof *result);
  normal = (long double*)datamunge_alloc((at_least_1(m * m)) * sizeof *normal);
  L = (long double*)datamunge_calloc(at_least_1(m * m), sizeof *L);
  beta = (long double*)datamunge_alloc((m ? m : 1) * sizeof *beta);
  c = (double*)datamunge_alloc((nf ? nf : 1) * sizeof *c);
  if (!normal || !L || !beta || !c) {
    st = oom();
    goto done;
  }
  memcpy(normal, P->normal, m * m * sizeof *normal);
  if (o->lambda > 0)
    for (j = 0; j < m; ++j)
      for (k = 0; k <= j; ++k) normal[j * m + k] += (long double)o->lambda * P->weight * P->penalty[j * m + k];
  for (j = 0; j < m; ++j)
    for (k = 0; k < j; ++k) normal[k * m + j] = normal[j * m + k];
  st = datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(normal, m, m), datamunge_mat_ld_of(L, m, m), &ok);
  if (st != DATAMUNGE_OK) goto done;
  if (!ok) {
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "adaptive spline: normal equations not positive definite");
    goto done;
  }
  st = datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(L, m, m), ok,
                                                       datamunge_cvec_ld_of(P->rhs, m), datamunge_vec_ld_of(beta, m));
  if (st != DATAMUNGE_OK) goto done;
  for (i = 0; i < nf; ++i) {
    long double v = 0;
    for (j = 0; j < m; ++j) v += s->R[i * m + j] * beta[j];
    c[i] = (double)v;
  }
  for (i = 0; i < P->nd; ++i) {
    long double d = 0;
    for (j = 0; j < m; ++j) d += P->delta[i * m + j] * beta[j];
    rough += P->weight * (double)(d * d);
  }
  result->degree = s->degree;
  result->knot_count = s->knot_count;
  result->basis_size = nf;
  if ((st = dup(s->knots, s->knot_count, sizeof(double), (void**)&result->knots)) != DATAMUNGE_OK) goto done;
  result->coefficients = c, c = NULL;
  result->n_coefficients = nf;
  result->options = *o;
  if ((st = dup(splits, n_splits, sizeof(int), (void**)&result->splits)) != DATAMUNGE_OK) goto done;
  result->n_splits = n_splits;
  if ((st = dup(s->cells, s->n_cells, sizeof(Cell), (void**)&result->cells)) != DATAMUNGE_OK) goto done;
  result->n_cells = s->n_cells;
  result->fit_evaluations = 1;
  result->parameters = (int)m;
  result->roughness = rough;
  if ((st = fit_mse(result, x, y, n, &result->training_mse)) != DATAMUNGE_OK) goto done;
  result->validation_mse = NAN;
  if (!isfinite(result->training_mse) || !isfinite(rough))
    st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "adaptive spline: nonfinite fit");
done:
  datamunge_free(normal);
  datamunge_free(L);
  datamunge_free(beta);
  datamunge_free(c);
  if (st != DATAMUNGE_OK) datamunge_fda_AdaptiveSplineFit_clear(result);
  return st;
}

/** @brief Fits a single multiplier (C++ fit()). */
static datamunge_status fit(const double* x, const double* y, size_t n, const Options* o, const int* splits,
                            size_t n_splits, Fit* out) {
  Prepared P;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(prepare(x, y, n, o, splits, n_splits, o->lambda > 0, &P));
  st = solve_prepared(&P, x, y, n, o, splits, n_splits, out);
  prepared_clear(&P);
  return st;
}

/** @brief Training score on one half-open parent interval (including the global maximum). */
static datamunge_status local_mse(const Fit* f, const Cell* cell, const double* x, const double* y, size_t n,
                                  int* count, double* out) {
  double* pred;
  double sum = 0;
  size_t i;
  DATAMUNGE_TRY(fit_predict(f, x, n, &pred));
  *count = 0;
  for (i = 0; i < n; ++i)
    if (x[i] >= cell->lower && (x[i] < cell->upper || cell->upper == f->options.upper)) {
      const double r = y[i] - pred[i];
      sum += r * r;
      ++*count;
    }
  datamunge_free(pred);
  *out = *count ? sum / *count : INFINITY;
  return DATAMUNGE_OK;
}

/** @brief Spanwise exact integral of the squared second derivative divided by cell width. */
static datamunge_status curvature(const Fit* f, const Cell* cell, double* out) {
  static const double nodes[] = {-.8611363115940526, -.3399810435848563, .3399810435848563, .8611363115940526};
  static const double weights[] = {.3478548451374539, .6521451548625461, .6521451548625461, .3478548451374539};
  const datamunge_fda_BSplineBasisView basis = basis_view(f->degree, f->knots, f->knot_count);
  size_t degree = 0, kc = 0, nc = 0, i, *idx = NULL;
  double *knots = NULL, *c = NULL, *val = NULL, integral = 0;
  datamunge_fda_BSplineBasisView d;
  datamunge_status st = DATAMUNGE_OK;
  if (f->degree < 2) {
    *out = 0.;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(differentiated(&basis, f->coefficients, f->n_coefficients, 2, &degree, &knots, &kc, &c, &nc));
  d = basis_view(degree, knots, kc);
  idx = (size_t*)datamunge_alloc((degree + 1) * sizeof *idx);
  val = (double*)datamunge_alloc((degree + 1) * sizeof *val);
  if (!idx || !val) st = oom();
  for (i = 0; st == DATAMUNGE_OK && i + 1 < f->knot_count; ++i) {
    const double lo = cell->lower < f->knots[i] ? f->knots[i] : cell->lower;
    const double hi = f->knots[i + 1] < cell->upper ? f->knots[i + 1] : cell->upper;
    int q;
    if (hi <= lo) continue;
    for (q = 0; q < 4 && st == DATAMUNGE_OK; ++q) {
      const double t = (lo + hi) / 2 + (hi - lo) * nodes[q] / 2;
      double v = 0;
      if (!isfinite(t)) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: nonfinite coordinate");
        break;
      }
      st = eval_sum(&d, c, t, idx, val, &v);
      integral += (hi - lo) * weights[q] * v * v / 2;
    }
  }
  datamunge_free(idx);
  datamunge_free(val);
  datamunge_free(knots);
  datamunge_free(c);
  if (st == DATAMUNGE_OK) *out = integral / (cell->upper - cell->lower);
  return st;
}

/** @brief Snapshot of one path score. */
static Step step_of(const Fit* f, int cell) {
  Step s;
  s.splits = (int)f->n_splits;
  s.parameters = f->parameters;
  s.training_mse = f->training_mse;
  s.validation_mse = f->validation_mse;
  s.roughness = f->roughness;
  s.objective = f->training_mse + f->options.lambda * f->roughness;
  s.refined_cell = cell;
  s.lambda = f->options.lambda;
  return s;
}

/** @brief A growable record list. */
typedef struct Audit {
  void* data;  /**< Records. */
  size_t n;    /**< Used. */
  size_t cap;  /**< Allocated. */
} Audit;

/** @brief Appends one record of @p size bytes. */
static datamunge_status audit_push(Audit* a, const void* rec, size_t size) {
  DATAMUNGE_TRY(reserve(&a->data, &a->cap, a->n + 1, size));
  memcpy((char*)a->data + a->n * size, rec, size);
  ++a->n;
  return DATAMUNGE_OK;
}

/** @brief Inserts @p v into the ascending distinct list @p e (stable insertion). */
static void sorted_insert(double* e, size_t* n, double v) {
  size_t j = *n;
  while (j > 0 && v < e[j - 1]) e[j] = e[j - 1], --j;
  e[j] = v;
  ++*n;
}

/** @brief Tunes one accepted tree (C++ tune_tree()). */
static datamunge_status tune_tree(const double* x, const double* y, size_t n, const double* vx, const double* vy,
                                  size_t nv, const datamunge_fda_JointAdaptiveSplineOptions* search, const int* splits,
                                  size_t n_splits, double previous, Audit* audit, int* attempts, int* failures,
                                  Fit* best) {
  Prepared P;
  double *seeds = NULL, *evaluated = NULL, loss = INFINITY;
  size_t n_seeds = 0, n_eval = 0, winning_record = 0, i, cap;
  int penalized = previous > 0, round;
  datamunge_status st;
  for (i = 0; i < search->n_lambdas; ++i)
    if (search->lambdas[i] > 0) penalized = 1;
  memset(best, 0, sizeof *best);
  DATAMUNGE_TRY(fit_default(best));
  st = prepare(x, y, n, &search->spline, splits, n_splits, penalized, &P);
  if (st != DATAMUNGE_OK) {
    datamunge_fda_AdaptiveSplineFit_clear(best);
    return st;
  }
  cap = search->n_lambdas + 1 + 2 * (size_t)(search->lambda_refinements > 0 ? search->lambda_refinements : 0);
  seeds = (double*)datamunge_alloc(cap * sizeof *seeds);
  evaluated = (double*)datamunge_alloc(cap * sizeof *evaluated);
  if (!seeds || !evaluated) {
    st = oom();
    goto done;
  }
  /* Sorted distinct seeds (stable insertion sort; equal values keep the first). */
  for (i = 0; i < search->n_lambdas; ++i) sorted_insert(seeds, &n_seeds, search->lambdas[i]);
  if (isfinite(previous)) sorted_insert(seeds, &n_seeds, previous);
  {
    size_t w = 0;
    for (i = 0; i < n_seeds; ++i)
      if (w == 0 || !(seeds[w - 1] == seeds[i])) seeds[w++] = seeds[i];
    n_seeds = w;
  }
  for (round = -1; round < search->lambda_refinements; ++round) {
    double probes[2];
    size_t n_probes = 0, q;
    const double* list;
    if (round < 0) {
      list = seeds, n_probes = n_seeds;
    } else {
      size_t index = 0;
      /* evaluated is kept sorted below; find best's lambda. */
      while (index < n_eval && !(evaluated[index] == best->options.lambda)) ++index;
      if (index > 0) {
        const double a = evaluated[index - 1], b = evaluated[index];
        probes[n_probes++] = a == 0 ? b / 2 : exp((log(a) + log(b)) / 2);
      }
      if (index + 1 < n_eval) {
        const double a = evaluated[index], b = evaluated[index + 1];
        probes[n_probes++] = a == 0 ? b / 2 : exp((log(a) + log(b)) / 2);
      }
      list = probes;
    }
    for (q = 0; q < n_probes; ++q) {
      const double lambda = list[q];
      Tuning entry;
      Fit candidate;
      Options o;
      size_t e;
      int seen = 0;
      for (e = 0; e < n_eval; ++e)
        if (evaluated[e] == lambda) seen = 1;
      if (seen) continue;
      if (n_eval == cap) {
        double* grown = (double*)datamunge_realloc(evaluated, 2 * cap * sizeof *evaluated);
        if (!grown) {
          st = oom();
          goto done;
        }
        evaluated = grown, cap *= 2;
      }
      /* The C++ appends then sorts before each refinement round; inserting in order is equivalent
         for the lookups (distinct values). */
      evaluated[n_eval++] = lambda;
      memset(&entry, 0, sizeof entry);
      entry.splits = (int)n_splits;
      entry.lambda = lambda;
      entry.validation_mse = INFINITY;
      entry.fitted = false;
      entry.selected = false;
      ++*attempts;
      o = search->spline;
      o.lambda = lambda;
      st = solve_prepared(&P, x, y, n, &o, splits, n_splits, &candidate);
      if (st == DATAMUNGE_OK) {
        st = fit_mse(&candidate, vx, vy, nv, &candidate.validation_mse);
        if (st == DATAMUNGE_OK && !isfinite(candidate.validation_mse))
          st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "adaptive spline: nonfinite tuning loss");
        if (st == DATAMUNGE_OK) {
          entry.fitted = true;
          entry.validation_mse = candidate.validation_mse;
          if (!isfinite(loss) || improves(entry.validation_mse, loss) ||
              (!improves(loss, entry.validation_mse) && lambda < best->options.lambda)) {
            fit_move(best, &candidate);
            loss = entry.validation_mse;
            winning_record = audit->n;
          }
        }
        datamunge_fda_AdaptiveSplineFit_clear(&candidate);
      }
      if (st != DATAMUNGE_OK) {
        if (!caught(st)) goto done;
        ++*failures;
        st = DATAMUNGE_OK;
      }
      if ((st = audit_push(audit, &entry, sizeof entry)) != DATAMUNGE_OK) goto done;
    }
    if (round < 0 && !isfinite(loss)) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "adaptive spline: no identified root/tuning fit");
      goto done;
    }
    /* Sort evaluated ascending (distinct values) before the next round. */
    {
      size_t a, b2;
      for (a = 1; a < n_eval; ++a) {
        const double v = evaluated[a];
        b2 = a;
        while (b2 > 0 && v < evaluated[b2 - 1]) evaluated[b2] = evaluated[b2 - 1], --b2;
        evaluated[b2] = v;
      }
    }
  }
  ((Tuning*)audit->data)[winning_record].selected = true;
  st = DATAMUNGE_OK;
done:
  prepared_clear(&P);
  datamunge_free(seeds);
  datamunge_free(evaluated);
  if (st != DATAMUNGE_OK) datamunge_fda_AdaptiveSplineFit_clear(best);
  return st;
}

/* ------------------------------------------------------------------ public fits */

datamunge_status datamunge_fda_fit_hierarchical_pspline(const double* x, size_t nx, const double* y, size_t ny,
                                                       const Options* o, const int* splits, size_t n_splits,
                                                       Fit* out) {
  Step s;
  datamunge_status st;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(controls(o));
  DATAMUNGE_TRY(data(x, nx, y, ny, o, 1));
  DATAMUNGE_TRY(fit(x, y, nx, o, splits, n_splits, out));
  s = step_of(out, -1);
  st = dup(&s, 1, sizeof s, (void**)&out->path);
  if (st != DATAMUNGE_OK) {
    datamunge_fda_AdaptiveSplineFit_clear(out);
    return st;
  }
  out->n_path = 1;
  return DATAMUNGE_OK;
}

/** @brief Counts training rows on each side of a cell's midpoint. */
static void child_counts(const Cell* cell, const double* x, size_t n, double upper, int* nl, int* nr) {
  const double mid = (cell->lower + cell->upper) / 2;
  size_t i;
  *nl = 0, *nr = 0;
  for (i = 0; i < n; ++i) {
    const double t = x[i];
    if (t >= cell->lower && (t < cell->upper || cell->upper == upper)) {
      if (t < mid)
        ++*nl;
      else
        ++*nr;
    }
  }
}

/** @brief Hands the audits to @p best. */
static void finish(Fit* best, Audit* path, Audit* cands, Audit* tuning) {
  datamunge_free(best->path);
  datamunge_free(best->candidates);
  datamunge_free(best->tuning);
  best->path = (Step*)path->data, best->n_path = path->n;
  best->candidates = (Candidate*)cands->data, best->n_candidates = cands->n;
  best->tuning = tuning ? (Tuning*)tuning->data : NULL, best->n_tuning = tuning ? tuning->n : 0;
  memset(path, 0, sizeof *path);
  memset(cands, 0, sizeof *cands);
  if (tuning) memset(tuning, 0, sizeof *tuning);
}

/** @brief Appends @p id to a copy of @p splits. */
static datamunge_status with_split(const int* splits, size_t n, int id, int** out) {
  *out = (int*)datamunge_alloc((n + 1) * sizeof(int));
  if (!*out) return oom();
  if (n) memcpy(*out, splits, n * sizeof(int));
  (*out)[n] = id;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fda_fit_adaptive_pspline(const double* x, size_t nx, const double* y, size_t ny,
                                                   const double* vx, size_t nvx, const double* vy, size_t nvy,
                                                   const Options* o, Fit* out) {
  Fit current, best, winner, candidate;
  Audit path = {0}, audit = {0};
  int failures = 0, iteration;
  datamunge_status st;
  Step s;
  memset(out, 0, sizeof *out);
  memset(&current, 0, sizeof current);
  memset(&best, 0, sizeof best);
  memset(&winner, 0, sizeof winner);
  memset(&candidate, 0, sizeof candidate);
  DATAMUNGE_TRY(controls(o));
  DATAMUNGE_TRY(data(x, nx, y, ny, o, 1));
  DATAMUNGE_TRY(data(vx, nvx, vy, nvy, o, 0));
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  CHECK(fit(x, y, nx, o, NULL, 0, &current));
  CHECK(fit_mse(&current, vx, vy, nvx, &current.validation_mse));
  CHECK(fit_copy(&current, &best));
  s = step_of(&current, -1);
  CHECK(audit_push(&path, &s, sizeof s));
  for (iteration = 1; iteration <= o->max_splits; ++iteration) {
    double max_gain = 0;
    int chosen = -1;
    size_t record = 0, ci;
    datamunge_fda_AdaptiveSplineFit_clear(&winner);
    for (ci = 0; ci < current.n_cells; ++ci) {
      const Cell cell = current.cells[ci];
      int nl, nr, count = 0, *proposed = NULL;
      double before;
      Candidate entry;
      if (cell.split || cell.depth >= o->max_depth) continue;
      child_counts(&cell, x, nx, o->upper, &nl, &nr);
      if (nl < o->min_child_observations || nr < o->min_child_observations) continue;
      CHECK(local_mse(&current, &cell, x, y, nx, &count, &before));
      memset(&entry, 0, sizeof entry);
      entry.step = iteration, entry.cell = cell.id, entry.observations = count, entry.mse_before = before;
      entry.mse_after = NAN, entry.gain = -INFINITY, entry.fitted = false, entry.selected = false;
      entry.lambda = o->lambda;
      CHECK(with_split(current.splits, current.n_splits, cell.id, &proposed));
      st = fit(x, y, nx, o, proposed, current.n_splits + 1, &candidate);
      datamunge_free(proposed);
      if (st == DATAMUNGE_OK) {
        if (candidate.parameters <= current.parameters) {
          st = local_mse(&candidate, &cell, x, y, nx, &count, &entry.mse_after);
          if (st == DATAMUNGE_OK) {
            entry.gain = before - entry.mse_after;
            entry.fitted = true;
            datamunge_fda_AdaptiveSplineFit_clear(&candidate);
            CHECK(audit_push(&audit, &entry, sizeof entry));
            continue;
          }
        } else {
          st = local_mse(&candidate, &cell, x, y, nx, &count, &entry.mse_after);
          if (st == DATAMUNGE_OK) {
            entry.gain = before - entry.mse_after;
            entry.priority = entry.gain;
            entry.fitted = true;
            if (improves(-entry.gain, -max_gain)) {
              max_gain = entry.gain;
              chosen = cell.id;
              fit_move(&winner, &candidate);
              record = audit.n;
            }
          }
        }
        datamunge_fda_AdaptiveSplineFit_clear(&candidate);
      }
      if (st != DATAMUNGE_OK) {
        if (!caught(st)) goto done;
        ++failures;
      }
      CHECK(audit_push(&audit, &entry, sizeof entry));
    }
    if (chosen < 0) break;
    ((Candidate*)audit.data)[record].selected = true;
    fit_move(&current, &winner);
    CHECK(fit_mse(&current, vx, vy, nvx, &current.validation_mse));
    s = step_of(&current, chosen);
    CHECK(audit_push(&path, &s, sizeof s));
    if (improves(current.validation_mse, best.validation_mse)) CHECK(fit_assign(&best, &current));
  }
  finish(&best, &path, &audit, NULL);
  best.failed_candidates = failures;
  best.fit_evaluations = 1 + (int)best.n_candidates;
  fit_move(out, &best);
  st = DATAMUNGE_OK;
#undef CHECK
done:
  datamunge_fda_AdaptiveSplineFit_clear(&current);
  datamunge_fda_AdaptiveSplineFit_clear(&best);
  datamunge_fda_AdaptiveSplineFit_clear(&winner);
  datamunge_fda_AdaptiveSplineFit_clear(&candidate);
  datamunge_free(path.data);
  datamunge_free(audit.data);
  return st;
}

datamunge_status datamunge_fda_fit_joint_adaptive_pspline(const double* x, size_t nx, const double* y, size_t ny,
                                                         const double* vx, size_t nvx, const double* vy, size_t nvy,
                                                         const datamunge_fda_JointAdaptiveSplineOptions* search,
                                                         Fit* out) {
  Options o = search->spline;
  Fit current, best, winner, candidate, next;
  Audit path = {0}, audit = {0}, tuning = {0};
  int attempts = 0, failures = 0, iteration;
  size_t i;
  datamunge_status st;
  Step s;
  memset(out, 0, sizeof *out);
  memset(&current, 0, sizeof current);
  memset(&best, 0, sizeof best);
  memset(&winner, 0, sizeof winner);
  memset(&candidate, 0, sizeof candidate);
  memset(&next, 0, sizeof next);
  o.lambda = 0; /* The scalar option is deliberately superseded by the search seeds. */
  DATAMUNGE_TRY(controls(&o));
  DATAMUNGE_TRY(data(x, nx, y, ny, &o, 1));
  DATAMUNGE_TRY(data(vx, nvx, vy, nvy, &o, 0));
  if (search->n_lambdas == 0 || search->n_lambdas > 64 || search->lambda_refinements < 0 ||
      search->lambda_refinements > 8 || (search->curvature_priority && o.degree < 2))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: invalid joint search controls");
  for (i = 0; i < search->n_lambdas; ++i)
    if (!isfinite(search->lambdas[i]) || search->lambdas[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "adaptive spline: invalid lambda seed");
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  CHECK(tune_tree(x, y, nx, vx, vy, nvx, search, NULL, 0, NAN, &tuning, &attempts, &failures, &current));
  CHECK(fit_copy(&current, &best));
  s = step_of(&current, -1);
  CHECK(audit_push(&path, &s, sizeof s));
  for (iteration = 1; iteration <= o.max_splits; ++iteration) {
    int chosen = -1;
    double highest = -INFINITY;
    size_t record = 0, ci;
    datamunge_fda_AdaptiveSplineFit_clear(&winner);
    for (ci = 0; ci < current.n_cells; ++ci) {
      const Cell cell = current.cells[ci];
      int nl, nr, count = 0, *splits = NULL;
      Candidate entry;
      if (cell.split || cell.depth >= o.max_depth) continue;
      child_counts(&cell, x, nx, o.upper, &nl, &nr);
      if (nl < o.min_child_observations || nr < o.min_child_observations) continue;
      memset(&entry, 0, sizeof entry);
      entry.step = iteration;
      entry.cell = cell.id;
      entry.observations = nl + nr;
      entry.lambda = current.options.lambda;
      CHECK(local_mse(&current, &cell, x, y, nx, &count, &entry.mse_before));
      entry.mse_after = NAN;
      entry.gain = -INFINITY;
      CHECK(curvature(&current, &cell, &entry.mean_curvature_squared));
      CHECK(with_split(current.splits, current.n_splits, cell.id, &splits));
      ++attempts;
      st = fit(x, y, nx, &current.options, splits, current.n_splits + 1, &candidate);
      datamunge_free(splits);
      if (st == DATAMUNGE_OK) {
        st = local_mse(&candidate, &cell, x, y, nx, &count, &entry.mse_after);
        if (st == DATAMUNGE_OK) {
          entry.gain = entry.mse_before - entry.mse_after;
          entry.fitted = true;
          entry.priority = search->curvature_priority ? pow(cell.upper - cell.lower, 4) * entry.mean_curvature_squared
                                                      : entry.gain;
          if (candidate.parameters > current.parameters && improves(-entry.gain, 0) &&
              (chosen < 0 || improves(-entry.priority, -highest))) {
            highest = entry.priority;
            chosen = cell.id;
            record = audit.n;
            fit_move(&winner, &candidate);
          }
        }
        datamunge_fda_AdaptiveSplineFit_clear(&candidate);
      }
      if (st != DATAMUNGE_OK) {
        if (!caught(st)) goto done;
        ++failures;
      }
      CHECK(audit_push(&audit, &entry, sizeof entry));
    }
    if (chosen < 0) break;
    ((Candidate*)audit.data)[record].selected = true;
    CHECK(tune_tree(x, y, nx, vx, vy, nvx, search, winner.splits, winner.n_splits, current.options.lambda, &tuning,
                    &attempts, &failures, &next));
    fit_move(&current, &next);
    s = step_of(&current, chosen);
    CHECK(audit_push(&path, &s, sizeof s));
    if (improves(current.validation_mse, best.validation_mse)) CHECK(fit_assign(&best, &current));
  }
  finish(&best, &path, &audit, &tuning);
  best.fit_evaluations = attempts;
  best.failed_candidates = failures;
  fit_move(out, &best);
  st = DATAMUNGE_OK;
#undef CHECK
done:
  datamunge_fda_AdaptiveSplineFit_clear(&current);
  datamunge_fda_AdaptiveSplineFit_clear(&best);
  datamunge_fda_AdaptiveSplineFit_clear(&winner);
  datamunge_fda_AdaptiveSplineFit_clear(&candidate);
  datamunge_fda_AdaptiveSplineFit_clear(&next);
  datamunge_free(path.data);
  datamunge_free(audit.data);
  datamunge_free(tuning.data);
  return st;
}

/* ------------------------------------------------------------------ mesh plot */

/** @brief An opaque colour. */
static datamunge_plot_RGB rgb(int r, int g, int b) {
  datamunge_plot_RGB c;
  c.r = r, c.g = g, c.b = b, c.alpha = 1.0;
  return c;
}

datamunge_status datamunge_fda_adaptive_spline_mesh_plot(datamunge_plot_PlotBuilder* p, const Cell* cells, size_t n,
                                                        double lower, double upper, datamunge_text title) {
  int depth = 0, d;
  size_t i;
  double* pos;
  datamunge_text* labels;
  char* text;
  datamunge_status st = DATAMUNGE_OK;
  for (i = 0; i < n; ++i) {
    const Cell* c = &cells[i];
    const double y = -(double)c->depth;
    depth = depth < c->depth ? c->depth : depth;
    {
      const double x0 = c->lower, x1 = c->upper;
      DATAMUNGE_TRY(datamunge_plot_segments(p, &x0, 1, &y, 1, &x1, 1, &y, 1, c->split ? rgb(148, 163, 184) : rgb(37, 99, 235),
                                            c->split ? 2. : 5.));
    }
    {
      const double xs[2] = {c->lower, c->upper};
      const double y0[2] = {-(double)c->depth - .12, -(double)c->depth - .12};
      const double y1[2] = {-(double)c->depth + .12, -(double)c->depth + .12};
      DATAMUNGE_TRY(datamunge_plot_segments(p, xs, 2, y0, 2, xs, 2, y1, 2, rgb(51, 65, 85), 1.));
    }
  }
  pos = (double*)datamunge_alloc((size_t)(depth + 1) * sizeof *pos);
  labels = (datamunge_text*)datamunge_alloc((size_t)(depth + 1) * sizeof *labels);
  text = (char*)datamunge_alloc((size_t)(depth + 1) * 16);
  if (!pos || !labels || !text) {
    st = oom();
    goto done;
  }
  for (d = 0; d <= depth; ++d) {
    char* t = text + (size_t)d * 16;
    pos[d] = -(double)d;
    datamunge_text_snprintf(t, 16, "%d", d);
    labels[d] = datamunge_text_of(t);
  }
#define CHECK(expr)                     \
  do {                                  \
    st = (expr);                        \
    if (st != DATAMUNGE_OK) goto done;  \
  } while (0)
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_SUBTITLE,
                                datamunge_text_of("Grey: split parents; blue: selected leaf intervals")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("x")));
  CHECK(datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Refinement depth")));
  CHECK(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), lower, upper));
  CHECK(datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), -depth - .5, .5));
  CHECK(datamunge_plot_y_ticks(p, pos, (size_t)depth + 1, labels, (size_t)depth + 1));
  datamunge_plot_settings(p)->show_grid = false;
  datamunge_plot_PlotSettings_set_size(datamunge_plot_settings(p), 1000, 330);
#undef CHECK
done:
  datamunge_free(pos);
  datamunge_free(labels);
  datamunge_free(text);
  return st;
}
