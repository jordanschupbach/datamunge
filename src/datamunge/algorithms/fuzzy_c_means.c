/** @file fuzzy_c_means.c
 *  @brief Checked fuzzy c-means kernel shared by the fit, the trace and the queries.
 */
#include <datamunge/algorithms/fuzzy_c_means.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

typedef datamunge_algorithms_FuzzyCMeansRows fcm_rows;
typedef datamunge_algorithms_FuzzyCMeansWork fcm_work;

/** @brief Size of the C++ std::vector<FuzzyCMeansFrame> element (for its max_size()). */
#define FCM_CXX_FRAME_SIZE (sizeof(size_t) + 15 * sizeof(void*) + 4 * sizeof(double))
#define FCM_CXX_ROW_SIZE (3 * sizeof(void*))

static datamunge_status fcm_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FCM count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status fcm_mul(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FCM count overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status fcm_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "FCM: out of memory"); }

#define FCM_FINITE(x)                                                                          \
  do {                                                                                         \
    if (!isfinite(x)) return datamunge_error(DATAMUNGE_OVERFLOW, "FCM nonfinite arithmetic"); \
  } while (0)

static datamunge_status fcm_width(fcm_rows x, size_t* out) {
  const size_t d = x.count ? x.widths[0] : 0;
  for (size_t i = 0; i < x.count; ++i)
    if (x.widths[i] != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM ragged matrix");
  *out = d;
  return DATAMUNGE_OK;
}

static datamunge_status fcm_values(fcm_rows x) {
  for (size_t i = 0; i < x.count; ++i)
    for (size_t k = 0; k < x.widths[i]; ++k)
      if (!isfinite(x.rows[i][k])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM finite entries required");
  return DATAMUNGE_OK;
}

static datamunge_status fcm_parameters(double m, double tol) {
  if (!isfinite(m) || m <= 1 || !isfinite(tol) || tol < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM requires finite m>1 and tol>=0");
  return DATAMUNGE_OK;
}

static datamunge_status fcm_membership_shape(fcm_rows u, size_t n, size_t c) {
  size_t d = 0;
  DATAMUNGE_TRY(fcm_width(u, &d));
  if (u.count != n || (u.count && d != c)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM membership shape");
  return DATAMUNGE_OK;
}

static datamunge_status fcm_simplex(fcm_rows u) {
  for (size_t i = 0; i < u.count; ++i) {
    long double sum = 0;
    for (size_t j = 0; j < u.widths[i]; ++j) {
      const double x = u.rows[i][j];
      if (!isfinite(x) || x < 0 || x > 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM membership value");
      sum += x;
    }
    if (fabsl(sum - 1.L) > 1e-12L) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM membership row sum");
  }
  return DATAMUNGE_OK;
}

static datamunge_status fcm_query_shape(fcm_rows data, fcm_rows centers, size_t* out) {
  size_t d = 0, cd = 0;
  DATAMUNGE_TRY(fcm_width(data, &d));
  DATAMUNGE_TRY(fcm_width(centers, &cd));
  if (!centers.count || (data.count && d != cd))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM point/center dimensions");
  *out = cd;
  return DATAMUNGE_OK;
}

static datamunge_status fcm_work_bounds(size_t n, size_t d, size_t c, size_t t, bool capture) {
  size_t nc = 0, steps = 0, x = 0, cd = 0;
  DATAMUNGE_TRY(fcm_mul(n, c, &nc));
  DATAMUNGE_TRY(fcm_mul(nc, t, &steps));
  DATAMUNGE_TRY(fcm_mul(steps, d, &x));
  DATAMUNGE_TRY(fcm_mul(steps, c, &x));
  DATAMUNGE_TRY(fcm_mul(c, d, &cd));
  DATAMUNGE_TRY(fcm_mul(cd, t, &x));
  if (capture) {
    size_t t2 = 0, t21 = 0;
    DATAMUNGE_TRY(fcm_mul(t, 2, &t2));
    DATAMUNGE_TRY(fcm_add(t2, 1, &t21));
    DATAMUNGE_TRY(fcm_mul(nc, t21, &x));
  }
  return DATAMUNGE_OK;
}

/* Flat matrices below: data n x d (row pointers), centers c x d, u n x c. */

static datamunge_status fcm_sq_dist(const double* a, const double* b, size_t d, double* out) {
  double s = 0;
  for (size_t i = 0; i < d; ++i) {
    const double t = a[i] - b[i];
    s += t * t;
    FCM_FINITE(s);
  }
  *out = s;
  return DATAMUNGE_OK;
}

static datamunge_status fcm_objective(const double* const* data, size_t n, const double* const* centers, size_t c,
                                      size_t d, const double* const* u, double m, size_t* pairs, double* out) {
  double J = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < c; ++j) {
      double sq = 0;
      DATAMUNGE_TRY(fcm_sq_dist(data[i], centers[j], d, &sq));
      J += pow(u[i][j], m) * sq;
      ++*pairs;
      FCM_FINITE(J);
    }
  *out = J;
  return DATAMUNGE_OK;
}

/** @brief Membership update into u (n x c flat); @p dist is c scratch entries, or the n x c capture block. */
static datamunge_status fcm_update(const double* const* data, size_t n, const double* centers, size_t c, size_t d,
                                   double* u, double m, fcm_work* w, double* dist_scratch, double* captured,
                                   double* max_out) {
  const double p = 2.0 / (m - 1.0);
  double max_change = 0;
  for (size_t i = 0; i < n; ++i) {
    double* dist = captured ? captured + i * c : dist_scratch;
    bool coincident = false;
    size_t coincident_j = 0;
    for (size_t j = 0; j < c; ++j) {
      double sq = 0;
      DATAMUNGE_TRY(fcm_sq_dist(data[i], centers + j * d, d, &sq));
      dist[j] = sqrt(sq);
      ++w->membership_distances;
      if (dist[j] < 1e-12) {
        coincident = true;
        coincident_j = j;
      }
    }
    for (size_t j = 0; j < c; ++j) {
      double newu;
      if (coincident)
        newu = j == coincident_j ? 1.0 : 0.0;
      else {
        double sum = 0;
        for (size_t l = 0; l < c; ++l) {
          sum += pow(dist[j] / dist[l], p);
          ++w->ratio_powers;
          FCM_FINITE(sum);
        }
        newu = 1.0 / sum;
        FCM_FINITE(newu);
      }
      const double change = fabs(newu - u[i * c + j]);
      if (max_change < change) max_change = change;
      u[i * c + j] = newu;
      ++w->membership_updates;
    }
  }
  *max_out = max_change;
  return DATAMUNGE_OK;
}

/** @brief Row-pointer view of a flat r x cols matrix (into @p ptrs). */
static const double* const* fcm_view(const double* flat, size_t r, size_t cols, const double** ptrs) {
  for (size_t i = 0; i < r; ++i) ptrs[i] = flat + i * cols;
  return ptrs;
}

static void fcm_result_free(datamunge_algorithms_FuzzyCMeansResult* r) {
  datamunge_free(r->centers);
  datamunge_free(r->membership);
  memset(r, 0, sizeof *r);
}

void datamunge_algorithms_FuzzyCMeansRun_free(datamunge_algorithms_FuzzyCMeansRun* run) {
  if (!run) return;
  fcm_result_free(&run->result);
  memset(run, 0, sizeof *run);
}

void datamunge_algorithms_FuzzyCMeansTrace_free(datamunge_algorithms_FuzzyCMeansTrace* t) {
  if (!t) return;
  datamunge_algorithms_FuzzyCMeansRun_free(&t->run);
  datamunge_free(t->data);
  datamunge_free(t->initial_membership);
  datamunge_free(t->initial_centers);
  for (size_t f = 0; f < t->frame_count; ++f) datamunge_free(t->frames[f].centers);
  datamunge_free(t->frames);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_fuzzy_c_means_trace_entries(size_t n, size_t d, size_t c, size_t t, size_t* out) {
  if (!c || c > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM needs 0<c<=n");
  if (n > (size_t)PTRDIFF_MAX / FCM_CXX_ROW_SIZE || c > (size_t)PTRDIFF_MAX / FCM_CXX_ROW_SIZE ||
      d > (size_t)PTRDIFF_MAX / sizeof(double) || c > (size_t)PTRDIFF_MAX / sizeof(double) ||
      t > (size_t)PTRDIFF_MAX / FCM_CXX_FRAME_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FCM trace vector capacity");
  DATAMUNGE_TRY(fcm_work_bounds(n, d, c, t, true));
  size_t nd = 0, nc = 0, cd = 0, a = 0, base = 0, frame = 0, tf = 0;
  DATAMUNGE_TRY(fcm_mul(n, d, &nd));
  DATAMUNGE_TRY(fcm_mul(n, c, &nc));
  DATAMUNGE_TRY(fcm_mul(c, d, &cd));
  DATAMUNGE_TRY(fcm_mul(2, n, &a));
  DATAMUNGE_TRY(fcm_add(a, c, &base));
  DATAMUNGE_TRY(fcm_add(base, nd, &base));
  DATAMUNGE_TRY(fcm_add(base, nc, &base));
  DATAMUNGE_TRY(fcm_add(base, cd, &base));
  DATAMUNGE_TRY(fcm_mul(3, c, &a));
  DATAMUNGE_TRY(fcm_add(1, a, &frame));
  DATAMUNGE_TRY(fcm_mul(2, n, &a));
  DATAMUNGE_TRY(fcm_add(frame, a, &frame));
  DATAMUNGE_TRY(fcm_mul(2, cd, &a));
  DATAMUNGE_TRY(fcm_add(frame, a, &frame));
  DATAMUNGE_TRY(fcm_mul(2, nc, &a));
  DATAMUNGE_TRY(fcm_add(frame, a, &frame));
  DATAMUNGE_TRY(fcm_mul(t, frame, &tf));
  return fcm_add(base, tf, out);
}

static datamunge_status fcm_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

/** @brief Scratch owned by one run. */
typedef struct fcm_scratch {
  const double** ptrs; /* max(n, c) row pointers */
  const double** ptrs2;
  double* num;  /* d */
  double* dist; /* c */
} fcm_scratch;

static datamunge_status fcm_iterate(fcm_rows data, size_t n, size_t d, size_t c, double m, size_t t, double tol,
                                    bool capture, double* u, double* centers,
                                    datamunge_algorithms_FuzzyCMeansTrace* out, size_t* frame_cap, fcm_scratch* s) {
  datamunge_algorithms_FuzzyCMeansRun* run = &out->run;
  fcm_work* w = &run->work;
  double previous = 0;
  if (capture) {
    DATAMUNGE_TRY(fcm_objective(data.rows, n, fcm_view(centers, c, d, s->ptrs), c, d, fcm_view(u, n, c, s->ptrs2), m,
                                &w->diagnostic_objective_pairs, &out->initial_objective));
    previous = out->initial_objective;
  }
  for (size_t iter = 0; iter < t; ++iter) {
    datamunge_algorithms_FuzzyCMeansFrame f;
    memset(&f, 0, sizeof f);
    f.iteration = iter;
    f.objective_before = previous;
    if (capture) {
      if (out->frame_count == *frame_cap) {
        const size_t next = *frame_cap ? *frame_cap * 2 : 8;
        datamunge_algorithms_FuzzyCMeansFrame* p =
            (datamunge_algorithms_FuzzyCMeansFrame*)datamunge_realloc(out->frames, next * sizeof *p);
        if (!p) return fcm_oom();
        out->frames = p;
        *frame_cap = next;
      }
      const size_t cells = 2 * c * d + 2 * n * c + c;
      f.centers = (double*)datamunge_alloc(cells * sizeof(double));
      if (!f.centers) return fcm_oom();
      f.membership = f.centers + c * d;
      f.numerators = f.membership + n * c;
      f.distances = f.numerators + c * d;
      f.denominators = f.distances + n * c;
      out->frames[out->frame_count++] = f; /* owned by the trace from here on; filled in place */
    }
    datamunge_algorithms_FuzzyCMeansFrame* fp = capture ? &out->frames[out->frame_count - 1] : &f;
    for (size_t j = 0; j < c; ++j) {
      double* num = capture ? fp->numerators + j * d : s->num;
      for (size_t k = 0; k < d; ++k) num[k] = 0.0;
      double den = 0;
      bool positive = false;
      for (size_t i = 0; i < n; ++i) {
        const double uij = u[i * c + j];
        const double weight = pow(uij, m);
        ++w->center_weights;
        FCM_FINITE(weight);
        positive = positive || uij > 0;
        for (size_t k = 0; k < d; ++k) {
          num[k] += weight * data.rows[i][k];
          ++w->weighted_coordinates;
          FCM_FINITE(num[k]);
        }
        den += weight;
        FCM_FINITE(den);
      }
      if (capture) fp->denominators[j] = den;
      if (den > 0)
        for (size_t k = 0; k < d; ++k) {
          centers[j * d + k] = num[k] / den;
          FCM_FINITE(centers[j * d + k]);
          ++w->center_divisions;
        }
      else if (positive)
        return datamunge_error(DATAMUNGE_UNDERFLOW_ERROR, "FCM all positive cluster weights underflow");
    }
    if (capture)
      DATAMUNGE_TRY(fcm_objective(data.rows, n, fcm_view(centers, c, d, s->ptrs), c, d, fcm_view(u, n, c, s->ptrs2), m,
                                  &w->diagnostic_objective_pairs, &fp->objective_centers));
    DATAMUNGE_TRY(fcm_update(data.rows, n, centers, c, d, u, m, w, s->dist, capture ? fp->distances : NULL,
                             &run->max_change));
    run->result.iterations = iter + 1;
    if (capture) {
      if (c && d) memcpy(fp->centers, centers, c * d * sizeof(double));
      memcpy(fp->membership, u, n * c * sizeof(double));
      fp->max_change = run->max_change;
      DATAMUNGE_TRY(fcm_objective(data.rows, n, fcm_view(centers, c, d, s->ptrs), c, d, fcm_view(u, n, c, s->ptrs2), m,
                                  &w->diagnostic_objective_pairs, &fp->objective_membership));
      previous = fp->objective_membership;
    }
    if (run->max_change < tol) {
      run->stopped_by_tolerance = true;
      break;
    }
  }
  return fcm_objective(data.rows, n, fcm_view(centers, c, d, s->ptrs), c, d, fcm_view(u, n, c, s->ptrs2), m,
                       &w->final_objective_pairs, &run->result.objective);
}

static datamunge_status fcm_run(fcm_rows data, size_t c, double m, size_t t, double tol, uint64_t seed, bool capture,
                                size_t cap, const fcm_rows* supplied, datamunge_algorithms_FuzzyCMeansTrace* result) {
  const size_t n = data.count;
  size_t d = 0;
  DATAMUNGE_TRY(fcm_width(data, &d));
  if (supplied) DATAMUNGE_TRY(fcm_membership_shape(*supplied, n, c));
  DATAMUNGE_TRY(fcm_values(data));
  if (supplied) DATAMUNGE_TRY(fcm_simplex(*supplied));
  DATAMUNGE_TRY(fcm_parameters(m, tol));
  if (!c || c > n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM needs 0<c<=n");
  DATAMUNGE_TRY(fcm_work_bounds(n, d, c, t, capture));
  if (capture) {
    size_t count = 0;
    DATAMUNGE_TRY(datamunge_algorithms_fuzzy_c_means_trace_entries(n, d, c, t, &count));
    if (cap && count > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "FCM trace admission quota");
  }
  if (n > SIZE_MAX / sizeof(double) / c || (d && c > SIZE_MAX / sizeof(double) / d)) return fcm_oom();

  datamunge_algorithms_FuzzyCMeansTrace out;
  memset(&out, 0, sizeof out);
  datamunge_algorithms_FuzzyCMeansResult* r = &out.run.result;
  fcm_work* w = &out.run.work;
  r->n = n;
  r->c = c;
  r->d = d;
  r->membership = (double*)datamunge_calloc(n * c, sizeof(double));
  r->centers = (double*)datamunge_calloc((c * d) != 0 ? c * d : 1, sizeof(double));
  fcm_scratch s;
  s.ptrs = (const double**)datamunge_alloc(n * sizeof(double*));
  s.ptrs2 = (const double**)datamunge_alloc(n * sizeof(double*));
  s.num = (double*)datamunge_alloc((d ? d : 1) * sizeof(double));
  s.dist = (double*)datamunge_alloc(c * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  size_t frame_cap = 0;
  if (!r->membership || !r->centers || !s.ptrs || !s.ptrs2 || !s.num || !s.dist) {
    st = fcm_oom();
    goto done;
  }
  double* u = r->membership;
  if (supplied) {
    for (size_t i = 0; i < n; ++i) memcpy(u + i * c, supplied->rows[i], c * sizeof(double));
  } else {
    datamunge_random_MersenneTwister64* engine =
        (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
    if (!engine) {
      st = fcm_oom();
      goto done;
    }
    datamunge_random_MersenneTwister64_seed(engine, seed);
    datamunge_random_Source source = datamunge_random_source(fcm_mt_next, engine);
    for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
      double sum = 0;
      for (size_t j = 0; j < c; ++j) {
        st = datamunge_random_uniform(&source, .1, 1.0, &u[i * c + j]);
        if (st != DATAMUNGE_OK) break;
        sum += u[i * c + j];
        ++w->initial_draws;
      }
      for (size_t j = 0; j < c; ++j) u[i * c + j] /= sum;
    }
    datamunge_free(engine);
    if (st != DATAMUNGE_OK) goto done;
  }
  if (capture) {
    out.data = (double*)datamunge_alloc(((n * d) != 0 ? n * d : 1) * sizeof(double));
    out.initial_membership = (double*)datamunge_alloc(n * c * sizeof(double));
    out.initial_centers = (double*)datamunge_calloc((c * d) != 0 ? c * d : 1, sizeof(double));
    if (!out.data || !out.initial_membership || !out.initial_centers) {
      st = fcm_oom();
      goto done;
    }
    for (size_t i = 0; i < n; ++i)
      if (d) memcpy(out.data + i * d, data.rows[i], d * sizeof(double));
    memcpy(out.initial_membership, u, n * c * sizeof(double));
  }
  st = fcm_iterate(data, n, d, c, m, t, tol, capture, u, r->centers, &out, &frame_cap, &s);
done:
  datamunge_free((void*)s.ptrs);
  datamunge_free((void*)s.ptrs2);
  datamunge_free(s.num);
  datamunge_free(s.dist);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_FuzzyCMeansTrace_free(&out);
    return st;
  }
  *result = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fuzzy_c_means_work(fcm_rows data, size_t c, double m, size_t t, double tol,
                                                         uint64_t seed, datamunge_algorithms_FuzzyCMeansRun* out) {
  datamunge_algorithms_FuzzyCMeansTrace trace;
  DATAMUNGE_TRY(fcm_run(data, c, m, t, tol, seed, false, 0, NULL, &trace));
  *out = trace.run;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fuzzy_c_means_trace(fcm_rows data, size_t c, double m, size_t t, double tol,
                                                          uint64_t seed, size_t cap,
                                                          datamunge_algorithms_FuzzyCMeansTrace* out) {
  return fcm_run(data, c, m, t, tol, seed, true, cap, NULL, out);
}

datamunge_status datamunge_algorithms_fuzzy_c_means_trace_from(fcm_rows data, fcm_rows u, double m, size_t t,
                                                               double tol, size_t cap,
                                                               datamunge_algorithms_FuzzyCMeansTrace* out) {
  return fcm_run(data, u.count ? u.widths[0] : 0, m, t, tol, 0, true, cap, &u, out);
}

datamunge_status datamunge_algorithms_fuzzy_c_means_membership(fcm_rows data, fcm_rows centers, double m,
                                                               double** membership, size_t* rows, size_t* cols) {
  size_t d = 0;
  DATAMUNGE_TRY(fcm_query_shape(data, centers, &d));
  DATAMUNGE_TRY(fcm_values(data));
  DATAMUNGE_TRY(fcm_values(centers));
  DATAMUNGE_TRY(fcm_parameters(m, 0));
  const size_t n = data.count, c = centers.count;
  DATAMUNGE_TRY(fcm_work_bounds(n, centers.widths[0], c, 1, false));
  if (d && c > SIZE_MAX / sizeof(double) / d) return fcm_oom();
  double* u = n ? (double*)datamunge_calloc(n * c, sizeof(double)) : NULL;
  double* flat = (double*)datamunge_alloc(((c * d) != 0 ? c * d : 1) * sizeof(double));
  double* dist = (double*)datamunge_alloc(c * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if ((n && !u) || !flat || !dist) st = fcm_oom();
  else {
    for (size_t j = 0; j < c; ++j)
      if (d) memcpy(flat + j * d, centers.rows[j], d * sizeof(double));
    fcm_work w;
    memset(&w, 0, sizeof w);
    double max_change = 0;
    st = fcm_update(data.rows, n, flat, c, d, u, m, &w, dist, NULL, &max_change);
  }
  datamunge_free(flat);
  datamunge_free(dist);
  if (st != DATAMUNGE_OK) {
    datamunge_free(u);
    return st;
  }
  *membership = u;
  *rows = n;
  *cols = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_fuzzy_c_means_objective(fcm_rows data, fcm_rows centers, fcm_rows u, double m,
                                                              double* out) {
  size_t d = 0, x = 0, pairs = 0;
  DATAMUNGE_TRY(fcm_query_shape(data, centers, &d));
  DATAMUNGE_TRY(fcm_membership_shape(u, data.count, centers.count));
  DATAMUNGE_TRY(fcm_values(data));
  DATAMUNGE_TRY(fcm_values(centers));
  DATAMUNGE_TRY(fcm_simplex(u));
  DATAMUNGE_TRY(fcm_parameters(m, 0));
  DATAMUNGE_TRY(fcm_mul(data.count, centers.count, &x));
  return fcm_objective(data.rows, data.count, centers.rows, centers.count, d, u.rows, m, &pairs, out);
}

datamunge_status datamunge_algorithms_fuzzy_c_means_partition(fcm_rows u,
                                                              datamunge_algorithms_FuzzyCMeansPartition* out) {
  size_t c = 0;
  DATAMUNGE_TRY(fcm_width(u, &c));
  if (!u.count || !c) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "FCM partition needs nonempty simplex rows");
  DATAMUNGE_TRY(fcm_simplex(u));
  datamunge_algorithms_FuzzyCMeansPartition p = {0.0, 0.0};
  for (size_t i = 0; i < u.count; ++i)
    for (size_t j = 0; j < c; ++j) {
      const double x = u.rows[i][j];
      p.coefficient += x * x;
      if (x > 0) p.entropy_nats -= x * log(x);
    }
  p.coefficient /= (double)u.count;
  p.entropy_nats /= (double)u.count;
  *out = p;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_fuzzy_c_means_example_data(double* out) {
  datamunge_random_MersenneTwister64* engine = (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!engine) {
    for (int i = 0; i < DATAMUNGE_ALGORITHMS_FUZZY_C_MEANS_EXAMPLE_POINTS; ++i) out[i] = 0.0;
    return;
  }
  datamunge_random_MersenneTwister64_seed(engine, 21);
  /* Two sources over one engine: separate normal caches, like two std::normal_distribution objects. */
  datamunge_random_Source g0 = datamunge_random_source(fcm_mt_next, engine);
  datamunge_random_Source g1 = datamunge_random_source(fcm_mt_next, engine);
  for (int i = 0; i < 80; ++i) (void)datamunge_random_normal_scaled(&g0, 0, 2.2, &out[i]);
  for (int i = 0; i < 80; ++i) (void)datamunge_random_normal_scaled(&g1, 10, 2.2, &out[80 + i]);
  datamunge_free(engine);
}
