/** @file hits.c
 *  @brief HITS producing kernel with optional histories (hits.h). */
#include <datamunge/algorithms/hits.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/* libstdc++ vector max_size() bounds of the C++ API. */
#define DOUBLES_MAX ((size_t)PTRDIFF_MAX / sizeof(double))
#define STEPS_MAX ((size_t)PTRDIFF_MAX / 128)

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HITS count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status admit(size_t value, size_t cap) {
  if (cap && value > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HITS policy limit");
  return DATAMUNGE_OK;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "HITS: out of memory"); }

static datamunge_status normalize(double* values, size_t n, datamunge_algorithms_HitsWork* work, double* out) {
  double norm = 0;
  size_t i;
  for (i = 0; i < n; ++i) norm += values[i] * values[i];
  DATAMUNGE_TRY(add(work->norm_values, n, &work->norm_values));
  norm = sqrt(norm);
  if (!isfinite(norm)) return datamunge_error(DATAMUNGE_OVERFLOW, "HITS nonfinite norm");
  if (norm > 0) {
    for (i = 0; i < n; ++i) values[i] /= norm;
    DATAMUNGE_TRY(add(work->divisions, n, &work->divisions));
  }
  *out = norm;
  return DATAMUNGE_OK;
}

static double* alloc_doubles(size_t n) { return (double*)datamunge_alloc(n ? n * sizeof(double) : 1); }

static datamunge_status execute(size_t n, const size_t* edges, size_t m, double tolerance, size_t limit,
                                datamunge_algorithms_HitsOptions options, datamunge_algorithms_HitsRun* run,
                                datamunge_algorithms_HitsTrace* trace) {
  size_t e, k, i, step_units = 0, step_cap = 0;
  double *a = NULL, *h = NULL, init;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_HitsWork* w = &run->work;
  for (e = 0; e < m; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HITS endpoint");
  if (!isfinite(tolerance) || tolerance <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "HITS tolerance");
  DATAMUNGE_TRY(admit(n, options.max_vertices));
  DATAMUNGE_TRY(admit(m, options.max_edges));
  if (n > DOUBLES_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "HITS vector size");
  if (trace) {
    size_t initial = 0, twice = 0;
    DATAMUNGE_TRY(add(n, n, &initial));
    DATAMUNGE_TRY(admit(initial, options.max_trace_entries));
    if (limit) {
      DATAMUNGE_TRY(add(initial, initial, &twice));
      DATAMUNGE_TRY(add(1, twice, &step_units));
    }
    trace->captured_entries = initial;
  }
  run->stop = DATAMUNGE_ALGORITHMS_HITS_STOP_ITERATION_LIMIT;
  run->n = n;
  run->hubs = alloc_doubles(n);
  run->authorities = alloc_doubles(n);
  a = alloc_doubles(n);
  h = alloc_doubles(n);
  if (!run->hubs || !run->authorities || !a || !h) {
    st = nomem();
    goto done;
  }
  init = n ? 1 / sqrt((double)n) : 0;
  for (i = 0; i < n; ++i) run->hubs[i] = run->authorities[i] = init;
  if (trace) {
    trace->initial_hubs = alloc_doubles(n);
    trace->initial_authorities = alloc_doubles(n);
    if (!trace->initial_hubs || !trace->initial_authorities) {
      st = nomem();
      goto done;
    }
    for (i = 0; i < n; ++i) trace->initial_hubs[i] = trace->initial_authorities[i] = init;
  }
  for (k = 0; k < limit; ++k) {
    double an = 0, hn = 0, error = 0, *tmp;
    double* sv = NULL;
    if (trace) {
      size_t required = 0;
      if ((st = add(trace->captured_entries, step_units, &required)) != DATAMUNGE_OK) goto done;
      if ((st = admit(required, options.max_trace_entries)) != DATAMUNGE_OK) goto done;
      if (trace->step_count == STEPS_MAX) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "HITS history size");
        goto done;
      }
      trace->captured_entries = required;
      if (trace->step_count == step_cap) {
        size_t nc = step_cap ? 2 * step_cap : 16;
        datamunge_algorithms_HitsStep* s;
        double* v;
        if (nc > SIZE_MAX / sizeof(*s) || (n && nc > SIZE_MAX / sizeof(double) / 4 / n)) {
          st = nomem();
          goto done;
        }
        s = (datamunge_algorithms_HitsStep*)datamunge_realloc(trace->steps, nc * sizeof(*s));
        if (!s) {
          st = nomem();
          goto done;
        }
        trace->steps = s;
        v = (double*)datamunge_realloc(trace->step_values, n ? nc * 4 * n * sizeof(double) : 1);
        if (!v) {
          st = nomem();
          goto done;
        }
        trace->step_values = v;
        step_cap = nc;
      }
      sv = trace->step_values + trace->step_count * 4 * n;
    }
    for (i = 0; i < n; ++i) a[i] = h[i] = 0;
    for (e = 0; e < m; ++e) a[edges[2 * e + 1]] += run->hubs[edges[2 * e]];
    if ((st = add(w->authority_edges, m, &w->authority_edges)) != DATAMUNGE_OK) goto done;
    if (sv && n) memcpy(sv, a, n * sizeof(double));
    if ((st = normalize(a, n, w, &an)) != DATAMUNGE_OK) goto done;
    if (sv && n) memcpy(sv + n, a, n * sizeof(double));
    for (e = 0; e < m; ++e) h[edges[2 * e]] += a[edges[2 * e + 1]];
    if ((st = add(w->hub_edges, m, &w->hub_edges)) != DATAMUNGE_OK) goto done;
    if (sv && n) memcpy(sv + 2 * n, h, n * sizeof(double));
    if ((st = normalize(h, n, w, &hn)) != DATAMUNGE_OK) goto done;
    for (i = 0; i < n; ++i) {
      const double da = fabs(a[i] - run->authorities[i]), dh = fabs(h[i] - run->hubs[i]);
      const double inner = da < dh ? dh : da;
      error = error < inner ? inner : error;
    }
    if ((st = add(w->change_vertices, n, &w->change_vertices)) != DATAMUNGE_OK) goto done;
    tmp = run->authorities;
    run->authorities = a;
    a = tmp;
    tmp = run->hubs;
    run->hubs = h;
    h = tmp;
    run->iterations = k + 1;
    run->last_change = error;
    run->has_step = 1;
    if (trace) {
      datamunge_algorithms_HitsStep* s = &trace->steps[trace->step_count++];
      s->iteration = k + 1;
      if (n) memcpy(sv + 3 * n, run->hubs, n * sizeof(double));
      s->authority_norm = an;
      s->hub_norm = hn;
      s->change = error;
    }
    if (error < tolerance) {
      run->stop = DATAMUNGE_ALGORITHMS_HITS_STOP_TOLERANCE;
      break;
    }
  }
done:
  datamunge_free(a);
  datamunge_free(h);
  return st;
}

datamunge_status datamunge_algorithms_hits_run(size_t n, const size_t* edges, size_t edge_count, double tolerance,
                                               size_t max_iterations, datamunge_algorithms_HitsOptions options,
                                               datamunge_algorithms_HitsRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(n, edges, edge_count, tolerance, max_iterations, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HitsRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_hits_trace(size_t n, const size_t* edges, size_t edge_count, double tolerance,
                                                 size_t max_iterations, datamunge_algorithms_HitsOptions options,
                                                 datamunge_algorithms_HitsTrace* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(n, edges, edge_count, tolerance, max_iterations, options, &out->run, out);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HitsTrace_free(out);
  return st;
}

void datamunge_algorithms_HitsRun_free(datamunge_algorithms_HitsRun* run) {
  if (!run) return;
  datamunge_free(run->hubs);
  datamunge_free(run->authorities);
  memset(run, 0, sizeof(*run));
  run->stop = DATAMUNGE_ALGORITHMS_HITS_STOP_ITERATION_LIMIT;
}

void datamunge_algorithms_HitsTrace_free(datamunge_algorithms_HitsTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HitsRun_free(&trace->run);
  datamunge_free(trace->initial_hubs);
  datamunge_free(trace->initial_authorities);
  datamunge_free(trace->steps);
  datamunge_free(trace->step_values);
  memset(trace, 0, sizeof(*trace));
}
