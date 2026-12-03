/** @file clarke_wright.c
 *  @brief Clarke-Wright parallel savings with checked long double arithmetic and decision records. */
#include <datamunge/algorithms/clarke_wright.h>
#include <datamunge/base/alloc.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef long double Real;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "clarke_wright: out of memory"); }

static datamunge_status checked(Real value, Real* out) {
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "clarke_wright: nonfinite arithmetic");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status count(size_t* value, size_t amount) {
  if (amount > SIZE_MAX - *value) return datamunge_error(DATAMUNGE_OVERFLOW, "clarke_wright: counter overflow");
  *value += amount;
  return DATAMUNGE_OK;
}

static datamunge_status product(size_t a, size_t b, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "clarke_wright: logical work overflow");
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status pairs(size_t m, size_t* out) {
  if (m < 2) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  size_t a = m, b = m - 1;
  if (a % 2 == 0) a /= 2;
  else b /= 2;
  return product(a, b, out);
}

static datamunge_status validate(const double* xy, size_t n, const double* demand, size_t demand_count, double capacity,
                                 size_t depot, size_t* visits) {
  if (n != demand_count || depot >= n || !isfinite(capacity) || capacity <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clarke_wright: invalid shape, depot or capacity");
  *visits = 0;
  for (size_t i = 0; i < n; ++i) {
    if (!isfinite(xy[2 * i]) || !isfinite(xy[2 * i + 1]) || !isfinite(demand[i]) || demand[i] < 0 ||
        (i != depot && demand[i] > capacity))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "clarke_wright: invalid coordinate or demand");
    DATAMUNGE_TRY(count(visits, 1));
  }
  return DATAMUNGE_OK;
}

static datamunge_status distance(const double* xy, size_t a, size_t b, size_t* evaluations, Real* out) {
  DATAMUNGE_TRY(count(evaluations, 1));
  Real dx = 0, dy = 0;
  DATAMUNGE_TRY(checked((Real)xy[2 * a] - xy[2 * b], &dx));
  DATAMUNGE_TRY(checked((Real)xy[2 * a + 1] - xy[2 * b + 1], &dy));
  return checked(hypotl(dx, dy), out);
}

typedef struct Saving {
  size_t i, j;
  Real value;
} Saving;

typedef struct Route {
  size_t* v;
  size_t n, cap;
} Route;

static int route_reserve(Route* r, size_t need) {
  if (need <= r->cap) return 1;
  size_t c = r->cap ? r->cap * 2 : 4;
  if (c < need) c = need;
  void* p = datamunge_realloc(r->v, c * sizeof(size_t));
  if (!p) return 0;
  r->v = (size_t*)p;
  r->cap = c;
  return 1;
}

static void reverse(Route* r) {
  for (size_t a = 0, b = r->n; a + 1 < b; ++a, --b) {
    const size_t t = r->v[a];
    r->v[a] = r->v[b - 1];
    r->v[b - 1] = t;
  }
}

/* a strictly before b: larger saving first, then (i, j) ascending. */
static bool earlier(const Saving* a, const Saving* b, size_t* comparisons) {
  ++*comparisons;
  if (a->value != b->value) return a->value > b->value;
  return a->i != b->i ? a->i < b->i : a->j < b->j;
}

/* Stable top-down merge sort; the order is total, so the result is unique. */
static void merge_sort(Saving* s, Saving* tmp, size_t n, size_t* comparisons) {
  if (n < 2) return;
  const size_t h = n / 2;
  merge_sort(s, tmp, h, comparisons);
  merge_sort(s + h, tmp, n - h, comparisons);
  size_t a = 0, b = h, k = 0;
  while (a < h && b < n) tmp[k++] = earlier(&s[b], &s[a], comparisons) ? s[b++] : s[a++];
  while (a < h) tmp[k++] = s[a++];
  while (b < n) tmp[k++] = s[b++];
  memcpy(s, tmp, n * sizeof *s);
}

void datamunge_algorithms_VehicleRoutes_free(datamunge_algorithms_VehicleRoutes* routes) {
  if (!routes) return;
  datamunge_free(routes->vertices);
  datamunge_free(routes->offsets);
  memset(routes, 0, sizeof *routes);
}

void datamunge_algorithms_ClarkeWrightTrace_free(datamunge_algorithms_ClarkeWrightTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_VehicleRoutes_free(&trace->result);
  for (size_t i = 0; i < trace->step_count; ++i) datamunge_free(trace->steps[i].merged_customers);
  datamunge_free(trace->steps);
  datamunge_free(trace->route_loads);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_VehicleRouteEvaluation_free(datamunge_algorithms_VehicleRouteEvaluation* evaluation) {
  if (!evaluation) return;
  datamunge_free(evaluation->route_loads);
  memset(evaluation, 0, sizeof *evaluation);
}

#define FAIL(expr)                               \
  do {                                           \
    if ((status = (expr)) != DATAMUNGE_OK) goto fail; \
  } while (0)
#define OOM(cond)              \
  do {                         \
    if (cond) {                \
      status = no_memory();    \
      goto fail;               \
    }                          \
  } while (0)

static datamunge_status run(const double* xy, size_t n, const double* demand, size_t demand_count, double capacity,
                            size_t depot, datamunge_algorithms_ClarkeWrightOptions options, bool record,
                            datamunge_algorithms_ClarkeWrightTrace* out) {
  memset(out, 0, sizeof *out);
  size_t validated = 0, candidate_count = 0, endpoint_count = 0;
  DATAMUNGE_TRY(validate(xy, n, demand, demand_count, capacity, depot, &validated));
  const size_t m = n - 1;
  DATAMUNGE_TRY(pairs(m, &candidate_count));
  DATAMUNGE_TRY(product(candidate_count, m, &endpoint_count));
  if ((options.max_savings_pairs && candidate_count > options.max_savings_pairs) ||
      (options.max_endpoint_visits && endpoint_count > options.max_endpoint_visits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "clarke_wright: complete work cap exceeded");
  if (record && options.max_decisions && candidate_count > options.max_decisions)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "clarke_wright: complete record cap exceeded");
  out->work.validated_points = validated;
  datamunge_status status = DATAMUNGE_OK;
  datamunge_algorithms_ClarkeWrightWork* work = &out->work;
  Route* routes = (Route*)datamunge_calloc(m ? m : 1, sizeof(Route));
  Real* loads = (Real*)datamunge_alloc((m ? m : 1) * sizeof(Real));
  Real* radial = (Real*)datamunge_calloc(n, sizeof(Real));
  Saving* savings = NULL;
  Saving* tmp = NULL;
  OOM(!routes || !loads || !radial);
  if (candidate_count > SIZE_MAX / sizeof(Saving)) OOM(1);
  savings = (Saving*)datamunge_alloc(candidate_count ? candidate_count * sizeof(Saving) : 1);
  tmp = (Saving*)datamunge_alloc(candidate_count ? candidate_count * sizeof(Saving) : 1);
  OOM(!savings || !tmp);
  size_t slots = 0;
  for (size_t i = 0; i < n; ++i)
    if (i != depot) {
      OOM(!route_reserve(&routes[slots], 1));
      routes[slots].v[routes[slots].n++] = i;
      loads[slots] = demand[i];
      ++slots;
      FAIL(distance(xy, depot, i, &work->distance_evaluations, &radial[i]));
      Real twice = 0;
      FAIL(checked(2 * radial[i], &twice));
      FAIL(checked(out->initial_star_distance + twice, &out->initial_star_distance));
    }
  size_t saving_count = 0;
  for (size_t i = 0; i < n; ++i)
    if (i != depot)
      for (size_t j = i + 1; j < n; ++j)
        if (j != depot) {
          Real sum = 0, d = 0, value = 0;
          FAIL(checked(radial[i] + radial[j], &sum));
          FAIL(distance(xy, i, j, &work->distance_evaluations, &d));
          FAIL(checked(sum - d, &value));
          savings[saving_count].i = i;
          savings[saving_count].j = j;
          savings[saving_count].value = value;
          ++saving_count;
          FAIL(count(&work->savings_pairs, 1));
        }
  merge_sort(savings, tmp, saving_count, &work->sort_comparisons);
  if (record) {
    out->steps = (datamunge_algorithms_ClarkeWrightStep*)datamunge_calloc(saving_count ? saving_count : 1, sizeof *out->steps);
    OOM(!out->steps);
  }
  for (size_t k = 0; k < saving_count; ++k) {
    const Saving candidate = savings[k];
    FAIL(count(&work->decisions, 1));
    datamunge_algorithms_ClarkeWrightStep step;
    memset(&step, 0, sizeof step);
    step.i = candidate.i;
    step.j = candidate.j;
    step.saving = candidate.value;
    step.decision = DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_MISSING_ENDPOINT;
    for (size_t slot = 0; slot < m; ++slot) {
      FAIL(count(&work->endpoint_slot_visits, 1));
      const Route* r = &routes[slot];
      if (!r->n) continue;
      if (r->v[0] == candidate.i || r->v[r->n - 1] == candidate.i) {
        step.has_route_i = true;
        step.route_i = slot;
      }
      if (r->v[0] == candidate.j || r->v[r->n - 1] == candidate.j) {
        step.has_route_j = true;
        step.route_j = slot;
      }
    }
    if (step.has_route_i) step.load_i = loads[step.route_i];
    if (step.has_route_j) step.load_j = loads[step.route_j];
    if (!step.has_route_i || !step.has_route_j) {
      step.decision = DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_MISSING_ENDPOINT;
    } else if (step.route_i == step.route_j) {
      step.decision = DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_SAME_ROUTE;
    } else {
      Real joined = 0;
      FAIL(checked(step.load_i + step.load_j, &joined));
      if (joined > (Real)capacity) {
        step.decision = DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_CAPACITY_EXCEEDED;
      } else {
        Route* a = &routes[step.route_i];
        Route* b = &routes[step.route_j];
        step.decision = DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_MERGED;
        if (a->v[0] == candidate.i) {
          reverse(a);
          step.reversed_i = true;
          FAIL(count(&work->route_reversals, 1));
        }
        if (b->v[b->n - 1] == candidate.j) {
          reverse(b);
          step.reversed_j = true;
          FAIL(count(&work->route_reversals, 1));
        }
        FAIL(count(&work->appended_customers, b->n));
        OOM(!route_reserve(a, a->n + b->n));
        memcpy(a->v + a->n, b->v, b->n * sizeof(size_t));
        a->n += b->n;
        FAIL(checked(loads[step.route_i] + loads[step.route_j], &loads[step.route_i]));
        b->n = 0;
        FAIL(count(&work->merges, 1));
        FAIL(checked(out->accepted_savings + candidate.value, &out->accepted_savings));
        if (record) {
          step.merged_customers = (size_t*)datamunge_alloc(a->n * sizeof(size_t));
          OOM(!step.merged_customers);
          memcpy(step.merged_customers, a->v, a->n * sizeof(size_t));
          step.merged_count = a->n;
        }
      }
    }
    if (record) out->steps[out->step_count++] = step;
  }
  /* Final depot-closed routes. */
  size_t live = 0, total = 0;
  for (size_t slot = 0; slot < m; ++slot)
    if (routes[slot].n) {
      ++live;
      total += routes[slot].n + 2;
    }
  datamunge_algorithms_VehicleRoutes* result = &out->result;
  result->offsets = (size_t*)datamunge_alloc((live + 1) * sizeof(size_t));
  result->vertices = (size_t*)datamunge_alloc((total ? total : 1) * sizeof(size_t));
  OOM(!result->offsets || !result->vertices);
  if (record) {
    out->route_loads = (Real*)datamunge_alloc((live ? live : 1) * sizeof(Real));
    OOM(!out->route_loads);
  }
  result->offsets[0] = 0;
  for (size_t slot = 0; slot < m; ++slot)
    if (routes[slot].n) {
      size_t* route = result->vertices + result->offsets[result->route_count];
      const size_t len = routes[slot].n + 2;
      route[0] = depot;
      memcpy(route + 1, routes[slot].v, routes[slot].n * sizeof(size_t));
      route[len - 1] = depot;
      for (size_t i = 1; i < len; ++i) {
        Real d = 0;
        FAIL(distance(xy, route[i - 1], route[i], &work->distance_evaluations, &d));
        FAIL(checked(out->measured_distance + d, &out->measured_distance));
        FAIL(count(&work->output_edges, 1));
      }
      if (record) out->route_loads[result->route_count] = loads[slot];
      result->offsets[result->route_count + 1] = result->offsets[result->route_count] + len;
      ++result->route_count;
    }
  {
    Real net = 0;
    FAIL(checked(out->initial_star_distance - out->accepted_savings, &net));
    FAIL(checked(out->measured_distance - net, &out->accounting_residual));
  }
  if (out->measured_distance > (Real)DBL_MAX) {
    status = datamunge_error(DATAMUNGE_OVERFLOW, "clarke_wright: final distance exceeds double range");
    goto fail;
  }
  result->total_distance = (double)out->measured_distance;
  goto done;
fail:
  datamunge_algorithms_ClarkeWrightTrace_free(out);
done:
  if (routes)
    for (size_t slot = 0; slot < m; ++slot) datamunge_free(routes[slot].v);
  datamunge_free(routes);
  datamunge_free(loads);
  datamunge_free(radial);
  datamunge_free(savings);
  datamunge_free(tmp);
  return status;
}

datamunge_status datamunge_algorithms_clarke_wright_savings(const double* xy, size_t point_count, const double* demand,
                                                            size_t demand_count, double capacity, size_t depot,
                                                            datamunge_algorithms_ClarkeWrightOptions options,
                                                            datamunge_algorithms_VehicleRoutes* out) {
  datamunge_algorithms_ClarkeWrightTrace trace;
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(run(xy, point_count, demand, demand_count, capacity, depot, options, false, &trace));
  *out = trace.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_clarke_wright_trace(const double* xy, size_t point_count, const double* demand,
                                                          size_t demand_count, double capacity, size_t depot,
                                                          datamunge_algorithms_ClarkeWrightOptions options,
                                                          datamunge_algorithms_ClarkeWrightTrace* out) {
  return run(xy, point_count, demand, demand_count, capacity, depot, options, true, out);
}

datamunge_status datamunge_algorithms_evaluate_vehicle_routes(const double* xy, size_t point_count, const double* demand,
                                                              size_t demand_count, double capacity,
                                                              const size_t* route_vertices, const size_t* route_offsets,
                                                              size_t route_count, size_t depot,
                                                              datamunge_algorithms_VehicleRouteEvaluation* out) {
  memset(out, 0, sizeof *out);
  size_t visits = 0;
  DATAMUNGE_TRY(validate(xy, point_count, demand, demand_count, capacity, depot, &visits));
  for (size_t r = 0; r < route_count; ++r)
    for (size_t k = route_offsets[r]; k < route_offsets[r + 1]; ++k)
      if (route_vertices[k] >= point_count)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "vehicle routes: invalid vertex");
  datamunge_status status = DATAMUNGE_OK;
  size_t* seen = (size_t*)datamunge_calloc(point_count, sizeof(size_t));
  out->route_loads = (Real*)datamunge_alloc((route_count ? route_count : 1) * sizeof(Real));
  size_t evaluations = 0;
  OOM(!seen || !out->route_loads);
  for (size_t r = 0; r < route_count; ++r) {
    const size_t* route = route_vertices + route_offsets[r];
    const size_t len = route_offsets[r + 1] - route_offsets[r];
    if (len < 3 || route[0] != depot || route[len - 1] != depot) FAIL(count(&out->malformed_routes, 1));
    Real load = 0;
    for (size_t i = 0; i < len; ++i) {
      const size_t v = route[i];
      if (v == depot) {
        if (i > 0 && i + 1 < len) FAIL(count(&out->interior_depot_visits, 1));
      } else {
        if (seen[v]) FAIL(count(&out->repeated_visits, 1));
        FAIL(count(&seen[v], 1));
        FAIL(checked(load + demand[v], &load));
      }
      if (i) {
        Real d = 0;
        FAIL(distance(xy, route[i - 1], v, &evaluations, &d));
        FAIL(checked(out->total_distance + d, &out->total_distance));
      }
    }
    out->route_loads[out->route_count++] = load;
    if (load > capacity) FAIL(count(&out->overloaded_routes, 1));
  }
  for (size_t v = 0; v < point_count; ++v)
    if (v != depot && !seen[v]) FAIL(count(&out->missing_customers, 1));
  out->feasible = !out->malformed_routes && !out->interior_depot_visits && !out->missing_customers &&
                  !out->repeated_visits && !out->overloaded_routes;
  datamunge_free(seen);
  return DATAMUNGE_OK;
fail:
  datamunge_free(seen);
  datamunge_algorithms_VehicleRouteEvaluation_free(out);
  return status;
}
