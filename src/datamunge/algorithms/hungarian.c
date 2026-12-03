/** @file hungarian.c
 *  @brief Square primal-dual assignment kernel with optional capture (hungarian.h). */
#include <datamunge/algorithms/hungarian.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

#define FIN(dst, expr)                                                                          \
  do {                                                                                          \
    (dst) = (expr);                                                                             \
    if (!isfinite(dst)) {                                                                       \
      st = datamunge_error(DATAMUNGE_OVERFLOW, "Hungarian nonfinite producing arithmetic");     \
      goto done;                                                                                \
    }                                                                                           \
  } while (0)

#define INC(x)                                                                \
  do {                                                                        \
    if ((x) == SIZE_MAX) {                                                    \
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hungarian work count");   \
      goto done;                                                              \
    }                                                                         \
    ++(x);                                                                    \
  } while (0)

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Hungarian: out of memory"); }

static datamunge_status validate(const double* const* rows, const size_t* sizes, size_t n,
                                 datamunge_algorithms_AssignmentOptions o) {
  size_t r, c;
  if (!n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hungarian: nonempty cost matrix required");
  if (n == SIZE_MAX || n > SIZE_MAX / n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hungarian dimensions");
  if (o.max_input_cells && n * n > o.max_input_cells)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hungarian complete input cap");
  for (r = 0; r < n; ++r) {
    if (sizes[r] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hungarian: square cost matrix required");
    for (c = 0; c < n; ++c)
      if (!isfinite(rows[r][c])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hungarian: finite costs required");
  }
  return DATAMUNGE_OK;
}

typedef struct capture {
  datamunge_algorithms_AssignmentTrace* t;
  size_t units, quota, cap;
} capture;

static datamunge_status admit(capture* c, size_t n) {
  size_t next;
  if (!c) return DATAMUNGE_OK;
  if (n > (SIZE_MAX - 1) / 4) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hungarian event dimensions");
  next = 1 + 4 * n;
  if (c->units > SIZE_MAX - next || (c->quota && next > c->quota - c->units))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hungarian complete history cap");
  c->units += next;
  return DATAMUNGE_OK;
}

static void* grow(void* p, size_t count, size_t elem) {
  if (count > SIZE_MAX / elem) return NULL;
  return datamunge_realloc(p, count * elem);
}

static datamunge_status record(capture* c, size_t n, datamunge_algorithms_AssignmentEventKind kind, size_t introduced,
                               size_t expanded, size_t column, double delta, const double* u, const double* v,
                               const size_t* p, const unsigned char* used) {
  datamunge_algorithms_AssignmentTrace* t;
  datamunge_algorithms_AssignmentEvent* e;
  size_t k, j;
  if (!c) return DATAMUNGE_OK;
  t = c->t;
  if (t->event_count == c->cap) {
    size_t nc = c->cap ? 2 * c->cap : 16;
    void* q;
    if (nc > SIZE_MAX / n) return nomem();
    if (!(q = grow(t->events, nc, sizeof(*t->events)))) return nomem();
    t->events = (datamunge_algorithms_AssignmentEvent*)q;
    if (!(q = grow(t->event_row_potentials, nc * n, sizeof(double)))) return nomem();
    t->event_row_potentials = (double*)q;
    if (!(q = grow(t->event_column_potentials, nc * n, sizeof(double)))) return nomem();
    t->event_column_potentials = (double*)q;
    if (!(q = grow(t->event_column_to_row, nc * n, sizeof(size_t)))) return nomem();
    t->event_column_to_row = (size_t*)q;
    if (!(q = grow(t->event_reached_columns, nc * n, 1))) return nomem();
    t->event_reached_columns = (unsigned char*)q;
    c->cap = nc;
  }
  k = t->event_count;
  e = &t->events[k];
  e->kind = kind;
  e->introduced_row = introduced - 1;
  e->expanded_row = expanded - 1;
  e->next_column = column - 1;
  e->delta = delta;
  memcpy(t->event_row_potentials + k * n, u + 1, n * sizeof(double));
  memcpy(t->event_column_potentials + k * n, v + 1, n * sizeof(double));
  memcpy(t->event_reached_columns + k * n, used + 1, n);
  for (j = 1; j <= n; ++j) t->event_column_to_row[k * n + j - 1] = p[j] ? p[j] - 1 : DATAMUNGE_ALGORITHMS_ASSIGNMENT_UNMATCHED;
  ++t->event_count;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const double* const* cost, size_t n, datamunge_algorithms_AssignmentRun* out,
                                capture* c) {
  double *u = NULL, *v = NULL, *minv = NULL;
  size_t *p = NULL, *way = NULL, i, j;
  unsigned char* used = NULL;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_AssignmentWork* w = &out->work;
  u = (double*)datamunge_calloc(n + 1, sizeof(double));
  v = (double*)datamunge_calloc(n + 1, sizeof(double));
  minv = (double*)datamunge_alloc((n + 1) * sizeof(double));
  p = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  way = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  used = (unsigned char*)datamunge_alloc(n + 1);
  out->assignment = (size_t*)datamunge_calloc(n, sizeof(size_t));
  out->row_potentials = (double*)datamunge_alloc(n * sizeof(double));
  out->column_potentials = (double*)datamunge_alloc(n * sizeof(double));
  if (!u || !v || !minv || !p || !way || !used || !out->assignment || !out->row_potentials || !out->column_potentials) {
    st = nomem();
    goto done;
  }
  out->n = n;
  for (i = 1; i <= n; ++i) {
    size_t j0 = 0, last_row = i, endpoint;
    p[0] = i;
    for (j = 0; j <= n; ++j) {
      minv[j] = INFINITY;
      used[j] = 0;
    }
    do {
      size_t i0, j1 = 0;
      double delta = INFINITY;
      if ((st = admit(c, n)) != DATAMUNGE_OK) goto done;
      used[j0] = 1;
      i0 = p[j0];
      last_row = i0;
      for (j = 1; j <= n; ++j) {
        double cur, t1;
        if (used[j]) continue;
        INC(w->slack_evaluations);
        FIN(t1, cost[i0 - 1][j - 1] - u[i0]);
        FIN(cur, t1 - v[j]);
        if (cur < minv[j]) {
          minv[j] = cur;
          way[j] = j0;
        }
        if (minv[j] < delta) {
          delta = minv[j];
          j1 = j;
        }
      }
      if (!j1 || !isfinite(delta)) {
        st = datamunge_error(DATAMUNGE_OVERFLOW, "Hungarian no finite frontier");
        goto done;
      }
      INC(w->reprices);
      for (j = 0; j <= n; ++j) {
        if (used[j]) {
          INC(w->potential_pairs);
          FIN(u[p[j]], u[p[j]] + delta);
          FIN(v[j], v[j] - delta);
        } else
          FIN(minv[j], minv[j] - delta);
      }
      if ((st = record(c, n, DATAMUNGE_ALGORITHMS_ASSIGNMENT_REPRICE, i, i0, j1, delta, u, v, p, used)) != DATAMUNGE_OK)
        goto done;
      j0 = j1;
    } while (p[j0] != 0);
    if ((st = admit(c, n)) != DATAMUNGE_OK) goto done;
    endpoint = j0;
    do {
      const size_t j1 = way[j0];
      INC(w->path_writes);
      p[j0] = p[j1];
      j0 = j1;
    } while (j0 != 0);
    if ((st = record(c, n, DATAMUNGE_ALGORITHMS_ASSIGNMENT_AUGMENT, i, last_row, endpoint, 0, u, v, p, used)) !=
        DATAMUNGE_OK)
      goto done;
  }
  for (j = 1; j <= n; ++j) out->assignment[p[j] - 1] = j - 1;
  out->cost = 0;
  for (i = 0; i < n; ++i) FIN(out->cost, out->cost + cost[i][out->assignment[i]]);
  memcpy(out->row_potentials, u + 1, n * sizeof(double));
  memcpy(out->column_potentials, v + 1, n * sizeof(double));
done:
  datamunge_free(u);
  datamunge_free(v);
  datamunge_free(minv);
  datamunge_free(p);
  datamunge_free(way);
  datamunge_free(used);
  return st;
}

datamunge_status datamunge_algorithms_hungarian_run(const double* const* rows, const size_t* row_sizes, size_t n,
                                                    datamunge_algorithms_AssignmentOptions options,
                                                    datamunge_algorithms_AssignmentRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(validate(rows, row_sizes, n, options));
  st = execute(rows, n, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AssignmentRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_hungarian_trace(const double* const* rows, const size_t* row_sizes, size_t n,
                                                      datamunge_algorithms_AssignmentOptions options,
                                                      datamunge_algorithms_AssignmentTrace* out) {
  capture c;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(validate(rows, row_sizes, n, options));
  c.t = out;
  c.units = 0;
  c.quota = options.max_history_entries;
  c.cap = 0;
  st = execute(rows, n, &out->run, &c);
  if (st != DATAMUNGE_OK) datamunge_algorithms_AssignmentTrace_free(out);
  return st;
}

void datamunge_algorithms_AssignmentRun_free(datamunge_algorithms_AssignmentRun* run) {
  if (!run) return;
  datamunge_free(run->assignment);
  datamunge_free(run->row_potentials);
  datamunge_free(run->column_potentials);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_AssignmentTrace_free(datamunge_algorithms_AssignmentTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_AssignmentRun_free(&trace->run);
  datamunge_free(trace->events);
  datamunge_free(trace->event_row_potentials);
  datamunge_free(trace->event_column_potentials);
  datamunge_free(trace->event_column_to_row);
  datamunge_free(trace->event_reached_columns);
  memset(trace, 0, sizeof(*trace));
}
