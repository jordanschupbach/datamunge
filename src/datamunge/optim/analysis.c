/** @file analysis.c
 *  @brief Optimizer experiment fixtures, callback traces and post-run diagnostics (port of
 *         optim/analysis.cpp; see datamunge/optim/analysis.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/optim/analysis.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <string.h>

/** @brief pi as std::numbers::pi rounds it. */
#define ANALYSIS_PI 3.141592653589793238462643383279502884

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/* ------------------------------------------------------------------ helpers */

double datamunge_optim_analysis_norm(const double* x, size_t n) {
  double r = 0;
  for (size_t i = 0; i < n; ++i) r = hypot(r, x[i]);
  return r;
}

double datamunge_optim_analysis_half_sse(const double* r, size_t n) {
  long double s = 0;
  for (size_t i = 0; i < n; ++i) s += .5L * r[i] * r[i];
  return (double)s;
}

datamunge_status datamunge_optim_analysis_check_point(const double* x, size_t size, size_t n) {
  if (size != n || !n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "optimization fixture: coordinate shape");
  for (size_t i = 0; i < size; ++i)
    if (!isfinite(x[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "optimization fixture: nonfinite coordinates");
  return DATAMUNGE_OK;
}

int datamunge_optim_analysis_format_compact(double value, char* buffer, size_t size) {
  return datamunge_text_snprintf(buffer, size, "%.6g", value);
}

/** @brief Numerically stable logistic inverse link. */
static double logistic(double z) { return z >= 0 ? 1 / (1 + exp(-z)) : exp(z) / (1 + exp(z)); }

/* ------------------------------------------------------------------ trace */

struct datamunge_optim_OptimizationTrace {
  size_t count;          /* Events stored. */
  size_t capacity;       /* Events the arrays hold. */
  size_t dimension;      /* Coordinates per event (set by the first event). */
  datamunge_text* kinds; /* Owned kind copies. */
  double* points;        /* count x dimension, row-major. */
  double* values;        /* Stored values. */
  double* norms;         /* Stored gradient norms. */
  double* components;    /* Component indices. */
  double* term_cost;     /* Cumulative term-gradient cost. */
};

datamunge_status datamunge_optim_OptimizationTrace_create(datamunge_optim_OptimizationTrace** out) {
  datamunge_optim_OptimizationTrace* t = (datamunge_optim_OptimizationTrace*)datamunge_calloc(1, sizeof *t);
  if (!t) return no_memory();
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_optim_OptimizationTrace_free(datamunge_optim_OptimizationTrace* t) {
  if (!t) return;
  for (size_t i = 0; i < t->count; ++i) datamunge_free((void*)t->kinds[i].data);
  datamunge_free(t->kinds);
  datamunge_free(t->points);
  datamunge_free(t->values);
  datamunge_free(t->norms);
  datamunge_free(t->components);
  datamunge_free(t->term_cost);
  datamunge_free(t);
}

/** @brief Grows every array to @p capacity events; capacity is committed only when all succeed. */
static datamunge_status trace_reserve(datamunge_optim_OptimizationTrace* t, size_t capacity, size_t dimension) {
  if (capacity <= t->capacity) return DATAMUNGE_OK;
  const size_t width = dimension ? dimension : 1;
  if (capacity > ((size_t)-1) / sizeof(double) / width) return no_memory();
  void* p = datamunge_realloc(t->kinds, capacity * sizeof *t->kinds);
  if (!p) return no_memory();
  t->kinds = (datamunge_text*)p;
  p = datamunge_realloc(t->points, capacity * width * sizeof(double));
  if (!p) return no_memory();
  t->points = (double*)p;
  double** arrays[4] = {&t->values, &t->norms, &t->components, &t->term_cost};
  for (size_t a = 0; a < 4; ++a) {
    p = datamunge_realloc(*arrays[a], capacity * sizeof(double));
    if (!p) return no_memory();
    *arrays[a] = (double*)p;
  }
  t->capacity = capacity;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_OptimizationTrace_clone(const datamunge_optim_OptimizationTrace* t,
                                                        datamunge_optim_OptimizationTrace** out) {
  if (!t) {
    *out = NULL;
    return DATAMUNGE_OK;
  }
  datamunge_optim_OptimizationTrace* c = NULL;
  DATAMUNGE_TRY(datamunge_optim_OptimizationTrace_create(&c));
  datamunge_status s = trace_reserve(c, t->count, t->dimension);
  if (s != DATAMUNGE_OK) {
    datamunge_optim_OptimizationTrace_free(c);
    return s;
  }
  c->dimension = t->dimension;
  for (size_t i = 0; i < t->count; ++i) {
    char* k = (char*)datamunge_alloc(t->kinds[i].size);
    if (!k) {
      datamunge_optim_OptimizationTrace_free(c);
      return no_memory();
    }
    if (t->kinds[i].size) memcpy(k, t->kinds[i].data, t->kinds[i].size);
    c->kinds[i].data = k;
    c->kinds[i].size = t->kinds[i].size;
    c->count = i + 1;
  }
  if (t->count) {
    if (t->dimension) memcpy(c->points, t->points, t->count * t->dimension * sizeof(double));
    memcpy(c->values, t->values, t->count * sizeof(double));
    memcpy(c->norms, t->norms, t->count * sizeof(double));
    memcpy(c->components, t->components, t->count * sizeof(double));
    memcpy(c->term_cost, t->term_cost, t->count * sizeof(double));
  }
  *out = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_OptimizationTrace_record(datamunge_optim_OptimizationTrace* t, datamunge_text kind,
                                                         const double* x, size_t n, double value, double norm,
                                                         size_t terms, double component) {
  if (t->count && n != t->dimension)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trace coordinate dimensions differ");
  if (t->count == 0 && t->capacity && t->dimension != n) {
    /* Storage left by a failed first record was sized for another dimension. */
    datamunge_free(t->points);
    t->points = NULL;
    t->capacity = 0;
  }
  if (t->count == 0) t->dimension = n;
  if (t->count == t->capacity)DATAMUNGE_TRY(trace_reserve(t, t->capacity ? t->capacity * 2 : 16, n));
  char* k = (char*)datamunge_alloc(kind.size);
  if (!k) return no_memory();
  if (kind.size) memcpy(k, kind.data, kind.size);
  const size_t i = t->count;
  t->dimension = n;
  t->kinds[i].data = k;
  t->kinds[i].size = kind.size;
  if (n) memcpy(t->points + i * n, x, n * sizeof(double));
  t->values[i] = value;
  t->norms[i] = norm;
  t->components[i] = component;
  t->term_cost[i] = (i == 0 ? 0 : t->term_cost[i - 1]) + (double)terms;
  t->count = i + 1;
  return DATAMUNGE_OK;
}

size_t datamunge_optim_OptimizationTrace_calls(const datamunge_optim_OptimizationTrace* t) {
  return t ? t->count : 0;
}
size_t datamunge_optim_OptimizationTrace_dimension(const datamunge_optim_OptimizationTrace* t) {
  return t && t->count ? t->dimension : 0;
}
datamunge_text datamunge_optim_OptimizationTrace_kind(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->kinds[i];
}
const double* datamunge_optim_OptimizationTrace_point(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->points + i * t->dimension;
}
double datamunge_optim_OptimizationTrace_value(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->values[i];
}
double datamunge_optim_OptimizationTrace_norm(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->norms[i];
}
double datamunge_optim_OptimizationTrace_component(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->components[i];
}
double datamunge_optim_OptimizationTrace_term_cost(const datamunge_optim_OptimizationTrace* t, size_t i) {
  return t->term_cost[i];
}

void datamunge_optim_TraceTable_free(datamunge_optim_TraceTable* table) {
  if (!table) return;
  datamunge_free(table->index);
  datamunge_free(table->event);
  datamunge_free(table->value);
  datamunge_free(table->gradient_norm);
  datamunge_free(table->term_gradients);
  datamunge_free(table->component);
  datamunge_free(table->x);
  memset(table, 0, sizeof *table);
}

static bool text_equal(datamunge_text a, const char* b, size_t nb) {
  return a.size == nb && (nb == 0 || memcmp(a.data, b, nb) == 0);
}

/** @brief Fills @p out with the events whose flag is set in @p keep (stored values). */
static datamunge_status trace_table(const datamunge_optim_OptimizationTrace* t, const unsigned char* keep,
                                    size_t rows, datamunge_optim_TraceTable* out) {
  memset(out, 0, sizeof *out);
  if (!rows) return DATAMUNGE_OK;
  const size_t dim = t->dimension;
  out->index = (size_t*)datamunge_alloc(rows * sizeof(size_t));
  out->event = (double*)datamunge_alloc(rows * sizeof(double));
  out->value = (double*)datamunge_alloc(rows * sizeof(double));
  out->gradient_norm = (double*)datamunge_alloc(rows * sizeof(double));
  out->term_gradients = (double*)datamunge_alloc(rows * sizeof(double));
  out->component = (double*)datamunge_alloc(rows * sizeof(double));
  out->x = (dim && rows > ((size_t)-1) / sizeof(double) / dim) ? NULL
                                                                : (double*)datamunge_alloc(rows * dim * sizeof(double));
  if (!out->index || !out->event || !out->value || !out->gradient_norm || !out->term_gradients || !out->component ||
      !out->x) {
    datamunge_optim_TraceTable_free(out);
    return no_memory();
  }
  out->rows = rows;
  out->dimension = dim;
  size_t r = 0;
  for (size_t i = 0; i < t->count; ++i) {
    if (keep && !keep[i]) continue;
    out->index[r] = i;
    out->event[r] = (double)(i + 1);
    out->value[r] = t->values[i];
    out->gradient_norm[r] = t->norms[i];
    out->term_gradients[r] = t->term_cost[i];
    out->component[r] = t->components[i];
    for (size_t j = 0; j < dim; ++j) out->x[j * rows + r] = t->points[i * dim + j];
    ++r;
  }
  return DATAMUNGE_OK;
}

/** @brief Selects events whose kind is one of @p names (NULL keeps every event). */
static datamunge_status trace_select(const datamunge_optim_OptimizationTrace* t, const datamunge_text* names,
                                     size_t nnames, datamunge_optim_TraceTable* out) {
  memset(out, 0, sizeof *out);
  const size_t count = datamunge_optim_OptimizationTrace_calls(t);
  if (!count) return DATAMUNGE_OK;
  if (!names) return trace_table(t, NULL, count, out);
  unsigned char* keep = (unsigned char*)datamunge_alloc(count);
  if (!keep) return no_memory();
  size_t rows = 0;
  for (size_t i = 0; i < count; ++i) {
    keep[i] = 0;
    for (size_t k = 0; k < nnames && !keep[i]; ++k)
      if (text_equal(t->kinds[i], names[k].data, names[k].size)) keep[i] = 1;
    rows += keep[i];
  }
  const datamunge_status s = trace_table(t, keep, rows, out);
  datamunge_free(keep);
  return s;
}

datamunge_status datamunge_optim_OptimizationTrace_sample(const datamunge_optim_OptimizationTrace* t,
                                                         datamunge_optim_ArbitraryFunction objective,
                                                         datamunge_text kind, datamunge_optim_TraceTable* out) {
  DATAMUNGE_TRY(trace_select(t, &kind, 1, out));
  for (size_t r = 0; r < out->rows; ++r) {
    const size_t i = out->index[r];
    double v = 0;
    const datamunge_status s = objective.evaluate(objective.self, t->points + i * t->dimension, t->dimension, &v);
    if (s != DATAMUNGE_OK) {
      datamunge_optim_TraceTable_free(out);
      return s;
    }
    out->value[r] = v;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_OptimizationTrace_values(const datamunge_optim_OptimizationTrace* t,
                                                         datamunge_optim_TraceTable* out) {
  const datamunge_text names[2] = {{"value", 5}, {"residuals", 9}};
  return trace_select(t, names, 2, out);
}

datamunge_status datamunge_optim_OptimizationTrace_requests(const datamunge_optim_OptimizationTrace* t,
                                                           datamunge_optim_TraceTable* out) {
  return trace_select(t, NULL, 0, out);
}

/** @brief std::string ordering: bytes as unsigned char over the common prefix, then length. */
static int text_compare(datamunge_text a, datamunge_text b) {
  const size_t n = a.size < b.size ? a.size : b.size;
  const int c = n ? memcmp(a.data, b.data, n) : 0;
  if (c) return c;
  return a.size < b.size ? -1 : (a.size > b.size ? 1 : 0);
}

/** @brief Stable merge sort of event indices by kind. */
static void sort_by_kind(const datamunge_text* kinds, size_t* idx, size_t* tmp, size_t n) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n;
      const size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t a = lo, b = mid, o = lo;
      while (a < mid && b < hi) tmp[o++] = text_compare(kinds[idx[b]], kinds[idx[a]]) < 0 ? idx[b++] : idx[a++];
      while (a < mid) tmp[o++] = idx[a++];
      while (b < hi) tmp[o++] = idx[b++];
    }
    memcpy(idx, tmp, n * sizeof *idx);
  }
}

datamunge_status datamunge_optim_OptimizationTrace_counts(const datamunge_optim_OptimizationTrace* t,
                                                         datamunge_text** kinds, double** calls, size_t* n) {
  const size_t count = datamunge_optim_OptimizationTrace_calls(t);
  size_t* idx = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc((count ? count : 1) * sizeof(size_t));
  datamunge_text* names = (datamunge_text*)datamunge_alloc((count + 1) * sizeof(datamunge_text));
  double* values = (double*)datamunge_alloc((count + 1) * sizeof(double));
  if (!idx || !tmp || !names || !values) {
    datamunge_free(idx);
    datamunge_free(tmp);
    datamunge_free(names);
    datamunge_free(values);
    return no_memory();
  }
  for (size_t i = 0; i < count; ++i) idx[i] = i;
  if (count) sort_by_kind(t->kinds, idx, tmp, count);
  size_t rows = 0;
  for (size_t i = 0; i < count;) {
    size_t j = i;
    while (j < count && text_compare(t->kinds[idx[j]], t->kinds[idx[i]]) == 0) ++j;
    names[rows] = t->kinds[idx[i]];
    values[rows] = (double)(j - i);
    ++rows;
    i = j;
  }
  datamunge_free(idx);
  datamunge_free(tmp);
  names[rows].data = "term_gradient_equivalents";
  names[rows].size = 25;
  values[rows] = count ? t->term_cost[count - 1] : 0;
  *kinds = names;
  *calls = values;
  *n = rows + 1;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ QuadraticObjective */

datamunge_status datamunge_optim_QuadraticObjective_build(const double* d, size_t nd, const double* centre,
                                                         size_t ncentre, double coupling, double angle,
                                                         double* matrix) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(d, nd, nd));
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(centre, ncentre, nd));
  if (!isfinite(coupling) || coupling < 0 || !isfinite(angle))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadratic coupling/angle");
  for (size_t i = 0; i < nd; ++i)
    if (d[i] <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "quadratic curvature must be positive");
  const size_t n = nd;
  if (n >= 2 && angle != 0) {
    if (n > ((size_t)-1) / sizeof(double) / n / 2) return no_memory();
    double* rotation = (double*)datamunge_calloc(2 * n * n, sizeof(double));
    if (!rotation) return no_memory();
    double* old = rotation + n * n;
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) old[i * n + j] = coupling;
      old[i * n + i] += d[i];
      rotation[i * n + i] = 1;
    }
    rotation[0] = rotation[n + 1] = cos(angle);
    rotation[1] = -sin(angle);
    rotation[n] = sin(angle);
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j) {
        long double v = 0;
        for (size_t a = 0; a < n; ++a)
          for (size_t b = 0; b < n; ++b) v += rotation[i * n + a] * old[a * n + b] * rotation[j * n + b];
        matrix[i * n + j] = (double)v;
      }
    datamunge_free(rotation);
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j < n; ++j) matrix[i * n + j] = coupling;
    matrix[i * n + i] += d[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_QuadraticObjective_gradient(const datamunge_optim_QuadraticObjective* f,
                                                            const double* x, size_t n, double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  for (size_t i = 0; i < n; ++i) {
    long double v = 0;
    for (size_t j = 0; j < n; ++j) v += f->matrix[i * n + j] * ((long double)x[j] - f->centre[j]);
    g[i] = (double)v;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_QuadraticObjective_evaluate(const datamunge_optim_QuadraticObjective* f,
                                                            const double* x, size_t n, double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  double* g = (double*)datamunge_alloc(n * sizeof(double));
  if (!g) return no_memory();
  datamunge_optim_QuadraticObjective_gradient(f, x, n, g);
  long double v = 0;
  for (size_t i = 0; i < n; ++i) v += .5L * (x[i] - f->centre[i]) * g[i];
  datamunge_free(g);
  *value = (double)v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_QuadraticObjective_hessian(const datamunge_optim_QuadraticObjective* f,
                                                           const double* x, size_t n, double* hessian) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  memcpy(hessian, f->matrix, n * n * sizeof(double));
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ SmoothBenchmark */

datamunge_status datamunge_optim_SmoothBenchmark_parse(datamunge_text name, datamunge_optim_SmoothBenchmark* out) {
  if (text_equal(name, "rosenbrock", 10))
    *out = DATAMUNGE_OPTIM_SMOOTH_ROSENBROCK;
  else if (text_equal(name, "rastrigin", 9))
    *out = DATAMUNGE_OPTIM_SMOOTH_RASTRIGIN;
  else if (text_equal(name, "bumpy", 5))
    *out = DATAMUNGE_OPTIM_SMOOTH_BUMPY;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown smooth benchmark");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SmoothBenchmark_evaluate(datamunge_optim_SmoothBenchmark f, const double* x, size_t n,
                                                         double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, 2));
  if (f == DATAMUNGE_OPTIM_SMOOTH_BUMPY)
    *value = pow(x[0] - 3, 2) + pow(x[1] + 1, 2) + 5 * sin(x[0]) * cos(x[1]);
  else if (f == DATAMUNGE_OPTIM_SMOOTH_ROSENBROCK)
    *value = pow(1 - x[0], 2) + 100 * pow(x[1] - x[0] * x[0], 2);
  else
    *value = 20 + x[0] * x[0] + x[1] * x[1] - 10 * cos(2 * ANALYSIS_PI * x[0]) - 10 * cos(2 * ANALYSIS_PI * x[1]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SmoothBenchmark_gradient(datamunge_optim_SmoothBenchmark f, const double* x, size_t n,
                                                         double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, 2));
  if (f == DATAMUNGE_OPTIM_SMOOTH_BUMPY) {
    g[0] = 2 * (x[0] - 3) + 5 * cos(x[0]) * cos(x[1]);
    g[1] = 2 * (x[1] + 1) - 5 * sin(x[0]) * sin(x[1]);
  } else if (f == DATAMUNGE_OPTIM_SMOOTH_ROSENBROCK) {
    g[0] = -2 * (1 - x[0]) - 400 * x[0] * (x[1] - x[0] * x[0]);
    g[1] = 200 * (x[1] - x[0] * x[0]);
  } else {
    g[0] = 2 * x[0] + 20 * ANALYSIS_PI * sin(2 * ANALYSIS_PI * x[0]);
    g[1] = 2 * x[1] + 20 * ANALYSIS_PI * sin(2 * ANALYSIS_PI * x[1]);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_SmoothBenchmark_hessian(datamunge_optim_SmoothBenchmark f, const double* x, size_t n,
                                                        double* h) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, 2));
  if (f == DATAMUNGE_OPTIM_SMOOTH_BUMPY) {
    const double d = 2 - 5 * sin(x[0]) * cos(x[1]), off = -5 * cos(x[0]) * sin(x[1]);
    h[0] = d;
    h[1] = off;
    h[2] = off;
    h[3] = d;
  } else if (f == DATAMUNGE_OPTIM_SMOOTH_ROSENBROCK) {
    h[0] = 2 - 400 * x[1] + 1200 * x[0] * x[0];
    h[1] = -400 * x[0];
    h[2] = -400 * x[0];
    h[3] = 200;
  } else {
    h[0] = 2 + 40 * ANALYSIS_PI * ANALYSIS_PI * cos(2 * ANALYSIS_PI * x[0]);
    h[1] = 0;
    h[2] = 0;
    h[3] = 2 + 40 * ANALYSIS_PI * ANALYSIS_PI * cos(2 * ANALYSIS_PI * x[1]);
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ EqualityQuadratic */

datamunge_status datamunge_optim_EqualityQuadratic_validate(const datamunge_optim_EqualityQuadratic* f) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(f->target, f->dimension, f->dimension));
  if (!isfinite(f->total)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite equality total");
  return DATAMUNGE_OK;
}

/** @brief .5*||x-target||^2 as half_sse(x-target), without a temporary. */
static double half_distance(const double* x, const double* target, size_t n) {
  long double s = 0;
  for (size_t j = 0; j < n; ++j) {
    const double v = x[j] - target[j];
    s += .5L * v * v;
  }
  return (double)s;
}

datamunge_status datamunge_optim_EqualityQuadratic_evaluate(const datamunge_optim_EqualityQuadratic* f, const double* x,
                                                           size_t n, double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  *value = half_distance(x, f->target, n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_EqualityQuadratic_gradient(const datamunge_optim_EqualityQuadratic* f, const double* x,
                                                           size_t n, double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  for (size_t j = 0; j < n; ++j) g[j] = x[j] - f->target[j];
  return DATAMUNGE_OK;
}

static double sum(const double* x, size_t n) {
  double s = 0.;
  for (size_t j = 0; j < n; ++j) s += x[j];
  return s;
}

datamunge_status datamunge_optim_EqualityQuadratic_constraint(const datamunge_optim_EqualityQuadratic* f,
                                                             const double* x, size_t n, double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  *value = sum(x, n) - f->total;
  return DATAMUNGE_OK;
}

void datamunge_optim_EqualityQuadratic_optimum(const datamunge_optim_EqualityQuadratic* f, double* out) {
  const double excess = (sum(f->target, f->dimension) - f->total) / (double)f->dimension;
  for (size_t j = 0; j < f->dimension; ++j) out[j] = f->target[j] - excess;
}

datamunge_status datamunge_optim_EqualityQuadratic_diagnostics(const datamunge_optim_EqualityQuadratic* f,
                                                              const double* x, size_t n,
                                                              datamunge_optim_EqualityDiagnostics* out) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  double* g = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!g) return no_memory();
  double* distance = g + n;
  datamunge_optim_EqualityQuadratic_gradient(f, x, n, g);
  datamunge_optim_EqualityQuadratic_optimum(f, distance);
  const double mu = (sum(f->target, f->dimension) - f->total) / (double)f->dimension;
  for (size_t j = 0; j < n; ++j) {
    g[j] += mu;
    distance[j] = x[j] - distance[j];
  }
  out->feasibility = fabs(sum(x, n) - f->total);
  out->stationarity = datamunge_optim_analysis_norm(g, n);
  out->distance = datamunge_optim_analysis_norm(distance, n);
  out->multiplier = mu;
  datamunge_free(g);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ NonnegativeQuadratic */

datamunge_status datamunge_optim_NonnegativeQuadratic_validate(const datamunge_optim_NonnegativeQuadratic* f) {
  return datamunge_optim_analysis_check_point(f->target, f->dimension, f->dimension);
}

datamunge_status datamunge_optim_NonnegativeQuadratic_evaluate(const datamunge_optim_NonnegativeQuadratic* f,
                                                              const double* x, size_t n, double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  *value = half_distance(x, f->target, n);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_NonnegativeQuadratic_gradient(const datamunge_optim_NonnegativeQuadratic* f,
                                                              const double* x, size_t n, double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  for (size_t j = 0; j < n; ++j) g[j] = x[j] - f->target[j];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_NonnegativeQuadratic_inequalities(const datamunge_optim_NonnegativeQuadratic* f,
                                                                  const double* x, size_t n, double* out) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  for (size_t j = 0; j < n; ++j) out[j] = -x[j];
  return DATAMUNGE_OK;
}

void datamunge_optim_NonnegativeQuadratic_optimum(const datamunge_optim_NonnegativeQuadratic* f, double* out) {
  for (size_t j = 0; j < f->dimension; ++j) {
    const double v = f->target[j];
    out[j] = 0. < v ? v : 0.;
  }
}

datamunge_status datamunge_optim_NonnegativeQuadratic_barrier_optimum(const datamunge_optim_NonnegativeQuadratic* f,
                                                                      double mu, double* out) {
  if (!isfinite(mu) || mu <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid barrier weight");
  for (size_t j = 0; j < f->dimension; ++j) {
    const double t = f->target[j];
    const double root = hypot(t, 2 * sqrt(mu));
    out[j] = t >= 0 ? .5 * t + .5 * root : 2 * mu / (root - t);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_NonnegativeQuadratic_diagnostics(const datamunge_optim_NonnegativeQuadratic* f,
                                                                 const double* x, size_t n,
                                                                 datamunge_optim_NonnegativeDiagnostics* out) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->dimension));
  double* stationarity = (double*)datamunge_alloc(2 * n * sizeof(double));
  if (!stationarity) return no_memory();
  double* distance = stationarity + n;
  datamunge_optim_NonnegativeQuadratic_optimum(f, distance);
  double feasibility = 0, complementarity = 0;
  for (size_t j = 0; j < n; ++j) {
    const double g = x[j] - f->target[j];
    const double lambda = 0. < g ? g : 0.;
    stationarity[j] = g - lambda;
    distance[j] = x[j] - distance[j];
    if (feasibility < -x[j]) feasibility = -x[j];
    const double c = fabs(lambda * x[j]);
    if (complementarity < c) complementarity = c;
  }
  out->feasibility = feasibility;
  out->stationarity = datamunge_optim_analysis_norm(stationarity, n);
  out->complementarity = complementarity;
  out->distance = datamunge_optim_analysis_norm(distance, n);
  datamunge_free(stationarity);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ LeastSquaresObjective */

datamunge_status datamunge_optim_LeastSquaresObjective_validate(const double* const* design, const size_t* row_sizes,
                                                               size_t nrows, const double* response,
                                                               size_t nresponse) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(response, nresponse, nrows));
  if (!nrows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty least squares data");
  for (size_t i = 0; i < nrows; ++i)
    DATAMUNGE_TRY(datamunge_optim_analysis_check_point(design[i], row_sizes[i], row_sizes[0]));
  return DATAMUNGE_OK;
}

/** @brief Residual a_i'x - y_i in long double. */
static long double ls_residual(const datamunge_optim_LeastSquaresObjective* f, const double* x, size_t i) {
  long double r = -f->response[i];
  const double* row = f->design[i];
  for (size_t j = 0; j < f->cols; ++j) r += row[j] * x[j];
  return r;
}

datamunge_status datamunge_optim_LeastSquaresObjective_evaluate_term(const datamunge_optim_LeastSquaresObjective* f,
                                                                    const double* x, size_t n, size_t i,
                                                                    double* value) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->cols));
  if (i >= f->rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least squares component index");
  const long double r = ls_residual(f, x, i);
  *value = (double)(.5 * r * r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LeastSquaresObjective_evaluate(const datamunge_optim_LeastSquaresObjective* f,
                                                               const double* x, size_t n, double* value) {
  long double v = 0;
  for (size_t i = 0; i < f->rows; ++i) {
    double term = 0;
    DATAMUNGE_TRY(datamunge_optim_LeastSquaresObjective_evaluate_term(f, x, n, i, &term));
    v += term;
  }
  *value = (double)v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LeastSquaresObjective_gradient_term(const datamunge_optim_LeastSquaresObjective* f,
                                                                    const double* x, size_t n, size_t i, double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->cols));
  if (i >= f->rows) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "least squares component index");
  const long double r = ls_residual(f, x, i);
  for (size_t j = 0; j < f->cols; ++j) g[j] = (double)(f->design[i][j] * r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LeastSquaresObjective_gradient(const datamunge_optim_LeastSquaresObjective* f,
                                                               const double* x, size_t n, double* g) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->cols));
  for (size_t j = 0; j < n; ++j) g[j] = 0;
  for (size_t i = 0; i < f->rows; ++i) {
    const long double r = ls_residual(f, x, i);
    for (size_t j = 0; j < n; ++j) g[j] += (double)(f->design[i][j] * r);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_LeastSquaresObjective_mean_loss_lipschitz(
    const datamunge_optim_LeastSquaresObjective* f, double* out) {
  const size_t p = f->cols;
  if (p > ((size_t)-1) / sizeof(double) / p / 2 - 1) return no_memory();
  double* gram = (double*)datamunge_alloc((2 * p * p + p) * sizeof(double));
  if (!gram) return no_memory();
  double* vectors = gram + p * p;
  double* values = vectors + p * p;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = j; k < p; ++k) {
      long double v = 0;
      for (size_t i = 0; i < f->rows; ++i) v += (long double)f->design[i][j] * f->design[i][k];
      const double entry = (double)(v / f->rows);
      if (!isfinite(entry)) {
        datamunge_free(gram);
        return datamunge_error(DATAMUNGE_OVERFLOW, "nonfinite mean-loss Gram matrix");
      }
      gram[j * p + k] = gram[k * p + j] = entry;
    }
  const datamunge_status s = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(gram, p, p), values,
                                                                  datamunge_mat_f64_of(vectors, p, p));
  const double result = values[0];
  datamunge_free(gram);
  if (s != DATAMUNGE_OK) return s;
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "nonfinite mean-loss Lipschitz constant");
  *out = 0. < result ? result : 0.;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ L1LeastSquaresObjective */

datamunge_status datamunge_optim_L1LeastSquaresObjective_validate_lambda(double lambda) {
  if (!isfinite(lambda) || lambda < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid L1 penalty");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_L1LeastSquaresObjective_evaluate(const datamunge_optim_L1LeastSquaresObjective* f,
                                                                 const double* x, size_t n, double* value) {
  double loss = 0;
  DATAMUNGE_TRY(datamunge_optim_LeastSquaresObjective_evaluate(&f->least_squares, x, n, &loss));
  long double v = loss / (double)f->least_squares.rows;
  for (size_t j = f->penalize_first ? 0 : 1; j < n; ++j) v += f->lambda * fabs(x[j]);
  *value = (double)v;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_L1LeastSquaresObjective_gradient(const datamunge_optim_L1LeastSquaresObjective* f,
                                                                 const double* x, size_t n, double* g) {
  DATAMUNGE_TRY(datamunge_optim_LeastSquaresObjective_gradient(&f->least_squares, x, n, g));
  for (size_t j = 0; j < n; ++j) g[j] /= (double)f->least_squares.rows;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_L1LeastSquaresObjective_proximal(const datamunge_optim_L1LeastSquaresObjective* f,
                                                                 const double* x, size_t n, double step,
                                                                 double* out) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, f->least_squares.cols));
  if (!isfinite(step) || step <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "positive finite proximal step required");
  memcpy(out, x, n * sizeof(double));
  for (size_t j = f->penalize_first ? 0 : 1; j < n; ++j) {
    const double a = fabs(x[j]) - step * f->lambda;
    out[j] = copysign(0. < a ? a : 0., x[j]);
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ CurveResidual */

datamunge_status datamunge_optim_CurveModel_parse(datamunge_text name, const char* what,
                                                 datamunge_optim_CurveModel* out) {
  if (text_equal(name, "exponential", 11))
    *out = DATAMUNGE_OPTIM_CURVE_EXPONENTIAL;
  else if (text_equal(name, "exponential_offset", 18))
    *out = DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET;
  else if (text_equal(name, "logistic", 8))
    *out = DATAMUNGE_OPTIM_CURVE_LOGISTIC;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", what);
  return DATAMUNGE_OK;
}

size_t datamunge_optim_CurveModel_parameters(datamunge_optim_CurveModel model) {
  return model == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL ? 2 : 3;
}

datamunge_status datamunge_optim_CurveResidual_validate(const datamunge_optim_CurveResidual* f) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(f->x, f->n, f->n));
  return datamunge_optim_analysis_check_point(f->y, f->n, f->n);
}

datamunge_status datamunge_optim_CurveResidual_predict(const datamunge_optim_CurveResidual* f, const double* x,
                                                      size_t n, double* out) {
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, datamunge_optim_CurveModel_parameters(f->model)));
  for (size_t i = 0; i < f->n; ++i) {
    const double t = f->x[i];
    out[i] = f->model == DATAMUNGE_OPTIM_CURVE_LOGISTIC
                 ? x[0] * logistic(x[1] * (t - x[2]))
                 : x[0] * exp(-x[1] * t) + (f->model == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET ? x[2] : 0.0);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_CurveResidual_residuals(const datamunge_optim_CurveResidual* f, const double* x,
                                                        size_t n, double* out) {
  DATAMUNGE_TRY(datamunge_optim_CurveResidual_predict(f, x, n, out));
  for (size_t i = 0; i < f->n; ++i) out[i] -= f->y[i];
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_CurveResidual_jacobian(const datamunge_optim_CurveResidual* f, const double* x,
                                                       size_t n, double* out) {
  const size_t p = datamunge_optim_CurveModel_parameters(f->model);
  DATAMUNGE_TRY(datamunge_optim_analysis_check_point(x, n, p));
  for (size_t i = 0; i < f->n; ++i) {
    const double t = f->x[i];
    double* row = out + i * p;
    if (f->model != DATAMUNGE_OPTIM_CURVE_LOGISTIC) {
      const double e = exp(-x[1] * t);
      row[0] = e;
      row[1] = -x[0] * t * e;
      if (f->model == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET) row[2] = 1;
    } else {
      const double q = logistic(x[1] * (t - x[2]));
      row[0] = q;
      row[1] = x[0] * (t - x[2]) * q * (1 - q);
      row[2] = -x[0] * x[1] * q * (1 - q);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_optim_optimization_curve_data(datamunge_text model, size_t n, uint64_t seed, double** px,
                                                        double** py, double** ptruth) {
  datamunge_optim_CurveModel m = DATAMUNGE_OPTIM_CURVE_EXPONENTIAL;
  if (n < 3 || datamunge_optim_CurveModel_parse(model, "invalid curve recipe", &m) != DATAMUNGE_OK)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid curve recipe");
  if (n > ((size_t)-1) / sizeof(double)) return no_memory();
  double* x = (double*)datamunge_alloc(n * sizeof(double));
  double* y = (double*)datamunge_alloc(n * sizeof(double));
  double* truth = (double*)datamunge_alloc(n * sizeof(double));
  if (!x || !y || !truth) {
    datamunge_free(x);
    datamunge_free(y);
    datamunge_free(truth);
    return no_memory();
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  datamunge_random_Source rng = datamunge_random_MersenneTwister64_source(&engine);
  const double sd =
      m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL ? .05 : (m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET ? .1 : .15);
  for (size_t i = 0; i < n; ++i) {
    const double t = m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL
                         ? 5. * (double)i / (double)(n - 1)
                         : (double)i * (m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET ? .25 : .2);
    const double mean = m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL
                            ? 2.5 * exp(-.7 * t)
                            : (m == DATAMUNGE_OPTIM_CURVE_EXPONENTIAL_OFFSET ? 5 * exp(-.7 * t) + 1
                                                                             : 10 * logistic(1.5 * (t - 5)));
    double noise = 0;
    const datamunge_status s = datamunge_random_normal_scaled(&rng, 0, sd, &noise);
    if (s != DATAMUNGE_OK) {
      datamunge_free(x);
      datamunge_free(y);
      datamunge_free(truth);
      return s;
    }
    x[i] = t;
    truth[i] = mean;
    y[i] = mean + noise;
  }
  *px = x;
  *py = y;
  *ptruth = truth;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ diagnostics */

datamunge_status datamunge_optim_proximal_mapping_norm(datamunge_optim_ProximalFunction f, const double* x, size_t n,
                                                      double step, double* out) {
  if (!isfinite(step) || step <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "positive mapping step required");
  const double* g = NULL;
  size_t ng = 0;
  DATAMUNGE_TRY(f.gradient(f.self, x, n, &g, &ng));
  if (ng != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mapping gradient dimension");
  double* z = (double*)datamunge_alloc(n * sizeof(double));
  if (!z) return no_memory();
  for (size_t j = 0; j < n; ++j) z[j] = x[j] - step * g[j];
  const double* p = NULL;
  size_t np = 0;
  datamunge_status s = f.proximal(f.self, z, n, step, &p, &np);
  if (s == DATAMUNGE_OK && np != n) s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mapping proximal dimension");
  if (s == DATAMUNGE_OK) {
    for (size_t j = 0; j < n; ++j) z[j] = (x[j] - p[j]) / step;
    *out = datamunge_optim_analysis_norm(z, n);
  }
  datamunge_free(z);
  return s;
}

datamunge_status datamunge_optim_check_residual_jacobian(datamunge_optim_ResidualFunction f, const double* x,
                                                        size_t n, double step, double* errors) {
  if (!isfinite(step) || step <= 0 || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid derivative check step");
  const double* jac = NULL;
  size_t rows = 0, cols = 0;
  DATAMUNGE_TRY(f.jacobian(f.self, x, n, &jac, &rows, &cols));
  if (cols && rows > ((size_t)-1) / sizeof(double) / cols) return no_memory();
  double* j = (double*)datamunge_alloc((rows * cols) * sizeof(double));
  double* a = (double*)datamunge_alloc(2 * n * sizeof(double));
  double* ra = (double*)datamunge_alloc((rows ? rows : 1) * sizeof(double));
  datamunge_status s = DATAMUNGE_OK;
  if (!j || !a || !ra) s = no_memory();
  if (s == DATAMUNGE_OK && rows && cols) memcpy(j, jac, rows * cols * sizeof(double));
  double* b = a + n;
  for (size_t k = 0; s == DATAMUNGE_OK && k < n; ++k) {
    const double ax = fabs(x[k]);
    const double h = step * (1. < ax ? ax : 1.);
    memcpy(a, x, n * sizeof(double));
    memcpy(b, x, n * sizeof(double));
    a[k] += h;
    b[k] -= h;
    const double* r = NULL;
    size_t nra = 0, nrb = 0;
    s = f.residuals(f.self, a, n, &r, &nra);
    if (s != DATAMUNGE_OK) break;
    if (nra == rows && rows) memcpy(ra, r, rows * sizeof(double));
    const double* rb = NULL;
    s = f.residuals(f.self, b, n, &rb, &nrb);
    if (s != DATAMUNGE_OK) break;
    if (nra != rows || nrb != rows) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "residual Jacobian rows");
      break;
    }
    double e = 0;
    for (size_t i = 0; i < rows; ++i) {
      if (cols != n) {
        s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "residual Jacobian columns");
        break;
      }
      const double d = fabs(j[i * cols + k] - (ra[i] - rb[i]) / (2 * h));
      if (e < d) e = d;
    }
    if (s != DATAMUNGE_OK) break;
    errors[k] = e;
  }
  datamunge_free(j);
  datamunge_free(a);
  datamunge_free(ra);
  return s;
}

datamunge_status datamunge_optim_residual_gradient_norm(datamunge_optim_ResidualFunction f, const double* x, size_t n,
                                                       double* out) {
  const double* rv = NULL;
  size_t nr = 0;
  DATAMUNGE_TRY(f.residuals(f.self, x, n, &rv, &nr));
  double* r = (double*)datamunge_alloc((nr ? nr : 1) * sizeof(double));
  if (!r) return no_memory();
  if (nr) memcpy(r, rv, nr * sizeof(double));
  const double* j = NULL;
  size_t rows = 0, cols = 0;
  datamunge_status s = f.jacobian(f.self, x, n, &j, &rows, &cols);
  if (s == DATAMUNGE_OK && rows != nr) s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "residual gradient rows");
  double* g = NULL;
  if (s == DATAMUNGE_OK) {
    g = (double*)datamunge_calloc(n ? n : 1, sizeof(double));
    if (!g) s = no_memory();
  }
  for (size_t i = 0; s == DATAMUNGE_OK && i < nr; ++i) {
    if (cols != n) {
      s = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "residual gradient columns");
      break;
    }
    for (size_t k = 0; k < n; ++k) g[k] += j[i * cols + k] * r[i];
  }
  if (s == DATAMUNGE_OK) *out = datamunge_optim_analysis_norm(g, n);
  datamunge_free(g);
  datamunge_free(r);
  return s;
}

datamunge_status datamunge_optim_optimization_comparison(datamunge_plot_PlotBuilder* p,
                                                        datamunge_optim_ArbitraryFunction objective,
                                                        const datamunge_optim_OptimizationTrace* const* traces,
                                                        size_t ntraces, const datamunge_text* labels, size_t nlabels,
                                                        datamunge_text kind, double reference, bool best_observed,
                                                        bool term_axis) {
  if (ntraces != nlabels) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "optimization labels mismatch");
  static const datamunge_plot_RGB colors[6] = {{40, 100, 190, 1.0}, {190, 100, 35, 1.0}, {70, 145, 90, 1.0},
                                               {140, 75, 160, 1.0}, {70, 155, 170, 1.0}, {170, 80, 90, 1.0}};
  double lo = INFINITY, hi = -INFINITY;
  bool any = false;
  for (size_t i = 0; i < ntraces; ++i) {
    datamunge_optim_TraceTable data;
    DATAMUNGE_TRY(datamunge_optim_OptimizationTrace_sample(traces[i], objective, kind, &data));
    double* xs = (double*)datamunge_alloc(2 * (data.rows ? data.rows : 1) * sizeof(double));
    if (!xs) {
      datamunge_optim_TraceTable_free(&data);
      return no_memory();
    }
    double* ys = xs + (data.rows ? data.rows : 1);
    size_t m = 0;
    double best = INFINITY;
    for (size_t j = 0; j < data.rows; ++j) {
      double v = data.value[j];
      if (!isfinite(v)) continue;
      if (v < best) best = v;
      v = best_observed ? best : v;
      const double gap = v - reference;
      const double z = log10(1e-14 < gap ? gap : 1e-14);
      xs[m] = term_axis ? data.term_gradients[j] : data.event[j];
      ys[m] = z;
      ++m;
      if (z < lo) lo = z;
      if (hi < z) hi = z;
    }
    datamunge_status s = DATAMUNGE_OK;
    if (m) {
      any = true;
      s = datamunge_plot_line(p, xs, m, ys, m, labels[i], colors[i % 6], 2.0);
    }
    datamunge_free(xs);
    datamunge_optim_TraceTable_free(&data);
    DATAMUNGE_TRY(s);
  }
  if (!any) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "no finite optimization samples");
  datamunge_plot_RGB* palette = (datamunge_plot_RGB*)datamunge_alloc((nlabels ? nlabels : 1) * sizeof *palette);
  if (!palette) return no_memory();
  for (size_t i = 0; i < nlabels; ++i) palette[i] = colors[i % 6];
  static const char title_best[] = "Best evaluated trial", title_requested[] = "Objective at requested points";
  static const char x_terms[] = "nominal component gradients", x_calls[] = "callback request index";
  static const char y_label[] = "log10 objective gap (floor 1e-14)";
  const datamunge_text title = best_observed ? (datamunge_text){title_best, sizeof title_best - 1}
                                             : (datamunge_text){title_requested, sizeof title_requested - 1};
  const datamunge_text x_label =
      term_axis ? (datamunge_text){x_terms, sizeof x_terms - 1} : (datamunge_text){x_calls, sizeof x_calls - 1};
  const double spread = .5 * (hi - lo);
  datamunge_status s = datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title);
  if (s == DATAMUNGE_OK) s = datamunge_plot_set_text(p, DATAMUNGE_PLOT_X_LABEL, x_label);
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_set_text(p, DATAMUNGE_PLOT_Y_LABEL, (datamunge_text){y_label, sizeof y_label - 1});
  if (s == DATAMUNGE_OK)
    s = datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), lo - .1, hi + (1. < spread ? spread : 1.));
  if (s == DATAMUNGE_OK) s = datamunge_plot_legend(p, labels, nlabels, palette, nlabels);
  datamunge_free(palette);
  return s;
}
