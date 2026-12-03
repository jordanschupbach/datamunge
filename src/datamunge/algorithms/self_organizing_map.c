/** @file self_organizing_map.c
 *  @brief Checked deterministic plan and scalar competitive reference producer. */
#include <datamunge/algorithms/self_organizing_map.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <string.h>

static datamunge_status geometry(size_t a, size_t b, size_t cap, size_t* out) {
  if (b && a > SIZE_MAX / b) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOM: geometry capacity");
  const size_t n = a * b;
  if (cap && n > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOM: complete geometry policy");
  if (out) *out = n;
  return DATAMUNGE_OK;
}

static datamunge_status data_shape(const double* x, size_t n, size_t dim, datamunge_algorithms_SOMOptions o, int empty) {
  if (!dim || (!empty && !n)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: positive nonempty data geometry");
  DATAMUNGE_TRY(geometry(n, 1, o.max_samples, NULL));
  DATAMUNGE_TRY(geometry(n, dim, o.max_elements, NULL));
  for (size_t i = 0; i < n * dim; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: finite data required");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_som_check_model(const datamunge_algorithms_SelfOrganizingMap* m,
                                                      datamunge_algorithms_SOMOptions o) {
  if (!m->rows || !m->cols || !m->dim) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: positive model geometry");
  size_t units = 0, entries = 0;
  DATAMUNGE_TRY(geometry(m->rows, m->cols, o.max_units, &units));
  DATAMUNGE_TRY(geometry(units, m->dim, o.max_elements, &entries));
  for (size_t i = 0; i < entries; ++i)
    if (!isfinite(m->weights[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: finite codebook required");
  return DATAMUNGE_OK;
}

static datamunge_status distance(const double* a, const double* b, size_t n, double* out) {
  double sum = 0;
  for (size_t i = 0; i < n; ++i) {
    const double d = a[i] - b[i];
    sum += d * d;
  }
  if (isfinite(sum)) {
    *out = sum;
    return DATAMUNGE_OK;
  }
  long double wide = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double d = (long double)a[i] - b[i];
    wide += d * d;
  }
  if (!isfinite(wide) || wide > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "SOM: squared-distance range");
  *out = (double)wide;
  return DATAMUNGE_OK;
}

static datamunge_status winner(const double* weights, size_t units, size_t dim, const double* x, size_t* out) {
  size_t best = 0;
  double minimum = INFINITY;
  for (size_t k = 0; k < units; ++k) {
    double d = 0;
    DATAMUNGE_TRY(distance(weights + k * dim, x, dim, &d));
    if (d < minimum) {
      minimum = d;
      best = k;
    }
  }
  *out = best;
  return DATAMUNGE_OK;
}

/* std::lerp for long double, per the P0811R3 reference algorithm. */
static long double lerp_ld(long double a, long double b, long double t) {
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  const long double x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

datamunge_status datamunge_algorithms_som_index(size_t rows, size_t cols, size_t r, size_t c, size_t* out) {
  if (r >= rows || c >= cols) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "SOM: grid address");
  DATAMUNGE_TRY(geometry(rows, cols, 0, NULL));
  *out = r * cols + c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_som_sq_dist(const double* a, const double* b, size_t n, double* out) {
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(a[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: finite distance input");
  for (size_t i = 0; i < n; ++i)
    if (!isfinite(b[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: finite distance input");
  return distance(a, b, n, out);
}

datamunge_status datamunge_algorithms_som_bmu(const datamunge_algorithms_SelfOrganizingMap* m, const double* x, size_t* row,
                                              size_t* col) {
  const datamunge_algorithms_SOMOptions o = datamunge_algorithms_SOMOptions_default();
  DATAMUNGE_TRY(datamunge_algorithms_som_check_model(m, o));
  DATAMUNGE_TRY(data_shape(x, 1, m->dim, o, 0));
  size_t k;
  DATAMUNGE_TRY(winner(m->weights, m->rows * m->cols, m->dim, x, &k));
  *row = k / m->cols;
  *col = k % m->cols;
  return DATAMUNGE_OK;
}

static void* alloc_n(size_t n, size_t elem) { return datamunge_alloc((n ? n : 1) * elem); }

datamunge_status datamunge_algorithms_som_training_plan(const double* data, size_t n, size_t dim,
                                                        datamunge_algorithms_SOMParameters p,
                                                        datamunge_algorithms_SOMOptions o,
                                                        datamunge_algorithms_SOMPlan* out) {
  if (!n || !dim || !p.rows || !p.cols || !isfinite(p.learning_rate) || p.learning_rate <= 0 || p.learning_rate > 1 ||
      !isfinite(p.radius))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "SOM: data/controls");
  DATAMUNGE_TRY(data_shape(data, n, dim, o, 0));
  size_t units = 0, entries = 0;
  DATAMUNGE_TRY(geometry(p.rows, p.cols, o.max_units, &units));
  DATAMUNGE_TRY(geometry(units, dim, o.max_elements, &entries));
  DATAMUNGE_TRY(geometry(p.iterations, 1, o.max_iterations, NULL));
  DATAMUNGE_TRY(geometry(p.iterations, entries, o.max_scalar_updates, NULL));
  if (units > (size_t)INT64_MAX || dim > (size_t)INT64_MAX || n > (size_t)INT64_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOM: tensor-compatible geometry");
  memset(out, 0, sizeof *out);
  out->initial.rows = p.rows;
  out->initial.cols = p.cols;
  out->initial.dim = dim;
  out->initial.weights = (double*)alloc_n(entries, sizeof(double));
  out->initialization_indices = (size_t*)alloc_n(units, sizeof(size_t));
  out->sample_indices = (size_t*)alloc_n(p.iterations, sizeof(size_t));
  out->learning_rates = (double*)alloc_n(p.iterations, sizeof(double));
  out->radii = (double*)alloc_n(p.iterations, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!out->initial.weights || !out->initialization_indices || !out->sample_indices || !out->learning_rates ||
      !out->radii) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto fail;
  }
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, p.seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (size_t k = 0; k < units; ++k) {
    uint64_t id;
    if ((st = datamunge_random_uniform_u64(&src, 0, n - 1, &id)) != DATAMUNGE_OK) goto fail;
    out->initialization_indices[k] = (size_t)id;
    memcpy(out->initial.weights + k * dim, data + (size_t)id * dim, dim * sizeof(double));
  }
  const size_t widest = p.rows < p.cols ? p.cols : p.rows;
  const double sigma = p.radius > 0 ? p.radius : .5 * (double)widest;
  for (size_t t = 0; t < p.iterations; ++t) {
    const double fraction = (double)t / (double)p.iterations, alpha = p.learning_rate * exp(-fraction),
                 radius = sigma * exp(-fraction * log1p(sigma));
    if (!isfinite(alpha) || alpha <= 0 || !isfinite(radius) || radius <= 0) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "SOM: positive schedule range");
      goto fail;
    }
    uint64_t id;
    if ((st = datamunge_random_uniform_u64(&src, 0, n - 1, &id)) != DATAMUNGE_OK) goto fail;
    out->sample_indices[t] = (size_t)id;
    out->learning_rates[t] = alpha;
    out->radii[t] = radius;
  }
  out->iterations = p.iterations;
  return DATAMUNGE_OK;
fail:
  datamunge_algorithms_SOMPlan_free(out);
  return st;
}

datamunge_status datamunge_algorithms_som_train_run(const double* data, size_t n, size_t dim,
                                                    datamunge_algorithms_SOMParameters p,
                                                    datamunge_algorithms_SOMOptions o, int capture,
                                                    datamunge_algorithms_SOMRun* out) {
  datamunge_algorithms_SOMPlan plan;
  DATAMUNGE_TRY(datamunge_algorithms_som_training_plan(data, n, dim, p, o, &plan));
  const size_t units = p.rows * p.cols, entries = units * dim;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof *out);
  if (capture) {
    if (entries > (SIZE_MAX - 1 - units) / 2) {
      st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "SOM: history geometry");
      goto done;
    }
    if ((st = geometry(p.iterations, 1 + units + 2 * entries, o.max_trace_entries, NULL)) != DATAMUNGE_OK) goto done;
    if (p.iterations) {
      out->steps = (datamunge_algorithms_SOMStep*)datamunge_alloc(p.iterations * sizeof *out->steps);
      out->before = (double*)datamunge_alloc(p.iterations * entries * sizeof(double));
      out->after = (double*)datamunge_alloc(p.iterations * entries * sizeof(double));
      out->influence = (double*)datamunge_alloc(p.iterations * units * sizeof(double));
      if (!out->steps || !out->before || !out->after || !out->influence) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
        goto done;
      }
    }
  }
  out->model = plan.initial;
  plan.initial.weights = NULL;
  double* weights = out->model.weights;
  for (size_t t = 0; t < p.iterations; ++t) {
    const double* x = data + plan.sample_indices[t] * dim;
    size_t best;
    if ((st = winner(weights, units, dim, x, &best)) != DATAMUNGE_OK) goto done;
    out->distance_terms += entries;
    const size_t br = best / p.cols, bc = best % p.cols;
    const double alpha = plan.learning_rates[t], sigma = plan.radii[t];
    double* influences = NULL;
    if (capture) {
      datamunge_algorithms_SOMStep* s = &out->steps[t];
      s->iteration = t;
      s->sample = plan.sample_indices[t];
      s->winner = best;
      s->learning_rate = alpha;
      s->radius = sigma;
      memcpy(out->before + t * entries, weights, entries * sizeof(double));
      influences = out->influence + t * units;
    }
    for (size_t r = 0; r < p.rows; ++r)
      for (size_t c = 0; c < p.cols; ++c) {
        const size_t k = r * p.cols + c;
        const double dr = (double)r - (double)br, dc = (double)c - (double)bc;
        const double square = 2 * sigma * sigma;
        double influence = square > 0 && isfinite(square)
                               ? exp(-(dr * dr + dc * dc) / square)
                               : exp(-.5 * ((dr / sigma) * (dr / sigma) + (dc / sigma) * (dc / sigma)));
        if (influence < 1e-6) influence = 0;
        if (capture) influences[k] = influence;
        if (!influence) continue;
        const double rate = alpha * influence;
        double* w = weights + k * dim;
        for (size_t i = 0; i < dim; ++i) {
          double value = w[i] + rate * (x[i] - w[i]);
          if (!isfinite(value)) {
            const long double wide = lerp_ld((long double)w[i], (long double)x[i], (long double)rate);
            if (!isfinite(wide) || fabsl(wide) > DBL_MAX) {
              st = datamunge_error(DATAMUNGE_OVERFLOW, "SOM: update range");
              goto done;
            }
            value = (double)wide;
          }
          w[i] = value;
          ++out->coordinate_updates;
        }
      }
    ++out->updates;
    if (capture) {
      memcpy(out->after + t * entries, weights, entries * sizeof(double));
      out->steps_size = t + 1;
    }
  }
done:
  datamunge_algorithms_SOMPlan_free(&plan);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SOMRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_som_quantization_error(const datamunge_algorithms_SelfOrganizingMap* m,
                                                             const double* data, size_t n, double* out) {
  const datamunge_algorithms_SOMOptions o = datamunge_algorithms_SOMOptions_default();
  DATAMUNGE_TRY(datamunge_algorithms_som_check_model(m, o));
  DATAMUNGE_TRY(data_shape(data, n, m->dim, o, 1));
  const size_t units = m->rows * m->cols;
  size_t entries = 0;
  DATAMUNGE_TRY(geometry(units, m->dim, 0, &entries));
  DATAMUNGE_TRY(geometry(n, entries, o.max_scalar_updates, NULL));
  long double total = 0;
  for (size_t s = 0; s < n; ++s) {
    const double* x = data + s * m->dim;
    size_t k;
    double d = 0;
    DATAMUNGE_TRY(winner(m->weights, units, m->dim, x, &k));
    DATAMUNGE_TRY(distance(m->weights + k * m->dim, x, m->dim, &d));
    total += sqrt(d);
  }
  const long double value = n == 0 ? 0 : total / n;
  if (!isfinite(value) || value > DBL_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "SOM: quantization summary range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_som_three_blob_example(double inputs[480], int labels[240], double centers[6]) {
  static const double c[6] = {0, 0, 10, 1, 4, 9};
  if (centers) memcpy(centers, c, sizeof c);
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, 7);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  size_t k = 0;
  for (int b = 0; b < 3; ++b)
    for (int i = 0; i < 80; ++i, ++k) {
      double jx, jy;
      DATAMUNGE_TRY(datamunge_random_normal_scaled(&src, 0, .4, &jx));
      DATAMUNGE_TRY(datamunge_random_normal_scaled(&src, 0, .4, &jy));
      inputs[2 * k] = c[2 * b] + jx;
      inputs[2 * k + 1] = c[2 * b + 1] + jy;
      labels[k] = b;
    }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_SelfOrganizingMap_free(datamunge_algorithms_SelfOrganizingMap* som) {
  if (!som) return;
  datamunge_free(som->weights);
  memset(som, 0, sizeof *som);
}

void datamunge_algorithms_SOMPlan_free(datamunge_algorithms_SOMPlan* plan) {
  if (!plan) return;
  datamunge_algorithms_SelfOrganizingMap_free(&plan->initial);
  datamunge_free(plan->initialization_indices);
  datamunge_free(plan->sample_indices);
  datamunge_free(plan->learning_rates);
  datamunge_free(plan->radii);
  memset(plan, 0, sizeof *plan);
}

void datamunge_algorithms_SOMRun_free(datamunge_algorithms_SOMRun* run) {
  if (!run) return;
  datamunge_algorithms_SelfOrganizingMap_free(&run->model);
  datamunge_free(run->steps);
  datamunge_free(run->before);
  datamunge_free(run->after);
  datamunge_free(run->influence);
  memset(run, 0, sizeof *run);
}
