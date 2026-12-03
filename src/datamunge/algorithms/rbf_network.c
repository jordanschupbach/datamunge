/** @file rbf_network.c
 *  @brief Lloyd placement, Gaussian design and widened ridge normal-system readout (see
 *         rbf_network.h). */
#include <datamunge/algorithms/rbf_network.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <math.h>
#include <string.h>

static datamunge_status rbf_oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "RBF: out of memory"); }

static datamunge_status rbf_narrow(long double x, double* out) {
  const double value = (double)x;
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "RBF: finite scalar range");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Allocation of count elements of elem bytes (at least one byte). */
static void* rbf_alloc(size_t count, size_t elem) {
  if (count && count > SIZE_MAX / elem) return NULL;
  return datamunge_calloc(count ? count : 1, elem);
}

/** @brief Distance policy, history admission and capture state. */
typedef struct rbf_work {
  const datamunge_algorithms_RBFTrainingOptions* o;
  datamunge_algorithms_RBFTrainingRun* run;
  bool capture;
  size_t retained;
} rbf_work;

static datamunge_status rbf_admit(rbf_work* w, size_t count) {
  if (!w->capture) return DATAMUNGE_OK;
  if (count > SIZE_MAX - w->retained ||
      (w->o->max_trace_entries && (w->retained > w->o->max_trace_entries || count > w->o->max_trace_entries - w->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: history policy");
  w->retained += count;
  return DATAMUNGE_OK;
}

/** @brief Counted widened squared distance over d coordinates. */
static datamunge_status rbf_distance(rbf_work* w, const double* a, const double* b, size_t d, long double* out) {
  datamunge_algorithms_RBFTrainingRun* run = w->run;
  if (run->distance_tests == SIZE_MAX || (w->o->max_distance_tests && run->distance_tests >= w->o->max_distance_tests))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: distance policy");
  ++run->distance_tests;
  long double value = 0;
  for (size_t i = 0; i < d; ++i) {
    const long double delta = (long double)a[i] - b[i];
    value += delta * delta;
  }
  if (!isfinite(value)) return datamunge_error(DATAMUNGE_OVERFLOW, "RBF: distance range");
  *out = value;
  return DATAMUNGE_OK;
}

static datamunge_status rbf_validate(const double* const* rows, const size_t* widths, size_t n, const double* y,
                                     double ridge, double width, const datamunge_algorithms_RBFTrainingOptions* o,
                                     size_t* dim) {
  if (n == 0 || widths[0] == 0 || !isfinite(ridge) || ridge < 0 || !isfinite(width))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF: shape/ridge/width");
  const size_t d = widths[0];
  if ((o->max_points && n > o->max_points) || (o->max_dimensions && d > o->max_dimensions))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: input policy");
  for (size_t i = 0; i < n; ++i) {
    if (widths[i] != d || !isfinite(y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF: row/target");
    for (size_t j = 0; j < d; ++j)
      if (!isfinite(rows[i][j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF: coordinate");
  }
  *dim = d;
  return DATAMUNGE_OK;
}

/** @brief Partial-pivot elimination on the m x m system (row-major); writes m coefficients. */
static datamunge_status rbf_solve(long double* matrix, long double* rhs, size_t n, double* result) {
  for (size_t column = 0; column < n; ++column) {
    size_t pivot = column;
    for (size_t row = column + 1; row < n; ++row)
      if (fabsl(matrix[row * n + column]) > fabsl(matrix[pivot * n + column])) pivot = row;
    if (matrix[pivot * n + column] == 0) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "RBF: singular normal system");
    if (pivot != column) {
      for (size_t j = 0; j < n; ++j) {
        const long double t = matrix[pivot * n + j];
        matrix[pivot * n + j] = matrix[column * n + j];
        matrix[column * n + j] = t;
      }
      const long double t = rhs[pivot];
      rhs[pivot] = rhs[column];
      rhs[column] = t;
    }
    for (size_t row = column + 1; row < n; ++row) {
      const long double factor = matrix[row * n + column] / matrix[column * n + column];
      for (size_t j = column; j < n; ++j) matrix[row * n + j] -= factor * matrix[column * n + j];
      rhs[row] -= factor * rhs[column];
    }
  }
  for (size_t i = n; i-- > 0;) {
    long double value = rhs[i];
    for (size_t j = i + 1; j < n; ++j) value -= matrix[i * n + j] * result[j];
    DATAMUNGE_TRY(rbf_narrow(value / matrix[i * n + i], &result[i]));
  }
  return DATAMUNGE_OK;
}

/** @brief Gaussian design and ridge readout for the centers already in w->run->model. */
static datamunge_status rbf_readout(const double* const* rows, size_t n, const double* y, double ridge, double width,
                                    rbf_work* w) {
  datamunge_algorithms_RBFNetwork* net = &w->run->model;
  const size_t k = net->count, d = net->dimension, m = k + 1;
  long double sigma = width;
  if (width <= 0) {
    long double largest = 0;
    for (size_t a = 0; a < k; ++a)
      for (size_t b = a + 1; b < k; ++b) {
        long double d2 = 0;
        DATAMUNGE_TRY(rbf_distance(w, net->centers + a * d, net->centers + b * d, d, &d2));
        const long double r = sqrtl(d2);
        if (largest < r) largest = r; /* std::max */
      }
    sigma = k > 1 && largest > 0 ? largest / sqrtl(2.L * k) : 1;
  }
  DATAMUNGE_TRY(rbf_narrow(sigma, &net->width));
  if (net->width <= 0) return datamunge_error(DATAMUNGE_OVERFLOW, "RBF: width underflow");
  if (m > SIZE_MAX / m || n > SIZE_MAX / m) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: matrix capacity");
  const size_t cells = n * m + m * m;
  if (cells < n * m || (w->o->max_matrix_entries && cells > w->o->max_matrix_entries))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: matrix policy");
  double* phi = (double*)rbf_alloc(n * m, sizeof(double));
  long double* normal = (long double*)rbf_alloc(m * m, sizeof(long double));
  long double* rhs = (long double*)rbf_alloc(m, sizeof(long double));
  double* coef = (double*)rbf_alloc(m, sizeof(double));
  datamunge_status st = (phi && normal && rhs && coef) ? DATAMUNGE_OK : rbf_oom();
  for (size_t i = 0; i < n && st == DATAMUNGE_OK; ++i) {
    phi[i * m] = 1;
    for (size_t j = 0; j < k; ++j) {
      long double d2 = 0;
      if ((st = rbf_distance(w, rows[i], net->centers + j * d, d, &d2)) != DATAMUNGE_OK) break;
      if ((st = rbf_narrow(expl(-.5L * (d2 / sigma) / sigma), &phi[i * m + j + 1])) != DATAMUNGE_OK) break;
    }
  }
  if (st == DATAMUNGE_OK) {
    for (size_t a = 0; a < m; ++a) {
      for (size_t b = 0; b < m; ++b) {
        long double sum = 0;
        for (size_t i = 0; i < n; ++i) sum += (long double)phi[i * m + a] * phi[i * m + b];
        normal[a * m + b] = sum + (a == b ? ridge : 0);
      }
      for (size_t i = 0; i < n; ++i) rhs[a] += (long double)phi[i * m + a] * y[i];
    }
  }
  if (st == DATAMUNGE_OK && w->capture) {
    datamunge_algorithms_RBFTrainingRun* run = w->run;
    if (cells == SIZE_MAX || m > SIZE_MAX - cells - 1) st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: history capacity");
    else st = rbf_admit(w, cells + m + 1);
    if (st == DATAMUNGE_OK) {
      run->design = phi;
      phi = NULL;
      run->normal_matrix = (double*)rbf_alloc(m * m, sizeof(double));
      run->rhs = (double*)rbf_alloc(m, sizeof(double));
      if (!run->normal_matrix || !run->rhs) st = rbf_oom();
      for (size_t i = 0; i < m && st == DATAMUNGE_OK; ++i) {
        if ((st = rbf_narrow(rhs[i], &run->rhs[i])) != DATAMUNGE_OK) break;
        for (size_t j = 0; j < m; ++j)
          if ((st = rbf_narrow(normal[i * m + j], &run->normal_matrix[i * m + j])) != DATAMUNGE_OK) break;
      }
    }
  }
  if (st == DATAMUNGE_OK) st = rbf_solve(normal, rhs, m, coef);
  if (st == DATAMUNGE_OK) {
    net->bias = coef[0];
    net->weights = (double*)rbf_alloc(k, sizeof(double));
    if (!net->weights) st = rbf_oom();
    else if (k) memcpy(net->weights, coef + 1, k * sizeof(double));
  }
  datamunge_free(phi);
  datamunge_free(normal);
  datamunge_free(rhs);
  datamunge_free(coef);
  return st;
}

static datamunge_status rbf_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

/** @brief Grows a pass array to hold @p passes blocks of @p block elements. */
static datamunge_status rbf_pass_grow(void** p, size_t passes, size_t block, size_t elem) {
  if (block && passes > SIZE_MAX / block / elem) return rbf_oom();
  const size_t bytes = passes * block * elem;
  void* q = datamunge_realloc(*p, bytes ? bytes : 1);
  if (!q) return rbf_oom();
  *p = q;
  return DATAMUNGE_OK;
}

static datamunge_status rbf_lloyd(const double* const* rows, size_t n, size_t d, size_t iterations, rbf_work* w) {
  datamunge_algorithms_RBFTrainingRun* run = w->run;
  double* centers = run->model.centers;
  const size_t k = run->model.count;
  long double* sums = (long double*)rbf_alloc(k * d, sizeof(long double));
  size_t* counts = (size_t*)rbf_alloc(k, sizeof(size_t));
  datamunge_status st = (sums && counts) ? DATAMUNGE_OK : rbf_oom();
  for (size_t iteration = 0; iteration < iterations && st == DATAMUNGE_OK; ++iteration) {
    const size_t p = run->pass_count;
    if (w->capture) {
      if (k * d > (SIZE_MAX - n - k - 1) / 2) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: pass history capacity");
        break;
      }
      if ((st = rbf_admit(w, 2 * k * d + n + k + 1)) != DATAMUNGE_OK) break;
      if ((st = rbf_pass_grow((void**)&run->pass_before, p + 1, k * d, sizeof(double))) != DATAMUNGE_OK) break;
      if ((st = rbf_pass_grow((void**)&run->pass_after, p + 1, k * d, sizeof(double))) != DATAMUNGE_OK) break;
      if ((st = rbf_pass_grow((void**)&run->pass_assignments, p + 1, n, sizeof(size_t))) != DATAMUNGE_OK) break;
      if ((st = rbf_pass_grow((void**)&run->pass_counts, p + 1, k, sizeof(size_t))) != DATAMUNGE_OK) break;
      memcpy(run->pass_before + p * k * d, centers, k * d * sizeof(double));
    }
    for (size_t i = 0; i < k * d; ++i) sums[i] = 0;
    for (size_t j = 0; j < k; ++j) counts[j] = 0;
    for (size_t r = 0; r < n && st == DATAMUNGE_OK; ++r) {
      const double* x = rows[r];
      size_t best = 0;
      long double distance = (long double)INFINITY;
      for (size_t j = 0; j < k; ++j) {
        long double candidate = 0;
        if ((st = rbf_distance(w, x, centers + j * d, d, &candidate)) != DATAMUNGE_OK) break;
        if (candidate < distance) {
          distance = candidate;
          best = j;
        }
      }
      if (st != DATAMUNGE_OK) break;
      for (size_t i = 0; i < d; ++i) sums[best * d + i] += x[i];
      ++counts[best];
      if (w->capture) run->pass_assignments[p * n + r] = best;
    }
    for (size_t j = 0; j < k && st == DATAMUNGE_OK; ++j)
      if (counts[j])
        for (size_t i = 0; i < d; ++i)
          if ((st = rbf_narrow(sums[j * d + i] / counts[j], &centers[j * d + i])) != DATAMUNGE_OK) break;
    if (st == DATAMUNGE_OK && w->capture) {
      memcpy(run->pass_counts + p * k, counts, k * sizeof(size_t));
      memcpy(run->pass_after + p * k * d, centers, k * d * sizeof(double));
      run->pass_count = p + 1;
    }
  }
  datamunge_free(sums);
  datamunge_free(counts);
  return st;
}

void datamunge_algorithms_RBFNetwork_free(datamunge_algorithms_RBFNetwork* model) {
  if (!model) return;
  datamunge_free(model->centers);
  datamunge_free(model->weights);
  memset(model, 0, sizeof *model);
  model->width = 1;
}

void datamunge_algorithms_RBFTrainingRun_free(datamunge_algorithms_RBFTrainingRun* run) {
  if (!run) return;
  datamunge_algorithms_RBFNetwork_free(&run->model);
  datamunge_free(run->initial_centers);
  datamunge_free(run->pass_before);
  datamunge_free(run->pass_assignments);
  datamunge_free(run->pass_counts);
  datamunge_free(run->pass_after);
  datamunge_free(run->design);
  datamunge_free(run->normal_matrix);
  datamunge_free(run->rhs);
  memset(run, 0, sizeof *run);
  run->model.width = 1;
}

static datamunge_status rbf_train_inner(const double* const* rows, size_t n, size_t d, const double* y, size_t k,
                                        double ridge, double width, size_t iterations, uint64_t seed, rbf_work* w) {
  datamunge_algorithms_RBFTrainingRun* run = w->run;
  run->model.centers = (double*)rbf_alloc(k * d, sizeof(double));
  if (!run->model.centers) return rbf_oom();
  run->model.count = k;
  run->model.dimension = d;
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(rbf_mt_next, &mt);
  for (size_t j = 0; j < k; ++j) {
    uint64_t pick = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&src, 0, n - 1, &pick));
    memcpy(run->model.centers + j * d, rows[pick], d * sizeof(double));
  }
  if (w->capture) {
    DATAMUNGE_TRY(rbf_admit(w, k * d + 1));
    run->initial_centers = (double*)rbf_alloc(k * d, sizeof(double));
    if (!run->initial_centers) return rbf_oom();
    memcpy(run->initial_centers, run->model.centers, k * d * sizeof(double));
  }
  if (k) DATAMUNGE_TRY(rbf_lloyd(rows, n, d, iterations, w));
  return rbf_readout(rows, n, y, ridge, width, w);
}

datamunge_status datamunge_algorithms_rbf_train(const double* const* rows, const size_t* widths, size_t n,
                                                const double* y, size_t requested, double ridge, double width,
                                                size_t iterations, uint64_t seed,
                                                const datamunge_algorithms_RBFTrainingOptions* o, bool capture,
                                                datamunge_algorithms_RBFTrainingRun* out) {
  memset(out, 0, sizeof *out);
  out->model.width = 1;
  size_t d = 0;
  DATAMUNGE_TRY(rbf_validate(rows, widths, n, y, ridge, width, o, &d));
  const size_t k = requested < n ? requested : n;
  if ((o->max_centers && k > o->max_centers) || (o->max_iterations && iterations > o->max_iterations) ||
      k > SIZE_MAX / d)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF: center/iteration policy");
  out->observations = n;
  rbf_work w = {o, out, capture, 0};
  const datamunge_status st = rbf_train_inner(rows, n, d, y, k, ridge, width, iterations, seed, &w);
  if (st != DATAMUNGE_OK) datamunge_algorithms_RBFTrainingRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_rbf_fit_output(const double* const* rows, const size_t* widths, size_t n,
                                                     const double* y, const double* const* centers,
                                                     const size_t* center_widths, size_t center_count, double width,
                                                     double ridge, const datamunge_algorithms_RBFTrainingOptions* o,
                                                     datamunge_algorithms_RBFNetwork* out) {
  memset(out, 0, sizeof *out);
  out->width = 1;
  size_t d = 0;
  DATAMUNGE_TRY(rbf_validate(rows, widths, n, y, ridge, width, o, &d));
  if (width <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF fixed output: positive width required");
  if (o->max_centers && center_count > o->max_centers)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "RBF fixed output: center policy");
  for (size_t j = 0; j < center_count; ++j) {
    if (center_widths[j] != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF fixed output: center dimension");
    for (size_t i = 0; i < d; ++i)
      if (!isfinite(centers[j][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF fixed output: nonfinite center");
  }
  datamunge_algorithms_RBFTrainingRun run;
  memset(&run, 0, sizeof run);
  if (center_count && d > SIZE_MAX / center_count) return rbf_oom();
  run.model.centers = (double*)rbf_alloc(center_count * d, sizeof(double));
  if (!run.model.centers) return rbf_oom();
  for (size_t j = 0; j < center_count; ++j) memcpy(run.model.centers + j * d, centers[j], d * sizeof(double));
  run.model.count = center_count;
  run.model.dimension = d;
  rbf_work w = {o, &run, false, 0};
  const datamunge_status st = rbf_readout(rows, n, y, ridge, width, &w);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_RBFTrainingRun_free(&run);
    return st;
  }
  *out = run.model;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_rbf_predict(const double* const* centers, const size_t* center_widths,
                                                  size_t center_count, const double* weights, size_t weight_count,
                                                  double width, double bias, const double* x, size_t d, double* out) {
  if (d == 0 || !isfinite(width) || width <= 0 || !isfinite(bias) || weight_count != center_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF predict: model/input shape");
  for (size_t i = 0; i < d; ++i)
    if (!isfinite(x[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF predict: input");
  for (size_t j = 0; j < center_count; ++j) {
    if (center_widths[j] != d || !isfinite(weights[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF predict: center/weight shape");
    for (size_t i = 0; i < d; ++i)
      if (!isfinite(centers[j][i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "RBF predict: center");
  }
  datamunge_algorithms_RBFTrainingOptions o;
  memset(&o, 0, sizeof o);
  datamunge_algorithms_RBFTrainingRun run;
  memset(&run, 0, sizeof run);
  rbf_work w = {&o, &run, false, 0};
  long double value = bias;
  for (size_t j = 0; j < center_count; ++j) {
    long double d2 = 0;
    DATAMUNGE_TRY(rbf_distance(&w, x, centers[j], d, &d2));
    value += weights[j] * expl(-.5L * (d2 / width) / width);
  }
  return rbf_narrow(value, out);
}

datamunge_status datamunge_algorithms_rbf_example_data(uint64_t seed, double* input, double* target, double* grid,
                                                       double* truth) {
  const double pi = 3.141592653589793; /* std::numbers::pi */
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source src = datamunge_random_source(rbf_mt_next, &mt);
  for (int i = 0; i <= 60; ++i) {
    const double x = 2 * pi * i / 60;
    double noise = 0;
    DATAMUNGE_TRY(datamunge_random_normal_scaled(&src, 0, .15, &noise));
    input[i] = x;
    target[i] = sin(x) + sin(3 * x) / 3 + noise;
  }
  for (int i = 0; i <= 200; ++i) {
    const double x = 2 * pi * i / 200;
    grid[i] = x;
    truth[i] = sin(x) + sin(3 * x) / 3;
  }
  return DATAMUNGE_OK;
}
