/** @file mean_shift.c
 *  @brief Gaussian density ascent and clustering by converged endpoints (see mean_shift.h).
 */
#include <datamunge/stats/mean_shift.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef long double ld;

static const ld kPiL = 3.141592653589793238462643383279502884L; /* std::numbers::pi_v<long double> */

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

/** @brief Observation (i, j). */
static double at(datamunge_cmat_f64 x, size_t i, size_t j) {
  return x.data[(ptrdiff_t)i * x.row_stride + (ptrdiff_t)j * x.col_stride];
}

/** @brief Euclidean distance between observation @p row and @p point (iterated hypot). */
static ld distance_row(datamunge_cmat_f64 data, size_t row, const ld* point) {
  ld value = 0;
  for (size_t j = 0; j < data.cols; ++j) value = hypotl(value, (ld)at(data, row, j) - point[j]);
  return value;
}

/** @brief Euclidean separation of two iterates. */
static ld distance_points(const ld* a, const ld* b, size_t d) {
  ld value = 0;
  for (size_t j = 0; j < d; ++j) value = hypotl(value, a[j] - b[j]);
  return value;
}

/** @brief Gaussian weights at @p point (shifted by the closest sample) into @p weights;
 *         log of the unnormalized kernel sum into @p log_mass. */
static datamunge_status evaluate(datamunge_cmat_f64 obs, const ld* point, ld h, ld* weights, ld* log_mass) {
  ld minimum = INFINITY;
  for (size_t i = 0; i < obs.rows; ++i) {
    const ld radius = distance_row(obs, i, point) / h;
    weights[i] = radius;
    minimum = radius < minimum ? radius : minimum; /* std::min(minimum, radius) */
  }
  if (!isfinite(minimum))
    return datamunge_error(DATAMUNGE_OVERFLOW, "mean shift: every standardized kernel distance overflowed");
  ld mass = 0;
  for (size_t i = 0; i < obs.rows; ++i) {
    /* Difference of squares avoids cancellation when the smallest distance is large. */
    weights[i] = weights[i] == minimum ? 1 : expl(-.5L * (weights[i] - minimum) * (weights[i] + minimum));
    mass += weights[i];
  }
  for (size_t i = 0; i < obs.rows; ++i) weights[i] /= mass;
  *log_mass = -.5L * minimum * minimum + logl(mass);
  return DATAMUNGE_OK;
}

/** @brief Gaussian posterior mean shift about @p point into @p shift. */
static void displacement(datamunge_cmat_f64 data, const ld* point, const ld* weights, ld* shift) {
  const size_t d = data.cols;
  for (size_t j = 0; j < d; ++j) shift[j] = 0;
  for (size_t i = 0; i < data.rows; ++i)
    if (weights[i] > 0)
      for (size_t j = 0; j < d; ++j) shift[j] += weights[i] * ((ld)at(data, i, j) - point[j]);
}

/** @brief A direction of positive log-density curvature at a stationary point, if any
 *         (@p found = false otherwise). */
static datamunge_status uphill_direction(datamunge_cmat_f64 data, const ld* point, const ld* weights,
                                         const ld* shift, ld h, ld* direction, bool* found) {
  const size_t d = data.cols;
  const ld threshold = 1 + 1e-9L;
  *found = false;
  ld trace = 0;
  for (size_t i = 0; i < data.rows; ++i)
    if (weights[i] > 0) {
      const ld radius = distance_row(data, i, point) / h;
      trace += (weights[i] * radius) * radius;
    }
  if (!(trace > threshold)) return DATAMUNGE_OK;
  if (d > ((size_t)PTRDIFF_MAX / sizeof(ld)) / d)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "mean shift: curvature exceeds dense storage capacity");
  datamunge_status st = DATAMUNGE_OK;
  ld* second_moment = (ld*)datamunge_alloc(d * d * sizeof(ld));
  ld* offset = (ld*)datamunge_alloc(d * sizeof(ld));
  ld* values = (ld*)datamunge_alloc(d * sizeof(ld));
  ld* vectors = (ld*)datamunge_alloc(d * d * sizeof(ld));
  if (!second_moment || !offset || !values || !vectors) {
    st = no_memory();
    goto done;
  }
  for (size_t q = 0; q < d * d; ++q) second_moment[q] = 0;
  for (size_t i = 0; i < data.rows; ++i)
    if (weights[i] > 0) {
      const ld root = sqrtl(weights[i]);
      for (size_t j = 0; j < d; ++j) offset[j] = root * (((ld)at(data, i, j) - point[j]) / h);
      for (size_t j = 0; j < d; ++j)
        for (size_t k = j; k < d; ++k) second_moment[j * d + k] += offset[j] * offset[k];
    }
  for (size_t j = 0; j < d; ++j)
    for (size_t k = j; k < d; ++k) second_moment[j * d + k] -= (shift[j] / h) * (shift[k] / h);
  if ((st = datamunge_linalg_symmetric_eigen_ld(datamunge_cmat_ld_of(second_moment, d, d), values,
                                                datamunge_mat_ld_of(vectors, d, d))) != DATAMUNGE_OK)
    goto done;
  if (values[0] <= threshold) goto done;
  {
    size_t largest = 0; /* first element of largest |x| */
    for (size_t j = 0; j < d; ++j) {
      direction[j] = vectors[j * d];
      if (fabsl(direction[largest]) < fabsl(direction[j])) largest = j;
    }
    if (direction[largest] < 0)
      for (size_t j = 0; j < d; ++j) direction[j] = -direction[j];
    *found = true;
  }
done:
  datamunge_free(second_moment);
  datamunge_free(offset);
  datamunge_free(values);
  datamunge_free(vectors);
  return st;
}

/** @brief Working buffers shared by every trajectory. */
typedef struct Work {
  ld* weights;   /* n */
  ld* shift;     /* d */
  ld* direction; /* d */
  ld* candidate; /* d */
} Work;

/** @brief Escapes a stationary non-maximum by a higher-density perturbation (@p moved). */
static datamunge_status perturb(datamunge_cmat_f64 data, ld* point, const ld* direction, ld h, ld current, Work* w,
                                bool* moved) {
  const size_t d = data.cols;
  *moved = false;
  for (ld step = .25L; step >= 1e-6L; step *= .5L)
    for (int s = 0; s < 2; ++s) {
      const int sign = s == 0 ? 1 : -1;
      for (size_t j = 0; j < d; ++j) w->candidate[j] = point[j] + sign * step * h * direction[j];
      ld log_mass = 0;
      datamunge_status st = evaluate(data, w->candidate, h, w->weights, &log_mass);
      if (st != DATAMUNGE_OK) return st;
      if (log_mass > current) {
        memcpy(point, w->candidate, d * sizeof(ld));
        *moved = true;
        return DATAMUNGE_OK;
      }
    }
  return DATAMUNGE_OK;
}

/** @brief Follows the mean shift from observation @p seed; fills @p point, @p log_mass,
 *         @p updates and @p converged. */
static datamunge_status follow(datamunge_cmat_f64 data, size_t seed, ld h,
                               const datamunge_stats_MeanShiftOptions* options, Work* w, ld* point, ld* log_mass,
                               size_t* updates, bool* converged) {
  const size_t d = data.cols;
  for (size_t j = 0; j < d; ++j) point[j] = at(data, seed, j);
  *updates = 0;
  *converged = false;
  *log_mass = 0;
  for (;;) {
    datamunge_status st = evaluate(data, point, h, w->weights, log_mass);
    if (st != DATAMUNGE_OK) return st;
    displacement(data, point, w->weights, w->shift);
    ld norm = 0;
    for (size_t j = 0; j < d; ++j) norm = hypotl(norm, w->shift[j]);
    if (norm / h <= options->tolerance) {
      bool found = false;
      if ((st = uphill_direction(data, point, w->weights, w->shift, h, w->direction, &found)) != DATAMUNGE_OK)
        return st;
      if (!found) {
        *converged = true;
        break;
      }
      if (*updates == options->max_iterations) break;
      bool moved = false;
      if ((st = perturb(data, point, w->direction, h, *log_mass, w, &moved)) != DATAMUNGE_OK) return st;
      if (!moved) break;
    } else {
      if (*updates == options->max_iterations) break;
      for (size_t j = 0; j < d; ++j) point[j] += w->shift[j];
    }
    ++*updates;
  }
  return DATAMUNGE_OK;
}

/** @brief Converts a mode coordinate or log density to a finite double. */
static datamunge_status report_value(ld value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "mean shift: output exceeds finite reporting range");
  *out = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Whether endpoint a ranks before b: (converged, log_mass) compared descending. */
static int ranks_before(const uint8_t* converged, const ld* log_mass, size_t a, size_t b) {
  if (converged[a] != converged[b]) return converged[b] < converged[a];
  return log_mass[b] < log_mass[a];
}

/** @brief Stable merge sort of @p order by ranks_before. */
static void merge_sort(size_t* order, size_t* tmp, size_t n, const uint8_t* converged, const ld* log_mass) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = ranks_before(converged, log_mass, order[j], order[i]) ? order[j++] : order[i++];
      while (i < mid) tmp[k++] = order[i++];
      while (j < hi) tmp[k++] = order[j++];
    }
    memcpy(order, tmp, n * sizeof(size_t));
  }
}

void datamunge_stats_MeanShiftFit_free(datamunge_stats_MeanShiftFit* fit) {
  if (!fit) return;
  datamunge_free(fit->modes);
  datamunge_free(fit->log_density);
  datamunge_free(fit->labels);
  datamunge_free(fit->converged);
  datamunge_free(fit->iterations);
  memset(fit, 0, sizeof *fit);
}

datamunge_status datamunge_stats_fit_mean_shift(datamunge_cmat_f64 observations, double bandwidth,
                                                const datamunge_stats_MeanShiftOptions* options,
                                                datamunge_stats_MeanShiftFit* out) {
  memset(out, 0, sizeof *out);
  const size_t n = observations.rows, d = observations.cols;
  int finite = 1;
  for (size_t i = 0; i < n && finite; ++i)
    for (size_t j = 0; j < d && finite; ++j) finite = isfinite(at(observations, i, j));
  if (n == 0 || d == 0 || !(bandwidth > 0) || !isfinite(bandwidth) || options->max_iterations == 0 ||
      !(options->tolerance > 0 && options->tolerance < 1) || !(options->merge_tolerance >= 0) ||
      !isfinite(options->merge_tolerance) || !finite)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "mean shift: invalid observations, bandwidth or tolerances");
  datamunge_status st = DATAMUNGE_OK;
  Work w;
  w.weights = (ld*)datamunge_alloc(n * sizeof(ld));
  w.shift = (ld*)datamunge_alloc(d * sizeof(ld));
  w.direction = (ld*)datamunge_alloc(d * sizeof(ld));
  w.candidate = (ld*)datamunge_alloc(d * sizeof(ld));
  ld* points = n <= SIZE_MAX / sizeof(ld) / d ? (ld*)datamunge_alloc(n * d * sizeof(ld)) : NULL;
  ld* log_mass = (ld*)datamunge_alloc(n * sizeof(ld));
  size_t* order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* representatives = (size_t*)datamunge_alloc(n * sizeof(size_t));
  out->n = n;
  out->dimension = d;
  out->labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
  out->converged = (uint8_t*)datamunge_alloc(n);
  out->iterations = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!w.weights || !w.shift || !w.direction || !w.candidate || !points || !log_mass || !order || !tmp ||
      !representatives || !out->labels || !out->converged || !out->iterations) {
    st = no_memory();
    goto done;
  }
  for (size_t i = 0; i < n; ++i) {
    bool converged = false;
    if ((st = follow(observations, i, bandwidth, options, &w, points + i * d, &log_mass[i], &out->iterations[i],
                     &converged)) != DATAMUNGE_OK)
      goto done;
    out->converged[i] = converged;
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort(order, tmp, n, out->converged, log_mass);
  size_t count = 0;
  for (size_t q = 0; q < n; ++q) {
    const size_t seed = order[q];
    size_t closest = count;
    ld separation = options->merge_tolerance;
    for (size_t j = 0; j < count; ++j) {
      const ld current = distance_points(points + seed * d, points + representatives[j] * d, d) / bandwidth;
      if (current <= separation && (closest == count || current < separation)) {
        closest = j;
        separation = current;
      }
    }
    out->labels[seed] = closest;
    if (closest == count) representatives[count++] = seed;
  }
  out->mode_count = count;
  out->modes = (double*)datamunge_alloc(count * d * sizeof(double));
  out->log_density = (double*)datamunge_alloc(count * sizeof(double));
  if (!out->modes || !out->log_density) {
    st = no_memory();
    goto done;
  }
  {
    /* Stage the three libm calls before combining their extended-precision values. */
    const ld sample_count = (ld)n, width = bandwidth;
    const ld log_count = logl(sample_count);
    const ld log_width = logl(width);
    const ld log_circle = logl(2 * kPiL);
    const ld normalizer = log_count + d * (log_width + .5L * log_circle);
    for (size_t i = 0; i < count; ++i) {
      const size_t r = representatives[i];
      for (size_t j = 0; j < d; ++j)
        if ((st = report_value(points[r * d + j], &out->modes[i * d + j])) != DATAMUNGE_OK) goto done;
      if ((st = report_value(log_mass[r] - normalizer, &out->log_density[i])) != DATAMUNGE_OK) goto done;
    }
  }
done:
  datamunge_free(w.weights);
  datamunge_free(w.shift);
  datamunge_free(w.direction);
  datamunge_free(w.candidate);
  datamunge_free(points);
  datamunge_free(log_mass);
  datamunge_free(order);
  datamunge_free(tmp);
  datamunge_free(representatives);
  if (st != DATAMUNGE_OK) datamunge_stats_MeanShiftFit_free(out);
  return st;
}
