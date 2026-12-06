/** @file generators.c
 *  @brief Native Swiss-roll geometry and seeded two-class benchmarks. */
#include "generators_impl.h"

#include <datamunge/random/random.h>
#include <math.h>
#include <stdbool.h>

/** @brief The same double-precision value of pi used by the C++ generators. */
static const double pi = 0x1.921fb54442d18p+1;

/** @brief Draw a raw Xoshiro word for the library samplers. */
static datamunge_status xoshiro_next(void* engine, uint64_t* value) {
  *value = datamunge_random_Xoshiro256StarStar_next(engine);
  return DATAMUNGE_OK;
}

/** @brief Allocate a column-major matrix whose strides fit ptrdiff_t. */
static datamunge_status make_columns(size_t n, size_t d, datamunge_mat_f64* out) {
  if (d > PTRDIFF_MAX || n > (size_t)PTRDIFF_MAX / sizeof(double) / d)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "dataset column capacity exceeded");
  double* data = n ? datamunge_alloc(n * d * sizeof *data) : NULL;
  if (n && !data) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate dataset columns");
  *out = (datamunge_mat_f64){data, n, d, 1, (ptrdiff_t)n};
  return DATAMUNGE_OK;
}

/** @brief Adapt the library uniform sampler to the roll's distribution callback. */
static datamunge_status unit_uniform(void* state, double* value) {
  return datamunge_random_uniform01(state, value);
}

/** @brief Adapt the library standard-normal sampler to the roll's distribution callback. */
static datamunge_status standard_normal(void* state, double* value) {
  return datamunge_random_normal(state, value);
}

/** @brief Generate intrinsic coordinates before drawing any noise, in historical order. */
static datamunge_status roll_values(
    datamunge_mat_f64 out, double noise, bool historical_mt, datamunge_datasets_SwissRollDraw uniform,
    datamunge_datasets_SwissRollDraw normal, void* state) {
  for (size_t i = 0; i < out.rows; ++i) {
    double u, v;
    DATAMUNGE_TRY(uniform(state, &u));
    DATAMUNGE_TRY(uniform(state, &v));
    *datamunge_mat_f64_at(out, i, 3) = 1.5 * pi * (1.0 + 2.0 * u);
    *datamunge_mat_f64_at(out, i, 4) = 21.0 * v;
  }
  for (size_t i = 0; i < out.rows; ++i) {
    const double t = *datamunge_mat_f64_at(out, i, 3);
    double* coordinates[] = {datamunge_mat_f64_at(out, i, 0), datamunge_mat_f64_at(out, i, 1),
                             datamunge_mat_f64_at(out, i, 2)};
    *coordinates[0] = t * cos(t);
    *coordinates[1] = *datamunge_mat_f64_at(out, i, 4);
    *coordinates[2] = t * sin(t);
    if (noise > 0.0) {
      for (size_t col = 0; col < 3; ++col) {
        double offset;
        if (historical_mt) {
          double z;
          DATAMUNGE_TRY(normal(state, &z));
          offset = noise * z;
        } else {
          DATAMUNGE_TRY(datamunge_random_normal_scaled(state, 0.0, noise, &offset));
        }
        *coordinates[col] += offset;
      }
    }
    const double distance = historical_mt ? hypot(1.0, t) : sqrt(1.0 + t * t);
    *datamunge_mat_f64_at(out, i, 5) = 0.5 * (t * distance + asinh(t));
  }
  return DATAMUNGE_OK;
}

/** @brief Allocate a complete roll and transfer ownership only after all draws succeed. */
static datamunge_status make_roll(
    size_t n, double noise, bool historical_mt, datamunge_datasets_SwissRollDraw uniform,
    datamunge_datasets_SwissRollDraw normal, void* state, datamunge_mat_f64* out) {
  datamunge_mat_f64 matrix;
  DATAMUNGE_TRY(make_columns(n, 6, &matrix));
  const datamunge_status status = roll_values(matrix, noise, historical_mt, uniform, normal, state);
  if (status == DATAMUNGE_OK) *out = matrix;
  else datamunge_free(matrix.data);
  return status;
}

datamunge_status datamunge_datasets_swiss_roll(size_t n, double noise, uint64_t seed, datamunge_mat_f64* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: null output");
  *out = (datamunge_mat_f64){0};
  if (!(noise >= 0.0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: noise must be non-negative");
  datamunge_random_Xoshiro256StarStar engine;
  datamunge_random_Xoshiro256StarStar_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_source(xoshiro_next, &engine);
  return make_roll(n, noise, false, unit_uniform, NULL, &source, out);
}

datamunge_status datamunge_datasets_swiss_roll_with_draws(
    size_t n, double noise, datamunge_datasets_SwissRollDraw uniform,
    datamunge_datasets_SwissRollDraw normal, void* state, datamunge_mat_f64* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: null output");
  *out = (datamunge_mat_f64){0};
  if (!isfinite(noise) || noise < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: finite nonnegative noise required");
  if (!uniform || (noise > 0.0 && !normal))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: missing random draw callback");
  return make_roll(n, noise, true, uniform, normal, state, out);
}

datamunge_status datamunge_datasets_swiss_roll_engine(
    size_t n, double noise, uint64_t seed, datamunge_datasets_SwissRollEngine engine, datamunge_mat_f64* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: null output");
  *out = (datamunge_mat_f64){0};
  if (!isfinite(noise) || noise < 0.0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: finite nonnegative noise required");
  if (engine == DATAMUNGE_DATASETS_SWISS_ROLL_XOSHIRO) return datamunge_datasets_swiss_roll(n, noise, seed, out);
  if (engine != DATAMUNGE_DATASETS_SWISS_ROLL_MT19937)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swiss_roll: unknown engine");
  datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&mt);
  return make_roll(n, noise, true, unit_uniform, standard_normal, &source, out);
}

void datamunge_datasets_ClassificationSample_free(datamunge_datasets_ClassificationSample* sample) {
  if (sample) {
    datamunge_free(sample->features.data);
    datamunge_free(sample->labels.data);
    *sample = (datamunge_datasets_ClassificationSample){0};
  }
}

/** @brief Allocate equal-length feature and label buffers. */
static datamunge_status make_sample(size_t n, size_t d, datamunge_datasets_ClassificationSample* out) {
  DATAMUNGE_TRY(make_columns(n, d, &out->features));
  uint8_t* labels = n ? datamunge_alloc(n) : NULL;
  if (n && !labels) {
    datamunge_datasets_ClassificationSample_free(out);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate dataset labels");
  }
  out->labels = datamunge_vec_u8_of(labels, n);
  return DATAMUNGE_OK;
}

/** @brief Mean and variance families for the Gaussian benchmarks. */
typedef enum GaussianLaw {
  TWONORM,   /**< Opposite means, unit variance. */
  THREENORM, /**< Two-component first class, alternating second mean. */
  RINGNORM   /**< Origin-centered wider first class. */
} GaussianLaw;

/** @brief Draw one uniform sample from an infallible built-in engine. */
static double next_uniform(datamunge_random_Source* source) {
  double draw = 0.0;
  (void)datamunge_random_uniform01(source, &draw);
  return draw;
}

/** @brief Generate the two Gaussian classes, preserving the original random draw order. */
static datamunge_status gaussian_benchmark(
    size_t n, size_t d, uint64_t seed, GaussianLaw law, const char* name,
    datamunge_datasets_ClassificationSample* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: null output", name);
  *out = (datamunge_datasets_ClassificationSample){0};
  if (!d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: d must be at least 1", name);
  DATAMUNGE_TRY(make_sample(n, d, out));
  const double a = (law == RINGNORM ? 1.0 : 2.0) / sqrt((double)d);
  datamunge_random_Xoshiro256StarStar engine;
  datamunge_random_Xoshiro256StarStar_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_source(xoshiro_next, &engine);
  for (size_t i = 0; i < n; ++i) {
    const bool one = next_uniform(&source) < 0.5;
    const double sign = next_uniform(&source) < 0.5 ? 1.0 : -1.0;
    out->labels.data[i] = one ? 1 : 2;
    for (size_t j = 0; j < d; ++j) {
      double mean, sd = 1.0;
      if (law == TWONORM) mean = one ? a : -a;
      else if (law == THREENORM) mean = one ? sign * a : (j % 2 == 0 ? a : -a);
      else {
        mean = one ? 0.0 : a;
        sd = one ? 2.0 : 1.0;
      }
      const datamunge_status status = datamunge_random_normal_scaled(
          &source, mean, sd, datamunge_mat_f64_at(out->features, i, j));
      if (status != DATAMUNGE_OK) {
        datamunge_datasets_ClassificationSample_free(out);
        return status;
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_twonorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out) {
  return gaussian_benchmark(n, d, seed, TWONORM, "twonorm", out);
}

datamunge_status datamunge_datasets_threenorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out) {
  return gaussian_benchmark(n, d, seed, THREENORM, "threenorm", out);
}

datamunge_status datamunge_datasets_ringnorm(
    size_t n, size_t d, uint64_t seed, datamunge_datasets_ClassificationSample* out) {
  return gaussian_benchmark(n, d, seed, RINGNORM, "ringnorm", out);
}

datamunge_status datamunge_datasets_circle(
    size_t n, size_t d, double flip, uint64_t seed, datamunge_datasets_ClassificationSample* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle: null output");
  *out = (datamunge_datasets_ClassificationSample){0};
  if (d == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle: d must be at least 1");
  if (!(flip >= 0.0 && flip <= 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "circle: flip must be in [0, 1]");
  DATAMUNGE_TRY(make_sample(n, d, out));
  const double dd = (double)d;
  const double log_r = ((dd - 1.0) * log(2.0) + lgamma(dd / 2.0 + 1.0) - dd / 2.0 * log(pi)) / dd;
  const double radius_squared = exp(2.0 * log_r);
  datamunge_random_Xoshiro256StarStar engine;
  datamunge_random_Xoshiro256StarStar_seed(&engine, seed);
  datamunge_random_Source source = datamunge_random_source(xoshiro_next, &engine);
  for (size_t i = 0; i < n; ++i) {
    double squared = 0.0;
    for (size_t j = 0; j < d; ++j) {
      const double coordinate = -1.0 + 2.0 * next_uniform(&source);
      *datamunge_mat_f64_at(out->features, i, j) = coordinate;
      squared += coordinate * coordinate;
    }
    bool inside = squared < radius_squared;
    if (next_uniform(&source) < flip) inside = !inside;
    out->labels.data[i] = inside ? 1 : 2;
  }
  return DATAMUNGE_OK;
}
