/** @file random.c
 *  @brief Seeded scalar draws and typed packed-buffer samplers. */
#include "random_impl.h"
#include "dtype_impl.h"

#include <datamunge/base/alloc.h>

void datamunge_nn_Generator_seed(datamunge_nn_Generator* generator, uint64_t seed) {
  datamunge_random_Xoshiro256StarStar_seed(&generator->engine, seed);
  generator->has_spare = false;
  generator->spare = 0.0;
}

uint64_t datamunge_nn_Generator_next_u64(datamunge_nn_Generator* generator) {
  return datamunge_random_xoshiro_next_inline(&generator->engine);
}

double datamunge_nn_Generator_uniform01(datamunge_nn_Generator* generator) {
  return datamunge_nn_uniform_inline(generator);
}

double datamunge_nn_Generator_normal(datamunge_nn_Generator* generator) {
  return datamunge_nn_normal_inline(generator);
}

datamunge_status datamunge_nn_Generator_below(
    datamunge_nn_Generator* generator, uint64_t limit, uint64_t* out) {
  if (!limit)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Generator::below: n must be positive");
  if (!generator || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Generator::below: missing generator or output");
  *out = datamunge_nn_below_inline(generator, limit, datamunge_nn_random_cutoff(limit));
  return DATAMUNGE_OK;
}

/** @brief Validate a writable scalar array before advancing the generator. */
static datamunge_status check_output(
    const datamunge_nn_Generator* generator, const void* out, size_t count, size_t width) {
  if (!generator || (!out && count) || !width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random: missing generator or buffer, or invalid dtype");
  if (count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "random: buffer extent overflows size_t");
  return DATAMUNGE_OK;
}

/** @brief Reject standard normal samples outside [-2, 2]. */
static double truncated_standard_normal(datamunge_nn_Generator* generator) {
  double value;
  do {
    value = datamunge_nn_normal_inline(generator);
  } while (fabs(value) > 2.0);
  return value;
}

datamunge_status datamunge_nn_random_fill(
    datamunge_nn_Generator* generator, int dtype, datamunge_nn_RandomDistribution distribution,
    double first, double second, void* out, size_t count) {
  const size_t width = datamunge_nn_dtype_is_floating(dtype) ? datamunge_nn_dtype_size_inline(dtype) : 0;
  const datamunge_status status = check_output(generator, out, count, width);
  if (status != DATAMUNGE_OK) return status;

  /* Select the storage type and distribution outside the draw loop. */
#define DATAMUNGE_RANDOM_FILL(draw) do {                          \
    if (dtype == DATAMUNGE_NN_FLOAT32) {                           \
      float* values = (float*)out;                               \
      for (size_t i = 0; i < count; ++i) values[i] = (float)(draw); \
    } else {                                                     \
      double* values = (double*)out;                             \
      for (size_t i = 0; i < count; ++i) values[i] = (draw);        \
    }                                                            \
  } while (0)
  switch (distribution) {
    case DATAMUNGE_NN_UNIFORM:
      DATAMUNGE_RANDOM_FILL(first + (second - first) * datamunge_nn_uniform_inline(generator));
      break;
    case DATAMUNGE_NN_NORMAL:
      DATAMUNGE_RANDOM_FILL(first + second * datamunge_nn_normal_inline(generator));
      break;
    case DATAMUNGE_NN_TRUNCATED_NORMAL:
      DATAMUNGE_RANDOM_FILL(first + second * truncated_standard_normal(generator));
      break;
    case DATAMUNGE_NN_BERNOULLI:
      DATAMUNGE_RANDOM_FILL(datamunge_nn_uniform_inline(generator) < first ? 1.0 : 0.0);
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random: invalid distribution");
  }
#undef DATAMUNGE_RANDOM_FILL
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_randint(
    datamunge_nn_Generator* generator, int64_t low, int64_t high, int64_t* out, size_t count) {
  if (high <= low)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "randint: need low < high");
  const datamunge_status status = check_output(generator, out, count, sizeof *out);
  if (status != DATAMUNGE_OK) return status;
  const uint64_t span = (uint64_t)high - (uint64_t)low;
  const uint64_t cutoff = datamunge_nn_random_cutoff(span);
  for (size_t i = 0; i < count; ++i) {
    const uint64_t bits = (uint64_t)low + datamunge_nn_below_inline(generator, span, cutoff);
    out[i] = bits <= INT64_MAX ? (int64_t)bits : -1 - (int64_t)(UINT64_MAX - bits);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_bernoulli_probabilities(
    datamunge_nn_Generator* generator, const void* probabilities, int dtype, void* out, size_t count) {
  const size_t width = datamunge_nn_dtype_is_floating(dtype) ? datamunge_nn_dtype_size_inline(dtype) : 0;
  const datamunge_status status = check_output(generator, out, count, width);
  if (status != DATAMUNGE_OK) return status;
  if (!probabilities && count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bernoulli: missing probabilities");

  if (dtype == DATAMUNGE_NN_FLOAT32) {
    const float* input = (const float*)probabilities;
    float* values = (float*)out;
    for (size_t i = 0; i < count; ++i)
      values[i] = datamunge_nn_uniform_inline(generator) < (double)input[i] ? 1.0f : 0.0f;
  } else {
    const double* input = (const double*)probabilities;
    double* values = (double*)out;
    for (size_t i = 0; i < count; ++i)
      values[i] = datamunge_nn_uniform_inline(generator) < input[i] ? 1.0 : 0.0;
  }
  return DATAMUNGE_OK;
}

/** @brief Validate the packed input, output, and double scratch extents. */
static datamunge_status check_discrete(
    const datamunge_nn_Generator* generator, const void* input, size_t width,
    size_t rows, size_t classes, size_t samples, const int64_t* out) {
  if (!generator || !width || (!input && rows && classes) || (!out && rows && samples))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "random: missing generator or buffer, or invalid dtype");
  if (classes > INT64_MAX || classes > SIZE_MAX / sizeof(double) ||
      (rows && (classes > SIZE_MAX / width / rows || samples > SIZE_MAX / sizeof *out / rows)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "random: buffer extent overflows size_t");
  return DATAMUNGE_OK;
}

/** @brief Draw from unnormalized weights by inverse CDF, with a rounding fallback. */
static int64_t draw_index(
    const double* weights, size_t count, double total, datamunge_nn_Generator* generator) {
  double residual = datamunge_nn_uniform_inline(generator) * total;
  for (size_t i = 0; i < count; ++i) {
    residual -= weights[i];
    if (residual < 0.0) return (int64_t)i;
  }
  for (size_t i = count; i-- > 0;)
    if (weights[i] > 0.0) return (int64_t)i;
  return 0;
}

datamunge_status datamunge_nn_categorical(
    datamunge_nn_Generator* generator, const void* logits, int dtype,
    size_t rows, size_t classes, size_t samples, int64_t* out) {
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  const datamunge_status status = check_discrete(generator, logits, width, rows, classes, samples, out);
  if (status != DATAMUNGE_OK || rows == 0) return status;

  double scratch[64];
  double* weights = classes <= sizeof scratch / sizeof *scratch ? scratch : datamunge_alloc(classes * sizeof *weights);
  if (!weights)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "categorical: cannot allocate class weights");
  const unsigned char* row = (const unsigned char*)logits;
  for (size_t b = 0; b < rows; ++b) {
    double maximum = -INFINITY;
    for (size_t c = 0; c < classes; ++c) {
      const double value = datamunge_nn_dtype_read_f64_inline(row + c * width, dtype);
      if (maximum < value) maximum = value;
      weights[c] = value;
    }
    double total = 0.0;
    for (size_t c = 0; c < classes; ++c) {
      weights[c] = exp(weights[c] - maximum);
      total += weights[c];
    }
    for (size_t s = 0; s < samples; ++s)
      out[b * samples + s] = draw_index(weights, classes, total, generator);
    if (classes) row += classes * width;
  }
  if (weights != scratch) datamunge_free(weights);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_multinomial(
    datamunge_nn_Generator* generator, const void* input, int dtype,
    size_t rows, size_t classes, size_t samples, bool replacement, int64_t* out) {
  if (!replacement && samples > classes)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "multinomial: cannot draw more samples than classes without replacement");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  datamunge_status status = check_discrete(generator, input, width, rows, classes, samples, out);
  if (status != DATAMUNGE_OK || rows == 0) return status;

  double scratch[64];
  double* weights = classes <= sizeof scratch / sizeof *scratch ? scratch : datamunge_alloc(classes * sizeof *weights);
  if (!weights)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "multinomial: cannot allocate class weights");
  const unsigned char* row = (const unsigned char*)input;
  for (size_t b = 0; b < rows; ++b) {
    double total = 0.0;
    for (size_t c = 0; c < classes; ++c) {
      const double value = datamunge_nn_dtype_read_f64_inline(row + c * width, dtype);
      if (value < 0.0 || !isfinite(value)) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial: weights must be finite and >= 0");
        goto cleanup;
      }
      weights[c] = value;
      total += value;
    }
    for (size_t s = 0; s < samples; ++s) {
      if (total <= 0.0) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "multinomial: weights sum to zero");
        goto cleanup;
      }
      const int64_t index = draw_index(weights, classes, total, generator);
      out[b * samples + s] = index;
      if (!replacement && s + 1 < samples) {
        weights[index] = 0.0;
        total = 0.0;
        /* Recompute in class order to preserve rounding after a weight is removed. */
        for (size_t c = 0; c < classes; ++c) total += weights[c];
      }
    }
    if (classes) row += classes * width;
  }
cleanup:
  if (weights != scratch) datamunge_free(weights);
  return status;
}

datamunge_status datamunge_nn_permutation(datamunge_nn_Generator* generator, int64_t* out, size_t count) {
  if (count > INT64_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "permutation: index exceeds int64");
  const datamunge_status status = check_output(generator, out, count, sizeof *out);
  if (status != DATAMUNGE_OK) return status;

  for (size_t i = 0; i < count; ++i) out[i] = (int64_t)i;
  for (size_t n = count; n > 1; --n) {
    const uint64_t j = datamunge_nn_below_inline(generator, n, datamunge_nn_random_cutoff(n));
    const int64_t last = out[n - 1];
    out[n - 1] = out[j];
    out[j] = last;
  }
  return DATAMUNGE_OK;
}
