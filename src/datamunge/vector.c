/** @file vector.c
 *  @brief Numeric kernels behind dm::Vector (port of vector.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <datamunge/vector.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "base/platform/entropy.h"
#include "base/platform/thread.h"

/* ------------------------------------------------------------------ element-wise */

double datamunge_vector_round(double value, int digits) {
  if (!isfinite(value) || value == 0) return value;
  const double scale = pow(10.0, fabs((double)digits));
  if (!isfinite(scale)) return digits >= 0 ? value : copysign(0.0, value);
  const double scaled = digits >= 0 ? value * scale : value / scale;
  if (!isfinite(scaled)) return value;
  const double lower = floor(scaled);
  const double upper = ceil(scaled);
  if (lower == upper) return value; /* already has at most `digits` decimals */
  const double down = digits >= 0 ? lower / scale : lower * scale;
  const double up = digits >= 0 ? upper / scale : upper * scale;
  const double below = value - down;
  const double above = up - value;
  double chosen;
  if (below < above)
    chosen = down;
  else if (above < below)
    chosen = up;
  else
    chosen = fmod(lower, 2.0) == 0 ? down : up;
  return chosen == 0 ? copysign(0.0, value) : chosen;
}

void datamunge_vector_round_f64(double* values, size_t n, int digits) {
  for (size_t i = 0; i < n; ++i) values[i] = datamunge_vector_round(values[i], digits);
}

void datamunge_vector_unary_f64(datamunge_vector_UnaryOp op, double* values, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    const double x = values[i];
    switch (op) {
      case DATAMUNGE_VECTOR_NEGATE: values[i] = -x; break;
      case DATAMUNGE_VECTOR_SIN: values[i] = sin(x); break;
      case DATAMUNGE_VECTOR_COS: values[i] = cos(x); break;
      case DATAMUNGE_VECTOR_TAN: values[i] = tan(x); break;
      case DATAMUNGE_VECTOR_EXP: values[i] = exp(x); break;
      case DATAMUNGE_VECTOR_LOG: values[i] = log(x); break;
      case DATAMUNGE_VECTOR_SQRT: values[i] = sqrt(x); break;
      case DATAMUNGE_VECTOR_ABS: values[i] = fabs(x); break;
    }
  }
}

void datamunge_vector_pow_f64(double* values, size_t n, double exponent) {
  for (size_t i = 0; i < n; ++i) values[i] = pow(values[i], exponent);
}

void datamunge_vector_scalar_f64(datamunge_vector_BinaryOp op, double* values, size_t n, double scalar,
                                 int scalar_first) {
  for (size_t i = 0; i < n; ++i) {
    const double a = scalar_first ? scalar : values[i], b = scalar_first ? values[i] : scalar;
    switch (op) {
      case DATAMUNGE_VECTOR_ADD: values[i] = a + b; break;
      case DATAMUNGE_VECTOR_SUBTRACT: values[i] = a - b; break;
      case DATAMUNGE_VECTOR_MULTIPLY: values[i] = a * b; break;
      case DATAMUNGE_VECTOR_DIVIDE: values[i] = a / b; break;
    }
  }
}

/* ------------------------------------------------------------------ summaries */

void datamunge_vector_seql(double from, double to, size_t n, double* out) {
  if (n == 1) {
    out[0] = from;
    return;
  }
  for (size_t i = 0; i < n; ++i) out[i] = from + (to - from) * (double)i / (double)(n - 1);
}

double datamunge_vector_sum(const double* values, size_t n) {
  double result = 0;
  for (size_t i = 0; i < n; ++i) result += values[i];
  return result;
}

double datamunge_vector_mean(const double* values, size_t n) {
  if (n == 0) return NAN;
  return datamunge_vector_sum(values, n) / (double)n;
}

/* std::midpoint for double: overflow- and underflow-safe. */
static double midpoint(double a, double b) {
  const double lo = DBL_MIN * 2, hi = DBL_MAX / 2;
  const double abs_a = fabs(a), abs_b = fabs(b);
  if (abs_a <= hi && abs_b <= hi) return (a + b) / 2;
  if (abs_a < lo) return a + b / 2;
  if (abs_b < lo) return a / 2 + b;
  return a / 2 + b / 2;
}

static void swap(double* a, double* b) {
  const double t = *a;
  *a = *b;
  *b = t;
}

/* Rearranges v so that v[k] is the k-th smallest and nothing before it is larger (no NaNs). */
static void select_kth(double* v, size_t n, size_t k) {
  size_t left = 0, right = n - 1;
  while (right > left) {
    if (right - left < 16) { /* insertion sort */
      for (size_t i = left + 1; i <= right; ++i)
        for (size_t j = i; j > left && v[j] < v[j - 1]; --j) swap(&v[j], &v[j - 1]);
      return;
    }
    const size_t middle = left + (right - left) / 2; /* median of three as pivot, at right */
    if (v[middle] < v[left]) swap(&v[middle], &v[left]);
    if (v[right] < v[left]) swap(&v[right], &v[left]);
    if (v[middle] < v[right]) swap(&v[middle], &v[right]);
    const double pivot = v[right];
    size_t store = left;
    for (size_t i = left; i < right; ++i)
      if (v[i] < pivot) swap(&v[i], &v[store++]);
    swap(&v[store], &v[right]);
    if (store == k) return;
    if (store < k)
      left = store + 1;
    else
      right = store - 1;
  }
}

datamunge_status datamunge_vector_median(const double* values, size_t n, double* out) {
  if (n == 0) {
    *out = NAN;
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < n; ++i)
    if (isnan(values[i])) {
      *out = NAN;
      return DATAMUNGE_OK;
    }
  double* sorted = (double*)datamunge_alloc(n * sizeof *sorted);
  if (!sorted) return datamunge_error(DATAMUNGE_NO_MEMORY, "median: out of memory");
  memcpy(sorted, values, n * sizeof *sorted);
  const size_t middle = n / 2;
  select_kth(sorted, n, middle);
  const double upper = sorted[middle];
  if (n % 2) {
    *out = upper;
  } else {
    double lower = sorted[0];
    for (size_t i = 1; i < middle; ++i)
      if (lower < sorted[i]) lower = sorted[i];
    *out = isfinite(lower) && isfinite(upper) ? midpoint(lower, upper) : (lower + upper) / 2;
  }
  datamunge_free(sorted);
  return DATAMUNGE_OK;
}

double datamunge_vector_sd(const double* values, size_t n) {
  if (n < 2) return NAN;
  long double center = 0, squared_deviations = 0;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i) {
    const double value = values[i];
    if (!isfinite(value)) return NAN;
    const long double delta = (long double)value - center;
    center += delta / ++count;
    squared_deviations += delta * ((long double)value - center);
  }
  return (double)sqrtl(squared_deviations / (n - 1));
}

/* ------------------------------------------------------------------ factor and text */

/* std::string ordering: bytes as unsigned char, then length. */
static int text_compare(const datamunge_text* a, const datamunge_text* b) {
  const size_t n = a->size < b->size ? a->size : b->size;
  const int c = n ? memcmp(a->data, b->data, n) : 0;
  if (c) return c;
  return a->size < b->size ? -1 : a->size > b->size;
}

static int text_compare_qsort(const void* a, const void* b) {
  return text_compare((const datamunge_text*)a, (const datamunge_text*)b);
}

datamunge_status datamunge_vector_factor(const datamunge_text* values, size_t n, int* codes) {
  datamunge_text* levels = (datamunge_text*)datamunge_alloc((n ? n : 1) * sizeof *levels);
  if (!levels) return datamunge_error(DATAMUNGE_NO_MEMORY, "factor: out of memory");
  if (n) memcpy(levels, values, n * sizeof *levels);
  qsort(levels, n, sizeof *levels, text_compare_qsort);
  size_t distinct = 0;
  for (size_t i = 0; i < n; ++i)
    if (distinct == 0 || text_compare(&levels[distinct - 1], &levels[i]) != 0) levels[distinct++] = levels[i];
  if (distinct > (size_t)INT_MAX) {
    datamunge_free(levels);
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "factor: too many levels");
  }
  for (size_t i = 0; i < n; ++i) {
    size_t lo = 0, hi = distinct; /* lower_bound */
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      if (text_compare(&levels[mid], &values[i]) < 0)
        lo = mid + 1;
      else
        hi = mid;
    }
    codes[i] = (int)lo + 1;
  }
  datamunge_free(levels);
  return DATAMUNGE_OK;
}

size_t datamunge_vector_scalar_text(double value, char* buffer, size_t size) {
  if (!isnan(value) && value == 0) return datamunge_text_format_double(0.0, buffer, size);
  return datamunge_text_format_double(value, buffer, size);
}

/* ------------------------------------------------------------------ global generator */

static datamunge_once generator_once = DATAMUNGE_ONCE_INIT;
static datamunge_random_SplitMix64 generator_engine;
static datamunge_random_Source generator_source;

static void generator_reset(uint64_t seed) {
  datamunge_random_SplitMix64_seed(&generator_engine, seed);
  generator_source = datamunge_random_SplitMix64_source(&generator_engine);
}

static void generator_init(void) { generator_reset(datamunge_entropy64()); }

static datamunge_random_Source* generator(void) {
  datamunge_call_once(&generator_once, generator_init);
  return &generator_source;
}

void datamunge_vector_set_seed(uint64_t seed) {
  (void)generator();
  generator_reset(seed);
}

datamunge_status datamunge_vector_runif(double lower, double upper, size_t n, double* out) {
  datamunge_random_Source* source = generator();
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(datamunge_random_uniform(source, lower, upper, &out[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_vector_rnorm(double mean, double sd, size_t n, double* out) {
  datamunge_random_Source* source = generator();
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(datamunge_random_normal_scaled(source, mean, sd, &out[i]));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_vector_shape_size(const size_t* shape, size_t rank, size_t* out) {
  size_t stride = 1;
  for (size_t i = rank; i-- > 0;) {
    if (shape[i] != 0 && stride > SIZE_MAX / shape[i])
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "runif: tensor shape overflows");
    stride *= shape[i];
  }
  *out = stride;
  return DATAMUNGE_OK;
}
