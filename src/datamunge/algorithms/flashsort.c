/** @file flashsort.c
 *  @brief Flashsort class counts, class groups, sample generation and the per-type kernels.
 */
#include <datamunge/algorithms/flashsort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <string.h>

#include "../base/platform/int128.h"

datamunge_status datamunge_algorithms_flashsort_class_count(size_t n, size_t* out) {
  if (n > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Flashsort signed input length");
  if (n <= 1) {
    *out = 0;
    return DATAMUNGE_OK;
  }
  const int nominal = (int)(.43 * (int)n);
  *out = (size_t)(2 < nominal ? nominal : 2);
  return DATAMUNGE_OK;
}

/** @brief floor(a * b / c) for a <= c (the quotient fits 64 bits). */
static uint64_t fs_muldiv(uint64_t a, uint64_t b, uint64_t c) {
#if defined(DATAMUNGE_HAVE_U128)
  return (uint64_t)(((datamunge_u128)a * b) / c);
#else
  uint64_t low = 0;
  const uint64_t high = datamunge_mul64(a, b, &low);
  uint64_t r = high % c, q = 0;
  for (int bit = 63; bit >= 0; --bit) {
    const uint64_t carry = r >> 63;
    r = (r << 1) | ((low >> bit) & 1u);
    q <<= 1;
    if (carry || r >= c) {
      r -= c;
      q |= 1u;
    }
  }
  return q;
#endif
}

datamunge_status datamunge_algorithms_flashsort_class_groups(const size_t* counts, size_t count, size_t groups,
                                                             size_t max_groups,
                                                             datamunge_algorithms_FlashsortClassGroup** out) {
  if (!groups) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Flashsort groups must be positive");
  uint64_t total = 0;
  for (size_t i = 0; i < count; ++i) {
    if ((uint64_t)counts[i] > UINT64_MAX - total)
      return datamunge_error(DATAMUNGE_OVERFLOW, "Flashsort occupancy total overflow");
    total += counts[i];
  }
  if ((max_groups && groups > max_groups) ||
      groups > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_FlashsortClassGroup))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Flashsort group capacity");
  datamunge_algorithms_FlashsortClassGroup* g =
      (datamunge_algorithms_FlashsortClassGroup*)datamunge_alloc(groups * sizeof *g);
  if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "Flashsort: out of memory");
  for (size_t i = 0; i < groups; ++i) {
    const size_t begin = (size_t)fs_muldiv(i, count, groups), end = (size_t)fs_muldiv(i + 1, count, groups);
    uint64_t sum = 0;
    for (size_t k = begin; k < end; ++k) sum += counts[k];
    g[i].begin = begin;
    g[i].end = end;
    g[i].count = sum;
  }
  *out = g;
  return DATAMUNGE_OK;
}

static datamunge_status fs_mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_flashsort_uniform_sample(size_t count, uint64_t seed, int lower, int upper,
                                                               int** out) {
  if (upper < lower) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Flashsort uniform sample bounds");
  if (count > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Flashsort sample capacity");
  int* values = (int*)datamunge_alloc(count ? count * sizeof *values : 1);
  datamunge_random_MersenneTwister64* engine =
      (datamunge_random_MersenneTwister64*)datamunge_alloc(sizeof *engine);
  if (!values || !engine) {
    datamunge_free(values);
    datamunge_free(engine);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Flashsort: out of memory");
  }
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_source(fs_mt_next, engine);
  const uint64_t span = (uint64_t)((int64_t)upper - (int64_t)lower);
  for (size_t i = 0; i < count; ++i) {
    uint64_t u = 0;
    datamunge_random_uniform_u64(&source, 0, span, &u);
    values[i] = (int)((int64_t)lower + (int64_t)u);
  }
  datamunge_free(engine);
  *out = values;
  return DATAMUNGE_OK;
}

#define DM_T int8_t
#define DM_S i8
#define DM_U uint8_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T uint8_t
#define DM_S u8
#define DM_U uint8_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T int16_t
#define DM_S i16
#define DM_U uint16_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T uint16_t
#define DM_S u16
#define DM_U uint16_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T int32_t
#define DM_S i32
#define DM_U uint32_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T uint32_t
#define DM_S u32
#define DM_U uint32_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T int64_t
#define DM_S i64
#define DM_U uint64_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T uint64_t
#define DM_S u64
#define DM_U uint64_t
#define DM_FLOAT 0
#include "flashsort_impl.h"

#define DM_T float
#define DM_S f32
#define DM_FLOAT 1
#define DM_TMAX FLT_MAX
#include "flashsort_impl.h"

#define DM_T double
#define DM_S f64
#define DM_FLOAT 1
#define DM_TMAX DBL_MAX
#include "flashsort_impl.h"
