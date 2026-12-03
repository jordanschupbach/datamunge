/** @file samplesort.c
 *  @brief Deterministic bounded-depth samplesort kernels and the reproducible workload. */
#include <datamunge/algorithms/samplesort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

#define SS_T int
#define SS_S i32
#define SS_FLOAT 0
#include "samplesort_impl.h"

#define SS_T int64_t
#define SS_S i64
#define SS_FLOAT 0
#include "samplesort_impl.h"

#define SS_T unsigned
#define SS_S u32
#define SS_FLOAT 0
#include "samplesort_impl.h"

#define SS_T uint64_t
#define SS_S u64
#define SS_FLOAT 0
#include "samplesort_impl.h"

#define SS_T float
#define SS_S f32
#define SS_FLOAT 1
#include "samplesort_impl.h"

#define SS_T double
#define SS_S f64
#define SS_FLOAT 1
#include "samplesort_impl.h"

datamunge_status datamunge_algorithms_samplesort_example_values(size_t n, uint64_t seed, size_t max_keys, int* out) {
  if ((max_keys && n > max_keys) || n > (size_t)PTRDIFF_MAX / sizeof(int))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "samplesort: workload capacity");
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  for (size_t i = 0; i < n; ++i) out[i] = (int)(datamunge_random_MersenneTwister64_next(&rng) % 1000000);
  return DATAMUNGE_OK;
}
