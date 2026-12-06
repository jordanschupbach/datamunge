#include <datamunge/base/alloc.h>
#include <datamunge/nn/parallel.h>
#include <stdatomic.h>
#include <stdlib.h>

#include "../check.h"

typedef struct Coverage {
  atomic_int hits[257];
} Coverage;

static datamunge_status visit(void* data, int64_t first, int64_t last) {
  Coverage* coverage = data;
  for (int64_t i = first; i < last; ++i)
    atomic_fetch_add_explicit(&coverage->hits[i], 1, memory_order_relaxed);
  return DATAMUNGE_OK;
}

typedef struct Nested {
  atomic_int count;
  atomic_int errors;
} Nested;

static datamunge_status inner(void* data, int64_t first, int64_t last) {
  Nested* state = data;
  if (first != -10 || last != 22)
    atomic_fetch_add(&state->errors, 1);
  atomic_fetch_add(&state->count, 1);
  return DATAMUNGE_OK;
}

static datamunge_status outer(void* data, int64_t first, int64_t last) {
  Nested* state = data;
  if (datamunge_nn_set_num_threads(1) != DATAMUNGE_LOGIC_ERROR)
    atomic_fetch_add(&state->errors, 1);
  for (int64_t i = first; i < last; ++i)
    DATAMUNGE_TRY(datamunge_nn_parallel_for(-10, 22, 1, inner, data));
  return DATAMUNGE_OK;
}

static datamunge_status some_failure(void* data, int64_t first, int64_t last) {
  Coverage* coverage = data;
  (void)visit(coverage, first, last);
  if (first == 0)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "error passed from pool task");
  return DATAMUNGE_OK;
}

static datamunge_status visit_tail(void* data, int64_t first, int64_t last) {
  return visit(data, first - (INT64_MAX - 257), last - (INT64_MAX - 257));
}

/** @brief Fail allocations after the requested number of successful attempts. */
static atomic_int allowance = -1;

static void* allocate(size_t size, void* state) {
  (void)state;
  if (atomic_load(&allowance) == 0)
    return NULL;
  if (atomic_load(&allowance) > 0)
    atomic_fetch_sub(&allowance, 1);
  return malloc(size);
}

static void* reallocate(void* pointer, size_t size, void* state) {
  (void)state;
  return realloc(pointer, size);
}

static void release(void* pointer, void* state) {
  (void)state;
  free(pointer);
}

int main(void) {
  const datamunge_allocator allocator = {allocate, reallocate, release, NULL};
  datamunge_set_allocator(&allocator);
  atomic_store(&allowance, 0);
  CHECK_STATUS(datamunge_nn_set_num_threads(1), DATAMUNGE_NO_MEMORY);
  atomic_store(&allowance, -1);
  CHECK(datamunge_nn_gemm_backend() != NULL);
  CHECK_OK(datamunge_nn_set_num_threads(1));
  int count = 0;
  CHECK_OK(datamunge_nn_get_num_threads(&count));
  CHECK(count == 1);
  CHECK_OK(datamunge_nn_parallel_for(5, 5, 0, NULL, NULL));
  CHECK_STATUS(datamunge_nn_parallel_for(5, 6, 1, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_get_num_threads(NULL), DATAMUNGE_INVALID_ARGUMENT);

  Coverage hits = {0};
  CHECK_OK(datamunge_nn_set_num_threads(4));
  CHECK_OK(datamunge_nn_get_num_threads(&count));
  CHECK(count == 4);
  atomic_store(&allowance, 3);
  CHECK_STATUS(datamunge_nn_set_num_threads(3), DATAMUNGE_NO_MEMORY);
  atomic_store(&allowance, -1);
  CHECK_OK(datamunge_nn_get_num_threads(&count));
  CHECK(count == 4);
  CHECK_STATUS(
      datamunge_nn_parallel_for(INT64_MIN, INT64_MAX, 1, visit, &hits), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_nn_parallel_for(INT64_MAX - 257, INT64_MAX, 1, visit_tail, &hits));
  for (int i = 0; i < 257; ++i)
    CHECK(atomic_load(&hits.hits[i]) == 1);
  CHECK_STATUS(datamunge_nn_parallel_for(0, 257, 1, some_failure, &hits), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "error passed from pool task");
  for (int i = 0; i < 257; ++i)
    CHECK(atomic_load(&hits.hits[i]) == 2);
  Nested nested = {0};
  CHECK_OK(datamunge_nn_parallel_for(0, 77, 1, outer, &nested));
  CHECK(atomic_load(&nested.errors) == 0);
  CHECK(atomic_load(&nested.count) == 77);

  for (int rep = 0; rep < 3000; ++rep) {
    if (rep % 500 == 0)
      CHECK_OK(datamunge_nn_set_num_threads(rep % 3 + 2));
    CHECK_OK(datamunge_nn_parallel_for(0, 29, 1, visit, &hits));
  }
  for (int i = 0; i < 257; ++i)
    CHECK(atomic_load(&hits.hits[i]) == (i < 29 ? 3002 : 2));
  CHECK_OK(datamunge_nn_set_num_threads(1));
  return check_finish();
}
