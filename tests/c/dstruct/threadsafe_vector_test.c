/** @file threadsafe_vector_test.c
 *  @brief ThreadSafeVector basics and parallel_blocks coverage and early stop. */
#include <datamunge/dstruct/threadsafe_vector.h>

#include <string.h>

#include "../check.h"

static const datamunge_dstruct_ElementType int_type = {.size = sizeof(int), .align = _Alignof(int)};

enum { N = 1000 };
static int squares[N];

static datamunge_status square(size_t begin, size_t end, void* context) {
  const int* input = (const int*)context;
  for (size_t i = begin; i < end; ++i) squares[i] = input[i] * input[i];
  return DATAMUNGE_OK;
}

static datamunge_status fail_at_500(size_t begin, size_t end, void* context) {
  (void)context;
  if (begin <= 500 && 500 < end) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "block %zu failed", begin);
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_dstruct_ThreadSafeVector* v = NULL;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_create(&int_type, &v));
  int input[N];
  for (int i = 0; i < N; ++i) input[i] = i;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_append(v, input, N));
  int x = 42;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_push_back(v, &x));
  CHECK(datamunge_dstruct_ThreadSafeVector_size(v) == N + 1);
  x = 7;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_set(v, 3, &x));
  int got = 0;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_get(v, 3, &got));
  CHECK(got == 7);
  CHECK_STATUS(datamunge_dstruct_ThreadSafeVector_get(v, N + 1, &got), DATAMUNGE_OUT_OF_RANGE);
  CHECK(strcmp(datamunge_last_error(), "ThreadSafeVector::at index out of range") == 0);
  CHECK(datamunge_dstruct_ThreadSafeVector_pop_back(v, &got) == 1 && got == 42);

  datamunge_dstruct_ThreadSafeVector* c = NULL;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_copy(v, &c));
  datamunge_dstruct_ThreadSafeVector_clear(v);
  CHECK(datamunge_dstruct_ThreadSafeVector_size(v) == 0);
  datamunge_dstruct_ThreadSafeVector_swap(v, c);
  CHECK(datamunge_dstruct_ThreadSafeVector_size(v) == N && datamunge_dstruct_ThreadSafeVector_size(c) == 0);
  datamunge_dstruct_DynamicArray* snap = NULL;
  CHECK_OK(datamunge_dstruct_ThreadSafeVector_snapshot(v, &snap));
  CHECK(datamunge_dstruct_DynamicArray_size(snap) == N);
  datamunge_dstruct_DynamicArray_free(snap);
  datamunge_dstruct_ThreadSafeVector_free(c);
  datamunge_dstruct_ThreadSafeVector_free(v);

  CHECK_OK(datamunge_dstruct_parallel_blocks(N, 4, 7, square, input));
  int all = 1;
  for (int i = 0; i < N; ++i) all &= squares[i] == i * i;
  CHECK(all);
  CHECK_OK(datamunge_dstruct_parallel_blocks(0, 4, 7, fail_at_500, NULL));
  CHECK_STATUS(datamunge_dstruct_parallel_blocks(N, 4, 10, fail_at_500, NULL), DATAMUNGE_DOMAIN_ERROR);
  CHECK(strcmp(datamunge_last_error(), "block 500 failed") == 0);
  CHECK_STATUS(datamunge_dstruct_parallel_blocks(N, 0, 0, fail_at_500, NULL), DATAMUNGE_DOMAIN_ERROR);
  return check_finish();
}
