/** @file inference_benchmark_test.c
 *  @brief Batched inference timing and warmed callback order. */
#include <datamunge/nn/inference_benchmark.h>
#include "../check.h"

typedef struct Calls {
  size_t seen, warmups, batches, fail_at;
  volatile size_t sink;
} Calls;

static datamunge_status predict(void* user, size_t batch) {
  Calls* c = user;
  const size_t phase_index = c->seen < c->warmups ? c->seen : c->seen - c->warmups;
  CHECK(batch == phase_index % c->batches);
  for (size_t i = 0; i < 32; ++i) c->sink += batch + i;
  if (++c->seen == c->fail_at)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "test callback failure");
  return DATAMUNGE_OK;
}

int main(void) {
  Calls calls = {.warmups = 5, .batches = 3};
  datamunge_nn_InferenceTiming timing = {0};
  CHECK_OK(datamunge_nn_benchmark_inference(predict, &calls, calls.batches, 8, calls.warmups, 143, &timing));
  CHECK(calls.seen == 148 && timing.median_us >= 0 && timing.p95_us >= timing.median_us);
  CHECK(isfinite(timing.examples_per_second) && timing.examples_per_second > 0);
  calls.seen = 0;
  calls.fail_at = 7;
  const double previous = timing.examples_per_second;
  CHECK_STATUS(datamunge_nn_benchmark_inference(predict, &calls, calls.batches, 8, calls.warmups, 100, &timing),
               DATAMUNGE_LOGIC_ERROR);
  CHECK(calls.seen == 7 && timing.examples_per_second == previous);
  calls.seen = 0;
  CHECK_STATUS(datamunge_nn_benchmark_inference(predict, &calls, 0, 8, 5, 100, &timing), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(calls.seen == 0);
  return check_finish();
}
