/** @file sundaram_sieve.c
 *  @brief Overflow-safe odd-composite strikes (C port of sundaram_sieve.cpp). */
#include <datamunge/algorithms/sundaram_sieve.h>
#include <datamunge/base/alloc.h>
#include <string.h>

datamunge_algorithms_SundaramOptions datamunge_algorithms_SundaramOptions_default(void) {
  datamunge_algorithms_SundaramOptions o = {10000000, 100000000, 1000000};
  return o;
}

void datamunge_algorithms_SundaramRun_free(datamunge_algorithms_SundaramRun* run) {
  if (!run) return;
  datamunge_free(run->primes);
  datamunge_free(run->marked);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

static datamunge_status execute(uint64_t limit, const datamunge_algorithms_SundaramOptions* options, int capture,
                                datamunge_algorithms_SundaramRun* out) {
  datamunge_algorithms_SundaramOptions o = options ? *options : datamunge_algorithms_SundaramOptions_default();
  datamunge_algorithms_SundaramRun r;
  datamunge_status st = DATAMUNGE_OK;
  uint64_t k, i;
  size_t step_cap = 0, prime_cap = 64;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (limit < 2) return DATAMUNGE_OK;
  k = limit == 2 ? 0 : (limit - 1) / 2;
  if (limit > 2 && (k >= SIZE_MAX || (o.max_odd_cells && k + 1 > o.max_odd_cells)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Sundaram marker geometry");
  r.primes = (uint64_t*)datamunge_alloc(64 * sizeof(uint64_t));
  if (!r.primes) goto oom;
  r.primes[r.prime_count++] = 2;
  if (limit == 2) {
    *out = r;
    return DATAMUNGE_OK;
  }
  r.marked = (bool*)datamunge_calloc((size_t)(k + 1), sizeof(bool));
  if (!r.marked) goto oom;
  r.marked_count = (size_t)(k + 1);
  for (i = 1; i <= k; ++i) {
    uint64_t stride = 2 * i + 1, index, j;
    if (i > (k - i) / stride) break;
    index = i + stride * i;
    for (j = i;; ++j) {
      int fresh;
      if (r.strikes == SIZE_MAX || (o.max_strikes && r.strikes >= o.max_strikes)) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Sundaram strikes");
        goto fail;
      }
      ++r.strikes;
      fresh = !r.marked[index];
      if (fresh) ++r.first_marks;
      r.marked[index] = true;
      if (capture) {
        datamunge_algorithms_SundaramStep s;
        if (o.max_records && r.step_count >= o.max_records) {
          st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "Sundaram history");
          goto fail;
        }
        if (r.step_count == step_cap) {
          size_t cap = step_cap ? 2 * step_cap : 64;
          datamunge_algorithms_SundaramStep* grown =
              (datamunge_algorithms_SundaramStep*)datamunge_realloc(r.steps, cap * sizeof *grown);
          if (!grown) goto oom;
          r.steps = grown;
          step_cap = cap;
        }
        s.i = i;
        s.j = j;
        s.index = index;
        s.newly_marked = fresh != 0;
        r.steps[r.step_count++] = s;
      }
      if (stride > k - index) break;
      index += stride;
    }
  }
  for (i = 1; i <= k; ++i) {
    ++r.output_tests;
    if (!r.marked[i]) {
      if (r.prime_count == prime_cap) {
        uint64_t* grown = (uint64_t*)datamunge_realloc(r.primes, 2 * prime_cap * sizeof(uint64_t));
        if (!grown) goto oom;
        r.primes = grown;
        prime_cap *= 2;
      }
      r.primes[r.prime_count++] = 2 * i + 1;
    }
  }
  *out = r;
  return DATAMUNGE_OK;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "Sundaram: out of memory");
fail:
  datamunge_algorithms_SundaramRun_free(&r);
  return st;
}

datamunge_status datamunge_algorithms_sundaram_run(uint64_t limit, const datamunge_algorithms_SundaramOptions* options,
                                                   datamunge_algorithms_SundaramRun* out) {
  return execute(limit, options, 0, out);
}

datamunge_status datamunge_algorithms_sundaram_trace(uint64_t limit, const datamunge_algorithms_SundaramOptions* options,
                                                     datamunge_algorithms_SundaramRun* out) {
  return execute(limit, options, 1, out);
}
