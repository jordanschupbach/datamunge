/** @file steinhaus_johnson_trotter.c
 *  @brief Largest-mobile permutation generator (C port of steinhaus_johnson_trotter.cpp). */
#include <datamunge/algorithms/steinhaus_johnson_trotter.h>
#include <datamunge/base/alloc.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_SJTOptions datamunge_algorithms_SJTOptions_default(void) {
  datamunge_algorithms_SJTOptions o = {1000000, 10000000, 10000000, 5000000};
  return o;
}

void datamunge_algorithms_SJTRun_free(datamunge_algorithms_SJTRun* run_) {
  if (!run_) return;
  datamunge_free(run_->permutations);
  datamunge_free(run_->value_positions);
  datamunge_free(run_->history);
  datamunge_free(run_->history_directions);
  memset(run_, 0, sizeof *run_);
}

static void* alloc_n(size_t count, size_t size) { return datamunge_alloc((count ? count : 1) * size); }

static datamunge_status run(size_t n, const datamunge_algorithms_SJTOptions* options, int capture,
                            datamunge_algorithms_SJTRun* out) {
  const size_t limit = SIZE_MAX;
  datamunge_algorithms_SJTOptions o = options ? *options : datamunge_algorithms_SJTOptions_default();
  datamunge_algorithms_SJTRun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t rows = 1, i, value, *position = NULL;
  int *perm = NULL, *directions = NULL;
  memset(&r, 0, sizeof r);
  memset(out, 0, sizeof *out);
  if (n >= (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: int indices");
  for (i = 2; i <= n; ++i) {
    if (rows > limit / i) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: factorial capacity");
    rows *= i;
    if (o.max_permutations && rows > o.max_permutations)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: factorial rows");
  }
  if (o.max_permutations && rows > o.max_permutations) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: rows");
  if (rows > limit / (2 * n + 1) || (o.max_output_values && rows * (2 * n + 1) > o.max_output_values))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: complete output");
  if (capture &&
      (n > limit - 2 || rows > limit / (n + 2) || (o.max_history_values && rows * (n + 2) > o.max_history_values)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: complete history");
  r.n = n;
  perm = (int*)alloc_n(n, sizeof(int));
  directions = (int*)alloc_n(n + 1, sizeof(int));
  position = (size_t*)alloc_n(n + 1, sizeof(size_t));
  r.permutations = (int*)alloc_n(rows * n, sizeof(int));
  r.value_positions = (size_t*)alloc_n(rows * n, sizeof(size_t));
  if (capture) {
    r.history = (datamunge_algorithms_SJTStep*)alloc_n(rows, sizeof(datamunge_algorithms_SJTStep));
    r.history_directions = (int*)alloc_n(rows * (n + 1), sizeof(int));
  }
  if (!perm || !directions || !position || !r.permutations || !r.value_positions ||
      (capture && (!r.history || !r.history_directions))) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "SJT: out of memory");
    goto done;
  }
  for (i = 0; i < n; ++i) perm[i] = (int)i + 1;
  for (i = 0; i <= n; ++i) directions[i] = -1;
  if (n) memcpy(r.permutations, perm, n * sizeof(int));
  r.permutation_count = 1;
  for (value = 1; value <= n; ++value) {
    position[value] = value - 1;
    r.value_positions[value - 1] = value - 1;
  }
  if (capture) {
    datamunge_algorithms_SJTStep s = {0, 0, -1, -1, r.history_directions};
    memcpy(s.directions, directions, (n + 1) * sizeof(int));
    r.history[r.history_count++] = s;
  }
  for (;;) {
    int largest = 0, at = -1, to, v, t, ii;
    for (ii = 0; ii < (int)n; ++ii) {
      int val, j;
      if (r.mobile_tests == limit || (o.max_mobile_tests && r.mobile_tests >= o.max_mobile_tests)) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: mobile tests");
        goto done;
      }
      ++r.mobile_tests;
      val = perm[ii];
      j = ii + directions[val];
      if (j >= 0 && j < (int)n && perm[j] < val && val > largest) {
        largest = val;
        at = ii;
      }
    }
    if (!largest) break;
    to = at + directions[largest];
    t = perm[at];
    perm[at] = perm[to];
    perm[to] = t;
    position[perm[at]] = (size_t)at;
    position[perm[to]] = (size_t)to;
    for (value = 1; value <= n; ++value) r.value_positions[r.permutation_count * n + value - 1] = position[value];
    ++r.adjacent_swaps;
    for (v = largest + 1; v <= (int)n; ++v) {
      directions[v] = -directions[v];
      if (r.direction_flips == limit) {
        st = datamunge_error(DATAMUNGE_LENGTH_ERROR, "SJT: flip capacity");
        goto done;
      }
      ++r.direction_flips;
    }
    memcpy(r.permutations + r.permutation_count * n, perm, n * sizeof(int));
    ++r.permutation_count;
    if (capture) {
      datamunge_algorithms_SJTStep s;
      s.permutation_index = r.permutation_count - 1;
      s.mobile = largest;
      s.from = at;
      s.to = to;
      s.directions = r.history_directions + r.history_count * (n + 1);
      memcpy(s.directions, directions, (n + 1) * sizeof(int));
      r.history[r.history_count++] = s;
    }
  }
done:
  datamunge_free(perm);
  datamunge_free(directions);
  datamunge_free(position);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_SJTRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_sjt_run(size_t n, const datamunge_algorithms_SJTOptions* options,
                                              datamunge_algorithms_SJTRun* out) {
  return run(n, options, 0, out);
}

datamunge_status datamunge_algorithms_sjt_trace(size_t n, const datamunge_algorithms_SJTOptions* options,
                                                datamunge_algorithms_SJTRun* out) {
  return run(n, options, 1, out);
}
