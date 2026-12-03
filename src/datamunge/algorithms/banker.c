/** @file banker.c
 *  @brief Safety algorithm, safe-sequence counting, deadlock detection and allocation simulation
 *         for the banker's algorithm (see banker.h).
 */
#include <datamunge/algorithms/banker.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "banker: out of memory"); }

static size_t at_least_one(size_t x) { return x ? x : 1; }

/* Safety with caller scratch: work (m) and finished (n). */
static bool safety(const int* allocation, const int* max_demand, const int* available, size_t n, size_t m, int* work,
                   char* finished, size_t* sequence) {
  if (m) memcpy(work, available, m * sizeof *work);
  if (n) memset(finished, 0, n);
  size_t count_done = 0;
  for (size_t count = 0; count < n; ++count) {
    bool progressed = false;
    for (size_t i = 0; i < n; ++i) {
      if (finished[i]) continue;
      bool fits = true;
      for (size_t j = 0; j < m; ++j)
        if (max_demand[i * m + j] - allocation[i * m + j] > work[j]) {
          fits = false;
          break;
        }
      if (!fits) continue;
      for (size_t j = 0; j < m; ++j) work[j] += allocation[i * m + j];
      finished[i] = 1;
      if (sequence) sequence[count_done] = i;
      ++count_done;
      progressed = true;
    }
    if (!progressed) break;
  }
  return count_done == n;
}

datamunge_status datamunge_algorithms_banker_safety(const int* allocation, const int* max_demand, const int* available,
                                                    size_t n, size_t m, size_t* sequence, bool* safe) {
  int* work = datamunge_alloc((m ? m : 1) * sizeof *work);
  char* finished = datamunge_alloc(n ? n : 1);
  if (!work || !finished) {
    datamunge_free(work);
    datamunge_free(finished);
    return no_memory();
  }
  *safe = safety(allocation, max_demand, available, n, m, work, finished, sequence);
  datamunge_free(work);
  datamunge_free(finished);
  return DATAMUNGE_OK;
}

/* Request test with caller scratch: alloc2 (n*m), avail2 (m), work (m), finished (n). */
static bool grantable(size_t process, const int* request, const int* allocation, const int* max_demand,
                      const int* available, size_t n, size_t m, int* alloc2, int* avail2, int* work, char* finished) {
  for (size_t j = 0; j < m; ++j) {
    if (request[j] > max_demand[process * m + j] - allocation[process * m + j]) return false;
    if (request[j] > available[j]) return false;
  }
  if (n && m) memcpy(alloc2, allocation, n * m * sizeof *alloc2);
  if (m) memcpy(avail2, available, m * sizeof *avail2);
  for (size_t j = 0; j < m; ++j) {
    alloc2[process * m + j] += request[j];
    avail2[j] -= request[j];
  }
  return safety(alloc2, max_demand, avail2, n, m, work, finished, NULL);
}

datamunge_status datamunge_algorithms_banker_request_grantable(size_t process, const int* request,
                                                               const int* allocation, const int* max_demand,
                                                               const int* available, size_t n, size_t m, bool* out) {
  if (m > 0 && process >= n)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "banker_request_grantable: process out of range");
  if (m && n > SIZE_MAX / sizeof(int) / m) return no_memory();
  int* alloc2 = datamunge_alloc(at_least_one(n * m) * sizeof(int));
  int* scratch = datamunge_alloc(at_least_one(2 * m) * sizeof(int));
  char* finished = datamunge_alloc(n ? n : 1);
  if (!alloc2 || !scratch || !finished) {
    datamunge_free(alloc2);
    datamunge_free(scratch);
    datamunge_free(finished);
    return no_memory();
  }
  *out = grantable(process, request, allocation, max_demand, available, n, m, alloc2, scratch, scratch + m, finished);
  datamunge_free(alloc2);
  datamunge_free(scratch);
  datamunge_free(finished);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_banker_count_safe_sequences(const int* allocation, const int* max_demand,
                                                                  const int* available, size_t n, size_t m,
                                                                  uint64_t* out) {
  if (n > 24) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "banker_count_safe_sequences: at most 24 processes");
  const size_t full = (size_t)1 << n;
  uint64_t* ways = datamunge_calloc(full, sizeof *ways);
  int* work = datamunge_alloc((m ? m : 1) * sizeof *work);
  if (!ways || !work) {
    datamunge_free(ways);
    datamunge_free(work);
    return no_memory();
  }
  ways[0] = 1;
  for (size_t mask = 0; mask < full; ++mask) {
    if (ways[mask] == 0) continue;
    for (size_t j = 0; j < m; ++j) {
      work[j] = available[j];
      for (size_t i = 0; i < n; ++i)
        if (mask >> i & 1) work[j] += allocation[i * m + j];
    }
    for (size_t i = 0; i < n; ++i) {
      if (mask >> i & 1) continue;
      bool fits = true;
      for (size_t j = 0; j < m && fits; ++j) fits = max_demand[i * m + j] - allocation[i * m + j] <= work[j];
      if (fits) ways[mask | ((size_t)1 << i)] += ways[mask];
    }
  }
  *out = ways[full - 1];
  datamunge_free(ways);
  datamunge_free(work);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_deadlocked_processes(const int* allocation, const int* requests,
                                                           const int* available, size_t n, size_t m, size_t* out,
                                                           size_t* out_size) {
  int* work = datamunge_alloc((m ? m : 1) * sizeof *work);
  char* done = datamunge_calloc(n ? n : 1, 1);
  if (!work || !done) {
    datamunge_free(work);
    datamunge_free(done);
    return no_memory();
  }
  if (m) memcpy(work, available, m * sizeof *work);
  for (bool progress = true; progress;) {
    progress = false;
    for (size_t i = 0; i < n; ++i) {
      if (done[i]) continue;
      bool fits = true;
      for (size_t j = 0; j < m && fits; ++j) fits = requests[i * m + j] <= work[j];
      if (!fits) continue;
      for (size_t j = 0; j < m; ++j) work[j] += allocation[i * m + j];
      done[i] = 1;
      progress = true;
    }
  }
  size_t k = 0;
  for (size_t i = 0; i < n; ++i)
    if (!done[i]) out[k++] = i;
  *out_size = k;
  datamunge_free(work);
  datamunge_free(done);
  return DATAMUNGE_OK;
}

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

typedef struct sim {
  const int* max_demand;
  size_t n, m;
  int* alloc;
  int* available;
  long* pending;
} sim;

static bool holds_claim(const sim* s, size_t i) {
  for (size_t j = 0; j < s->m; ++j)
    if (s->alloc[i * s->m + j] < s->max_demand[i * s->m + j]) return false;
  return true;
}

static bool stuck(const sim* s) {
  for (size_t i = 0; i < s->n; ++i) {
    if (holds_claim(s, i)) return false;
    for (size_t j = 0; j < s->m; ++j) {
      const bool wanted =
          s->pending[i] >= 0 ? (size_t)s->pending[i] == j : s->alloc[i * s->m + j] < s->max_demand[i * s->m + j];
      if (wanted && s->available[j] > 0) return false;
    }
  }
  return true;
}

datamunge_status datamunge_algorithms_simulate_resource_allocation(const int* max_demand, const int* total, size_t n,
                                                                   size_t m,
                                                                   datamunge_algorithms_AllocationPolicy policy,
                                                                   size_t max_steps, uint64_t seed,
                                                                   datamunge_algorithms_AllocationRun* run) {
  memset(run, 0, sizeof *run);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < m; ++j)
      if (max_demand[i * m + j] > total[j] || max_demand[i * m + j] < 0)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_resource_allocation: claim exceeds total");
  if (n == 0 && max_steps > 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simulate_resource_allocation: need at least one process");
  if (m && n > SIZE_MAX / sizeof(int) / m) return no_memory();
  datamunge_status st = DATAMUNGE_OK;
  sim s = {max_demand, n, m, NULL, NULL, NULL};
  s.alloc = datamunge_calloc(at_least_one(n * m), sizeof(int));
  s.available = datamunge_alloc((m ? m : 1) * sizeof(int));
  s.pending = datamunge_alloc((n ? n : 1) * sizeof(long));
  int* alloc2 = datamunge_alloc(at_least_one(n * m) * sizeof(int));
  int* scratch = datamunge_alloc(at_least_one(3 * m) * sizeof(int));
  char* finished = datamunge_alloc(n ? n : 1);
  datamunge_random_MersenneTwister64* engine = datamunge_alloc(sizeof *engine);
  if (!s.alloc || !s.available || !s.pending || !alloc2 || !scratch || !finished || !engine) {
    st = no_memory();
    goto done;
  }
  int* request = scratch + 2 * m;
  if (m) memcpy(s.available, total, m * sizeof(int));
  for (size_t i = 0; i < n; ++i) s.pending[i] = -1;
  datamunge_random_MersenneTwister64_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_source(mt_next, engine);
  long units = 0;
  for (size_t j = 0; j < m; ++j) units += total[j];
  double used_sum = 0.0;

  for (run->steps = 0; run->steps < max_steps; ++run->steps) {
    long used = 0;
    for (size_t j = 0; j < m; ++j) used += total[j] - s.available[j];
    used_sum += units ? (double)used / (double)units : 0.0;
    uint64_t pick = 0;
    datamunge_random_uniform_u64(&source, 0, n - 1, &pick);
    const size_t i = (size_t)pick;
    if (holds_claim(&s, i)) {
      for (size_t j = 0; j < m; ++j) {
        s.available[j] += s.alloc[i * m + j];
        s.alloc[i * m + j] = 0;
      }
      s.pending[i] = -1;
      ++run->jobs_finished;
      continue;
    }
    if (s.pending[i] < 0) {
      /* Unit-weighted choice of a needed type: index k of the expanded list j, j, ..., j'. */
      uint64_t needed = 0;
      for (size_t j = 0; j < m; ++j)
        if (s.alloc[i * m + j] < max_demand[i * m + j])
          needed += (uint64_t)(max_demand[i * m + j] - s.alloc[i * m + j]);
      uint64_t k = 0;
      datamunge_random_uniform_u64(&source, 0, needed - 1, &k);
      for (size_t j = 0; j < m; ++j) {
        const uint64_t w = s.alloc[i * m + j] < max_demand[i * m + j]
                               ? (uint64_t)(max_demand[i * m + j] - s.alloc[i * m + j])
                               : 0;
        if (k < w) {
          s.pending[i] = (long)j;
          break;
        }
        k -= w;
      }
    }
    const size_t j = (size_t)s.pending[i];
    if (s.available[j] == 0) {
      ++run->blocked;
      if (policy == DATAMUNGE_ALGORITHMS_ALLOCATION_GRANT_IF_AVAILABLE && stuck(&s)) {
        run->deadlocked = true;
        ++run->steps;
        break;
      }
      continue;
    }
    if (policy == DATAMUNGE_ALGORITHMS_ALLOCATION_BANKER) {
      memset(request, 0, m * sizeof *request);
      request[j] = 1;
      if (!grantable(i, request, s.alloc, max_demand, s.available, n, m, alloc2, scratch, scratch + m, finished)) {
        ++run->denials;
        continue;
      }
    }
    ++s.alloc[i * m + j];
    --s.available[j];
    s.pending[i] = -1;
    ++run->grants;
  }
  run->utilisation = run->steps ? used_sum / (double)run->steps : 0.0;
done:
  datamunge_free(s.alloc);
  datamunge_free(s.available);
  datamunge_free(s.pending);
  datamunge_free(alloc2);
  datamunge_free(scratch);
  datamunge_free(finished);
  datamunge_free(engine);
  if (st != DATAMUNGE_OK) memset(run, 0, sizeof *run);
  return st;
}
