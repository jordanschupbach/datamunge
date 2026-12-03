/** @file jump_search.c
 *  @brief Division-safe schedule and one actual block/scan kernel for sorted jump search.
 */
#include <datamunge/algorithms/jump_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>

typedef datamunge_algorithms_JumpSearchProbe js_probe;

/** @brief Size of the C++ JumpSearchProbe (for vector::max_size()). */
#define JS_CXX_PROBE_SIZE 32

void datamunge_algorithms_JumpSearchTrace_free(datamunge_algorithms_JumpSearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  trace->probes = NULL;
  trace->probe_count = 0;
}

datamunge_status datamunge_algorithms_jump_search_schedule(size_t n, datamunge_algorithms_JumpSearchSchedule* out) {
  if (n > (size_t)PTRDIFF_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search signed length");
  datamunge_algorithms_JumpSearchSchedule s = {n, 0, 0, 0};
  if (n) {
    size_t lo = 1, hi = n;
    while (lo < hi) {
      const size_t middle = lo + (hi - lo) / 2 + 1;
      if (middle <= n / middle) lo = middle;
      else hi = middle - 1;
    }
    s.block_size = lo;
    s.block_count = n / lo + (n % lo != 0);
    if (s.block_count > SIZE_MAX - lo) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search bound");
    s.max_probes = s.block_count + lo;
  }
  *out = s;
  return DATAMUNGE_OK;
}

typedef struct js_history {
  js_probe* data;
  size_t size, cap, max_entries;
} js_history;

static datamunge_status js_admit(js_history* h) {
  if (!h) return DATAMUNGE_OK;
  if ((h->max_entries && h->size >= h->max_entries) || h->size == (size_t)PTRDIFF_MAX / JS_CXX_PROBE_SIZE)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jump search actual-record ceiling");
  if (h->size == h->cap) {
    const size_t next = h->cap ? h->cap * 2 : 16;
    js_probe* p = (js_probe*)datamunge_realloc(h->data, next * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "jump search: out of memory");
    h->data = p;
    h->cap = next;
  }
  return DATAMUNGE_OK;
}

static void js_push(js_history* h, size_t begin, size_t end, size_t index, int value,
                    datamunge_algorithms_JumpSearchAction action) {
  if (!h) return;
  js_probe p = {begin, end, index, value, action};
  h->data[h->size++] = p;
}

static datamunge_status js_run(const int* a, size_t n, int key, js_history* history,
                               datamunge_algorithms_JumpSearchAnalysis* res) {
  datamunge_algorithms_JumpSearchAnalysis out;
  out.result = datamunge_algorithms_SearchResult_default();
  out.work.block_reads = out.work.scan_reads = out.work.greater_tests = 0;
  DATAMUNGE_TRY(datamunge_algorithms_jump_search_schedule(n, &out.schedule));
  if (!n) {
    *res = out;
    return DATAMUNGE_OK;
  }
  size_t begin = 0, end = out.schedule.block_size < n ? out.schedule.block_size : n;
  while (begin < n) {
    DATAMUNGE_TRY(js_admit(history));
    const size_t index = end - 1;
    const int value = a[index];
    ++out.result.probes;
    ++out.work.block_reads;
    const int select = value >= key;
    js_push(history, begin, end, index, value,
            select ? DATAMUNGE_ALGORITHMS_JUMP_SEARCH_SELECT : DATAMUNGE_ALGORITHMS_JUMP_SEARCH_ADVANCE);
    if (select) break;
    begin = end;
    if (begin == n) {
      *res = out;
      return DATAMUNGE_OK;
    }
    const size_t rest = n - begin;
    end = begin + (rest < out.schedule.block_size ? rest : out.schedule.block_size);
  }
  for (size_t index = begin; index < end; ++index) {
    DATAMUNGE_TRY(js_admit(history));
    const int value = a[index];
    ++out.result.probes;
    ++out.work.scan_reads;
    datamunge_algorithms_JumpSearchAction action;
    if (value == key) {
      out.result.found = true;
      out.result.index = (ptrdiff_t)index;
      action = DATAMUNGE_ALGORITHMS_JUMP_SEARCH_FOUND;
    } else {
      ++out.work.greater_tests;
      action = value > key ? DATAMUNGE_ALGORITHMS_JUMP_SEARCH_PASSED : DATAMUNGE_ALGORITHMS_JUMP_SEARCH_CONTINUE;
    }
    js_push(history, begin, end, index, value, action);
    if (action == DATAMUNGE_ALGORITHMS_JUMP_SEARCH_FOUND || action == DATAMUNGE_ALGORITHMS_JUMP_SEARCH_PASSED) break;
  }
  *res = out;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_jump_search_analyze(const int* a, size_t n, int key,
                                                          datamunge_algorithms_JumpSearchAnalysis* out) {
  return js_run(a, n, key, NULL, out);
}

datamunge_status datamunge_algorithms_jump_search_trace(const int* a, size_t n, int key, size_t max_entries,
                                                        datamunge_algorithms_JumpSearchTrace* out) {
  js_history h = {NULL, 0, 0, max_entries};
  datamunge_algorithms_JumpSearchAnalysis an;
  datamunge_status st = js_run(a, n, key, &h, &an);
  if (st != DATAMUNGE_OK) {
    datamunge_free(h.data);
    return st;
  }
  out->analysis = an;
  out->probes = h.data;
  out->probe_count = h.size;
  return DATAMUNGE_OK;
}
