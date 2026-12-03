/* Canonical matrix-chain DP with saturated costs and optional trial/commit capture. */
#include <datamunge/algorithms/matrix_chain.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "../base/platform/int128.h"

#include <stdint.h>
#include <string.h>

#define CAP ((uint64_t)1 << 63)

static datamunge_status no_memory(void) {
  return (void)datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"), DATAMUNGE_NO_MEMORY;
}

static datamunge_status add_size(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "matrix-chain geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status mul_size(size_t a, size_t b, size_t* out) {
  if (a && b > SIZE_MAX / a)
    return (void)datamunge_error(DATAMUNGE_LENGTH_ERROR, "matrix-chain geometry"), DATAMUNGE_LENGTH_ERROR;
  *out = a * b;
  return DATAMUNGE_OK;
}

static datamunge_status validate(const int* d, size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (d[i] <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "matrix-chain dimensions must be positive");
  return DATAMUNGE_OK;
}

/* Capped exact product of three positive ints. */
static uint64_t product(int a, int b, int c) {
  const uint64_t ab = (uint64_t)a * (uint64_t)b; /* < 2^62 */
  uint64_t low = 0;
  const uint64_t high = datamunge_mul64(ab, (uint64_t)c, &low);
  return (high || low >= CAP) ? CAP : low;
}

/* Capped exact sum of three costs, each at most CAP. */
static uint64_t sum(uint64_t a, uint64_t b, uint64_t c) {
  const uint64_t t = a + b;
  const int carry1 = t < a;
  const uint64_t u = t + c;
  const int carry2 = u < t;
  return (carry1 || carry2 || u >= CAP) ? CAP : u;
}

static datamunge_status exact(uint64_t x, long long* out) {
  if (x == CAP) return datamunge_error(DATAMUNGE_OVERFLOW, "matrix-chain full cost exceeds LLONG_MAX");
  *out = (long long)x;
  return DATAMUNGE_OK;
}

typedef struct task {
  size_t i, j;
  char literal;
} task;

static datamunge_status expression(const size_t* s, size_t side, size_t n, char** out) {
  datamunge_text_buffer b = {0};
  if (!n) return datamunge_text_take(&b, out);
  /* Explicit stack: at most 3 pending entries per level plus one, so 3n + 1 suffices. */
  task* stack = (task*)datamunge_alloc((3 * n + 2) * sizeof(task));
  if (!stack) return no_memory();
  size_t top = 0;
  task first = {1, n, 0};
  stack[top++] = first;
  while (top) {
    const task t = stack[--top];
    if (t.literal) {
      datamunge_text_appendf(&b, "%c", t.literal);
      continue;
    }
    if (t.i == t.j) {
      datamunge_text_appendf(&b, "A%zu", t.i);
      continue;
    }
    const size_t k = s[t.i * side + t.j];
    task close = {0, 0, ')'}, right = {k + 1, t.j, 0}, left = {t.i, k, 0}, open = {0, 0, '('};
    stack[top++] = close;
    stack[top++] = right;
    stack[top++] = left;
    stack[top++] = open;
  }
  datamunge_free(stack);
  return datamunge_text_take(&b, out);
}

static datamunge_status produce(const int* d, size_t nd, datamunge_algorithms_MatrixChainTrace* trace, size_t limit,
                                datamunge_algorithms_MatrixChainAnalysis* out) {
  DATAMUNGE_TRY(validate(d, nd));
  const size_t n = nd == 0 ? 0 : nd - 1;
  size_t side = 0, square = 0, pairs = 0;
  DATAMUNGE_TRY(add_size(n, 1, &side));
  DATAMUNGE_TRY(mul_size(side, side, &square));
  if (n) {
    DATAMUNGE_TRY(mul_size(n, n - 1, &pairs));
    pairs /= 2;
  }
  size_t a = n, b = n ? n - 1 : 0, c = side;
  if (a % 2 == 0) a /= 2;
  else b /= 2;
  if (a % 3 == 0) a /= 3;
  else if (b % 3 == 0) b /= 3;
  else c /= 3;
  size_t ab = 0, trials = 0, sq2 = 0, g1 = 0, g2 = 0, geometry = 0;
  DATAMUNGE_TRY(mul_size(a, b, &ab));
  DATAMUNGE_TRY(mul_size(ab, c, &trials));
  DATAMUNGE_TRY(mul_size(2, square, &sq2));
  DATAMUNGE_TRY(add_size(nd, sq2, &g1));
  DATAMUNGE_TRY(add_size(pairs, trials, &g2));
  DATAMUNGE_TRY(add_size(g1, g2, &geometry));
  if (trace && limit && geometry > limit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matrix-chain complete capture exceeds quota");
  if (square > SIZE_MAX / sizeof(uint64_t)) return no_memory();
  out->costs = (uint64_t*)datamunge_calloc(square, sizeof(uint64_t));
  out->splits = (size_t*)datamunge_calloc(square, sizeof(size_t));
  if (!out->costs || !out->splits) return no_memory();
  out->side = side;
  if (trace) {
    trace->captured_entries = geometry;
    trace->dimensions = (int*)datamunge_alloc(nd * sizeof(int));
    if (!trace->dimensions) return no_memory();
    if (nd) memcpy(trace->dimensions, d, nd * sizeof(int));
    trace->dimension_count = nd;
    if (trials > SIZE_MAX / sizeof *trace->trials || pairs > SIZE_MAX / sizeof *trace->commits) return no_memory();
    trace->trials = (datamunge_algorithms_MatrixChainTrial*)datamunge_alloc(trials * sizeof *trace->trials);
    trace->commits = (datamunge_algorithms_MatrixChainCommit*)datamunge_alloc(pairs * sizeof *trace->commits);
    if (!trace->trials || !trace->commits) return no_memory();
  }
  uint64_t* costs = out->costs;
  size_t* splits = out->splits;
  for (size_t len = 2; len <= n; ++len)
    for (size_t i = 1; i <= n - len + 1; ++i) {
      const size_t j = i + len - 1;
      uint64_t best = CAP;
      bool initialized = false;
      for (size_t k = i; k < j; ++k) {
        const uint64_t l = costs[i * side + k], r = costs[(k + 1) * side + j], p = product(d[i - 1], d[k], d[j]),
                       v = sum(l, r, p);
        const bool selected = !initialized || v < best;
        ++out->work.trials;
        if (selected) {
          initialized = true;
          best = v;
          splits[i * side + j] = k;
          ++out->work.improvements;
        }
        if (trace) {
          datamunge_algorithms_MatrixChainTrial t = {i, j, k, l, r, p, v, selected};
          trace->trials[trace->trial_count++] = t;
        }
      }
      costs[i * side + j] = best;
      ++out->work.cells;
      if (trace) {
        datamunge_algorithms_MatrixChainCommit cm = {i, j, splits[i * side + j], best};
        trace->commits[trace->commit_count++] = cm;
      }
    }
  out->cost = 0;
  if (n) DATAMUNGE_TRY(exact(costs[1 * side + n], &out->cost));
  return expression(splits, side, n, &out->parenthesization);
}

void datamunge_algorithms_MatrixChainAnalysis_free(datamunge_algorithms_MatrixChainAnalysis* p) {
  if (!p) return;
  datamunge_free(p->parenthesization);
  datamunge_free(p->costs);
  datamunge_free(p->splits);
  memset(p, 0, sizeof *p);
}

void datamunge_algorithms_MatrixChainTrace_free(datamunge_algorithms_MatrixChainTrace* p) {
  if (!p) return;
  datamunge_free(p->dimensions);
  datamunge_free(p->trials);
  datamunge_free(p->commits);
  datamunge_algorithms_MatrixChainAnalysis_free(&p->analysis);
  memset(p, 0, sizeof *p);
}

datamunge_status datamunge_algorithms_matrix_chain_analyze(const int* dims, size_t n,
                                                           datamunge_algorithms_MatrixChainAnalysis* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(dims, n, NULL, 0, out);
  if (st) datamunge_algorithms_MatrixChainAnalysis_free(out);
  return st;
}

datamunge_status datamunge_algorithms_matrix_chain_trace(const int* dims, size_t n, size_t max_entries,
                                                         datamunge_algorithms_MatrixChainTrace* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = produce(dims, n, out, max_entries, &out->analysis);
  if (st) datamunge_algorithms_MatrixChainTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_matrix_chain_left_cost(const int* d, size_t n, long long* out) {
  DATAMUNGE_TRY(validate(d, n));
  uint64_t total = 0;
  for (size_t j = 2; j < n; ++j) total = sum(total, 0, product(d[0], d[j - 1], d[j]));
  return exact(total, out);
}

datamunge_status datamunge_algorithms_matrix_chain_right_cost(const int* d, size_t n, long long* out) {
  DATAMUNGE_TRY(validate(d, n));
  uint64_t total = 0;
  if (n > 2)
    for (size_t i = n - 2; i > 0; --i) total = sum(total, 0, product(d[i - 1], d[i], d[n - 1]));
  return exact(total, out);
}

static const int demo_dimensions[] = {30, 35, 15, 5, 10, 20, 25};

const int* datamunge_algorithms_matrix_chain_demo_dimensions(size_t* count) {
  *count = sizeof demo_dimensions / sizeof demo_dimensions[0];
  return demo_dimensions;
}
