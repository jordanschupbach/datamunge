/** @file binary_splitting.c
 *  @brief Balanced exact exponential-series evaluation (see binary_splitting.h).
 */
#include <datamunge/algorithms/binary_splitting.h>

#include <string.h>

static datamunge_status effective_terms(int terms, int* out) {
  if (terms > DATAMUNGE_ALGORITHMS_BINARY_SPLITTING_MAX_TERMS)
    return datamunge_error(DATAMUNGE_OVERFLOW, "binary_splitting_e: at most 21 terms fit uint64");
  *out = terms < 1 ? 1 : terms;
  return DATAMUNGE_OK;
}

/* Node over [a, b); appends postorder records to trace when given. */
static datamunge_algorithms_BinSplitNode split(int a, int b, datamunge_algorithms_BinSplitTrace* trace) {
  datamunge_algorithms_BinSplitNode node = {a, b, 1, (uint64_t)(a == 0 ? 1 : a), -1, -1};
  if (b - a > 1) {
    const int middle = a + (b - a) / 2;
    const datamunge_algorithms_BinSplitNode left = split(a, middle, trace);
    node.left = trace ? (int)trace->node_count - 1 : -1;
    const datamunge_algorithms_BinSplitNode right = split(middle, b, trace);
    node.right = trace ? (int)trace->node_count - 1 : -1;
    node.num = left.num * right.den + right.num;
    node.den = left.den * right.den;
  }
  if (trace) trace->nodes[trace->node_count++] = node;
  return node;
}

static datamunge_algorithms_BinSplitResult result_of(datamunge_algorithms_BinSplitNode root) {
  datamunge_algorithms_BinSplitResult r = {root.num, root.den, (double)root.num / (double)root.den};
  return r;
}

datamunge_status datamunge_algorithms_binary_splitting_e(int terms, datamunge_algorithms_BinSplitResult* out) {
  int n = 1;
  DATAMUNGE_TRY(effective_terms(terms, &n));
  *out = result_of(split(0, n, NULL));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_binary_splitting_e_trace(int terms, datamunge_algorithms_BinSplitTrace* out) {
  int n = 1;
  DATAMUNGE_TRY(effective_terms(terms, &n));
  memset(out, 0, sizeof *out);
  out->terms = n;
  out->result = result_of(split(0, n, out));
  return DATAMUNGE_OK;
}
