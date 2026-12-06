#include <assert.h>
#include <datamunge/algorithms/fp_growth.h>

typedef struct {
  size_t trees, steps;
  bool   stop;
} Trace;

static datamunge_status tree(void* context, const datamunge_algorithms_FPGrowthTree* view) {
  Trace* trace = context;
  assert(view->nodes[0].item == SIZE_MAX && view->nodes[0].parent == SIZE_MAX);
  if (trace->trees++ == 0) {
    assert(view->header_count == 2 && view->node_count == 4 && view->prefix.size == 0);
    assert(view->order.data[0] == 0 && view->order.data[1] == SIZE_MAX);
    assert(view->headers[1].item == SIZE_MAX);
    assert(view->headers[1].nodes.size == 2 && view->headers[1].nodes.data[0] == 2);
  } else {
    assert(view->prefix.size == 1 && view->prefix.data[0] == SIZE_MAX);
    assert(view->node_count == 2 && view->nodes[1].count == 2);
  }
  return DATAMUNGE_OK;
}

static datamunge_status step(void* context, const datamunge_algorithms_FPGrowthStep* view) {
  Trace* trace = context;
  if (trace->steps++ == 1) {
    assert(view->tree == 0 && view->child == 1 && view->base_count == 1);
    assert(view->base[0].items.size == 1 && view->base[0].items.data[0] == 0);
    assert(view->base[0].weight == 2);
  } else {
    assert(view->child == SIZE_MAX && !view->base_count);
  }
  return trace->stop ? DATAMUNGE_INVALID_ARGUMENT : DATAMUNGE_OK;
}

int main(void) {
  const size_t            raw[]  = {0, 99, SIZE_MAX, 99, 0};
  const datamunge_cvec_sz rows[] = {{raw, 3, 2}, {raw + 2, 2, -2}, {raw, 1, 1}, {raw + 2, 1, 1}};
  const datamunge_algorithms_Transactions tx      = {rows, 4};
  size_t                                  entries = 0;
  assert(
      datamunge_algorithms_fp_growth_trace_base_entries(tx, &entries) == DATAMUNGE_OK &&
      entries == 11);

  Trace                                 trace    = {0};
  datamunge_algorithms_FPGrowthObserver observer = {&trace, NULL, tree, step, 39};
  datamunge_algorithms_FPGrowthResult   out      = {0};
  assert(datamunge_algorithms_fp_growth(tx, 2, &observer, &out) == DATAMUNGE_OK);
  assert(trace.trees == 2 && trace.steps == 3 && out.captured_entries == 39);
  assert(out.count == 3 && out.itemsets[2].count == 2 && out.itemsets[2].support == 2);
  assert(out.itemsets[2].items[0] == 0 && out.itemsets[2].items[1] == SIZE_MAX);
  assert(out.work.raw_items == 7 && out.work.incidences == 6 && out.work.peak_frames == 2);
  datamunge_algorithms_FPGrowthResult_free(&out);

  trace                = (Trace){0};
  observer.max_entries = 38;
  assert(datamunge_algorithms_fp_growth(tx, 2, &observer, &out) == DATAMUNGE_LENGTH_ERROR);
  assert(!out.itemsets && !out.count);
  trace = (Trace){.stop = true};
  assert(datamunge_algorithms_fp_growth(tx, 2, &observer, &out) == DATAMUNGE_INVALID_ARGUMENT);
  assert(trace.trees == 1 && trace.steps == 1 && !out.count);

  assert(
      datamunge_algorithms_fp_growth((datamunge_algorithms_Transactions){0}, 0, NULL, &out) ==
      DATAMUNGE_OK);
  assert(!out.count && out.work.trees_built == 1 && out.work.peak_live_nodes == 1);
  datamunge_algorithms_FPGrowthResult_free(&out);
  return 0;
}
