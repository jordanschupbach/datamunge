/** @file autograd_execute_test.c
 *  @brief Run native reverse scheduling with scalar gradient slots. */
#include <datamunge/nn/autograd_graph.h>
#include "../check.h"

typedef struct Node {
  datamunge_nn_BackwardInfo info;
  const char* name;
  datamunge_nn_BackwardCapture edges[3];
} Node;

typedef struct Pass {
  datamunge_nn_BackwardCapture roots[3];
  datamunge_nn_BackwardCapture captures[3];
  double seeds[3], buffers[8], inputs[2], captured[3], outputs[3];
  size_t pinned, applied, released, discarded;
  bool fail_send;
} Pass;

static void* root(void* userdata, size_t i) { return ((Pass*)userdata)->roots[i].node; }
static datamunge_nn_BackwardCapture capture(void* userdata, size_t i) { return ((Pass*)userdata)->captures[i]; }
static datamunge_nn_BackwardInfo describe(void* user, const void* node) {
  (void)user;
  return ((const Node*)node)->info;
}
static void* edge(void* user, const void* node, size_t i) {
  (void)user;
  return ((const Node*)node)->edges[i].node;
}
static datamunge_status pin(void* user, const void* node) {
  (void)node;
  ++((Pass*)user)->pinned;
  return DATAMUNGE_OK;
}
static datamunge_nn_BackwardCapture root_slot(void* userdata, size_t i) { return ((Pass*)userdata)->roots[i]; }
static datamunge_status seed(void* user, size_t i, size_t destination) {
  Pass* state = user;
  state->buffers[destination] += state->seeds[i];
  return DATAMUNGE_OK;
}
static datamunge_status receive(void* user, const void* node, size_t first, size_t count) {
  (void)node;
  Pass* state = user;
  for (size_t i = 0; i < count; ++i) {
    state->inputs[i] = state->buffers[first + i];
    state->buffers[first + i] = 0;
  }
  return DATAMUNGE_OK;
}
static datamunge_status save_capture(void* user, size_t position, uint32_t slot) {
  Pass* state = user;
  state->captured[position] = state->inputs[slot];
  return DATAMUNGE_OK;
}
static bool leaf(void* user, const void* node) {
  (void)user;
  return !((const Node*)node)->info.edges;
}
static datamunge_status apply(void* user, void* identity, size_t* count, bool* ran) {
  Pass* state = user;
  const Node* node = identity;
  if (node->info.edges == 3) {
    state->outputs[0] = 2 * state->inputs[0];
    state->outputs[1] = -state->inputs[0];
    state->outputs[2] = 100 * state->inputs[0];
  } else if (node->info.edges == 1) {
    state->outputs[0] = 3 * state->inputs[0] + 5 * state->inputs[1];
  }
  *count = node->info.edges;
  *ran = true;
  ++state->applied;
  return DATAMUNGE_OK;
}
static datamunge_status release(void* user, void* node) {
  (void)node;
  ++((Pass*)user)->released;
  return DATAMUNGE_OK;
}
static size_t edge_count(void* user, const void* node) {
  (void)user;
  return ((const Node*)node)->info.edges;
}
static datamunge_nn_BackwardCapture destination(void* user, const void* node, size_t i) {
  (void)user;
  return ((const Node*)node)->edges[i];
}
static const char* name(void* user, const void* node) {
  (void)user;
  return ((const Node*)node)->name;
}
static datamunge_status send(void* user, const void* node, size_t i, size_t target, bool* received) {
  (void)node;
  Pass* state = user;
  if (state->fail_send)
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "failed scalar gradient");
  state->buffers[target] += state->outputs[i];
  *received = true;
  return DATAMUNGE_OK;
}
static void discard(void* user) { ++((Pass*)user)->discarded; }

int main(void) {
  Node a = {{1, 0, 1}, "a", {{0}}}, d = {{1, 0, 1}, "d", {{0}}};
  Node b = {{2, 1, 2}, "b", {{&a, 0}}};
  Node c = {{3, 3, 1}, "c", {{&b, 0}, {&b, 1}, {&d, 0}}};
  Pass pass = {
      .roots = {{&b, 1}, {&c, 0}, {&c, 0}},
      .captures = {{&a, 0}, {&b, 1}, {&a, 0}},
      .seeds = {7, 2, 3}};
  const datamunge_nn_BackwardReader reader = {&pass, root, capture, describe, edge, pin};
  const datamunge_nn_BackwardExecutor exec = {&pass, root_slot, seed, receive, save_capture, leaf, apply,
      release, edge_count, destination, name, send, discard};

  datamunge_nn_BackwardPlan plan = {0};
  CHECK_OK(datamunge_nn_backward_plan_build(reader, 3, 3, true, 0, &plan));
  CHECK(pass.pinned == 4 && plan.slots == 4);
  CHECK_OK(datamunge_nn_backward_seed(&plan, 3, &exec));
  CHECK_OK(datamunge_nn_backward_execute(&plan, false, &exec));
  CHECK(pass.captured[0] == 40 && pass.captured[1] == 2 && pass.captured[2] == 40);
  CHECK(pass.applied == 2 && pass.released == 2 && pass.discarded == 2);
  CHECK_OK(datamunge_nn_backward_seed(&plan, 3, &exec));
  CHECK_OK(datamunge_nn_backward_execute(&plan, true, &exec));
  CHECK(pass.applied == 4 && pass.released == 2 && pass.discarded == 4);
  pass.roots[0].slot = 2;
  CHECK_STATUS(datamunge_nn_backward_seed(&plan, 3, &exec), DATAMUNGE_OUT_OF_RANGE);
  pass.roots[0].slot = 1;
  pass.fail_send = true;
  CHECK_OK(datamunge_nn_backward_seed(&plan, 3, &exec));
  CHECK_STATUS(datamunge_nn_backward_execute(&plan, false, &exec), DATAMUNGE_DOMAIN_ERROR);
  CHECK(pass.applied == 5 && pass.released == 3 && pass.discarded == 4);
  datamunge_nn_backward_plan_free(&plan);
  return check_finish();
}
