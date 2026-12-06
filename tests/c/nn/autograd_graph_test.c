/** @file autograd_graph_test.c
 *  @brief Reverse-graph planning with shared ancestors, captures and deep paths. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/autograd_graph.h>
#include "../check.h"
#include <stdlib.h>

typedef struct Node {
  datamunge_nn_BackwardInfo info;
  struct Node* children[3];
} Node;

typedef struct Graph {
  Node* roots[4];
  Node* captures[4];
  size_t descriptions;
} Graph;

static void* root(void* userdata, size_t i) { return ((Graph*)userdata)->roots[i]; }
static datamunge_nn_BackwardCapture capture(void* userdata, size_t i) {
  return (datamunge_nn_BackwardCapture){((Graph*)userdata)->captures[i], i == 2 ? 2 : 0};
}

static datamunge_nn_BackwardInfo describe(void* userdata, const void* identity) {
  ++((Graph*)userdata)->descriptions;
  return ((const Node*)identity)->info;
}

static void* child(void* userdata, const void* identity, size_t i) {
  (void)userdata;
  return ((const Node*)identity)->children[i];
}

static void* resize(void* pointer, size_t size, void* userdata) {
  int* budget = userdata;
  if (*budget == 0)
    return NULL;
  if (*budget > 0)
    --*budget;
  return realloc(pointer, size);
}

static void* allocate(size_t size, void* userdata) {
  return resize(NULL, size, userdata);
}

static void release(void* pointer, void* userdata) {
  (void)userdata;
  free(pointer);
}

int main(void) {
  int budget = -1;
  const datamunge_allocator allocator = {allocate, resize, release, &budget};
  datamunge_set_allocator(&allocator);
  Node leaf = {{1, 0, 1}, {NULL}}, other = {{2, 0, 2}, {NULL}};
  Node mid = {{3, 2, 3}, {&leaf, NULL}};
  Node last = {{4, 3, 2}, {&mid, &other, &leaf}};
  Graph graph = {{&mid, &last, &last, NULL}, {&leaf, &leaf, &mid, NULL}, 0};
  const datamunge_nn_BackwardReader reader = {&graph, root, capture, describe, child, NULL};

  datamunge_nn_BackwardPlan plan = {0};
  for (int fail_at = 0; fail_at < 5; ++fail_at) {
    budget = fail_at;
    CHECK_STATUS(datamunge_nn_backward_plan_build(reader, 4, 4, true, 0, &plan), DATAMUNGE_NO_MEMORY);
    CHECK(plan.count == 0 && plan.nodes == NULL && plan.postorder == NULL);
  }
  budget = -1;
  graph.descriptions = 0;
  CHECK_OK(datamunge_nn_backward_plan_build(reader, 4, 0, false, 0, &plan));
  CHECK(plan.count == 4 && graph.descriptions == 4 && plan.slots == 8);
  const size_t a = datamunge_nn_backward_plan_find(&plan, &leaf);
  const size_t b = datamunge_nn_backward_plan_find(&plan, &mid);
  const size_t c = datamunge_nn_backward_plan_find(&plan, &other);
  const size_t d = datamunge_nn_backward_plan_find(&plan, &last);
  CHECK(plan.postorder[0] == a && plan.postorder[1] == b && plan.postorder[2] == c && plan.postorder[3] == d);
  CHECK(plan.nodes[a].offset == 0 && plan.nodes[b].offset == 1 && plan.nodes[c].offset == 4 && plan.nodes[d].offset == 6);
  CHECK(!plan.nodes[a].received);
  datamunge_nn_backward_plan_free(&plan);
  CHECK(plan.count == 0 && plan.nodes == NULL);

  CHECK_OK(datamunge_nn_backward_plan_build(reader, 4, 4, true, 0, &plan));
  CHECK(plan.count == 4 && plan.slots == 6);
  CHECK(plan.nodes[a].needed && plan.nodes[a].captured && !plan.nodes[a].upstream);
  CHECK(plan.nodes[b].needed && plan.nodes[b].captured && plan.nodes[b].upstream);
  CHECK(!plan.nodes[c].needed && !plan.nodes[c].captured && !plan.nodes[c].upstream);
  CHECK(plan.nodes[d].needed && !plan.nodes[d].captured && plan.nodes[d].upstream);
  CHECK(plan.capture_count == 3);
  CHECK(plan.captures[0].node == b && plan.captures[0].slot == 2 && plan.captures[0].position == 2);
  CHECK(plan.captures[1].node == a && plan.captures[1].slot == 0);
  CHECK(plan.captures[2].node == a && plan.captures[2].slot == 0);
  CHECK(plan.captures[1].position + plan.captures[2].position == 1);
  datamunge_nn_backward_plan_free(&plan);

  CHECK_OK(datamunge_nn_backward_plan_build(reader, 4, 4, true, 4, &plan));
  CHECK(plan.count == 4 && plan.slots == 6);
  CHECK(!plan.nodes[datamunge_nn_backward_plan_find(&plan, &mid)].upstream);
  CHECK(!plan.nodes[datamunge_nn_backward_plan_find(&plan, &mid)].edges);
  datamunge_nn_backward_plan_free(&plan);

  CHECK_OK(datamunge_nn_backward_plan_build(reader, 1, 3, true, 4, &plan));
  CHECK(plan.count == 1 && plan.slots == 3);
  CHECK(datamunge_nn_backward_plan_find(&plan, &leaf) == SIZE_MAX);
  datamunge_nn_backward_plan_free(&plan);

  mid.children[1] = &last;
  CHECK_STATUS(datamunge_nn_backward_plan_build(reader, 4, 4, true, 0, &plan), DATAMUNGE_LOGIC_ERROR);
  CHECK(plan.count == 0 && plan.nodes == NULL);
  mid.children[1] = NULL;

  leaf.info.slots = SIZE_MAX;
  CHECK_STATUS(datamunge_nn_backward_plan_build(reader, 4, 0, false, 0, &plan), DATAMUNGE_OVERFLOW);
  CHECK(plan.count == 0 && plan.nodes == NULL);

  const size_t depth = 32768;
  Node* chain = calloc(depth, sizeof *chain);
  CHECK(chain != NULL);
  if (chain) {
    for (size_t i = 0; i < depth; ++i) {
      chain[i].info = (datamunge_nn_BackwardInfo){i + 1, i ? 1 : 0, 1};
      chain[i].children[0] = i ? &chain[i - 1] : NULL;
    }
    graph.roots[0] = &chain[depth - 1];
    graph.captures[0] = &chain[0];
    CHECK_OK(datamunge_nn_backward_plan_build(reader, 1, 1, true, 0, &plan));
    CHECK(plan.count == depth && plan.slots == depth);
    for (size_t i = 0; i < depth; ++i) {
      const size_t j = datamunge_nn_backward_plan_find(&plan, &chain[i]);
      CHECK(plan.postorder[i] == j && plan.nodes[j].offset == i && plan.nodes[j].needed);
    }
    datamunge_nn_backward_plan_free(&plan);
    free(chain);
  }
  return check_finish();
}
