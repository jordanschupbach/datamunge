/** @file autograd_graph.c
 *  @brief Iterative discovery, checkpoint boundaries and slot planning. */
#include <datamunge/base/alloc.h>
#include "autograd_graph_impl.h"

#include <stdlib.h>


/** @brief Traversal cursor for a node whose upstream edges are being explored. */
typedef struct Visit {
  size_t index;
  size_t next;
} Visit;

/** @brief Allocate geometric workspace without invalidating an old allocation on failure. */
static datamunge_status grow(void* previous, size_t count, size_t width, void** out) {
  if (count > SIZE_MAX / width)
    return datamunge_error(DATAMUNGE_OVERFLOW, "autograd: graph workspace overflow");
  *out = datamunge_realloc(previous, count * width);
  return *out ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "autograd: graph workspace");
}

/** @brief Keep workspace below half full to bound probing. */
static datamunge_status rehash(datamunge_nn_BackwardPlan* plan) {
  if (plan->bucket_count > SIZE_MAX / 2)
    return datamunge_error(DATAMUNGE_OVERFLOW, "autograd: node index overflow");
  const size_t capacity = plan->bucket_count ? plan->bucket_count * 2 : 64;
  void* fresh = NULL;
  DATAMUNGE_TRY(grow(NULL, capacity, sizeof *plan->buckets, &fresh));
  datamunge_free(plan->buckets);
  plan->buckets = fresh;
  plan->bucket_count = capacity;
  for (size_t i = 0; i < capacity; ++i)
    plan->buckets[i] = SIZE_MAX;
  for (size_t i = 0; i < plan->count; ++i)
    plan->buckets[datamunge_nn_backward_bucket(plan, plan->nodes[i].node)] = i;
  return DATAMUNGE_OK;
}

/** @brief Builder workspaces. The plan owns arrays that survive discovery. */
typedef struct Builder {
  datamunge_nn_BackwardPlan plan;
  datamunge_nn_BackwardReader reader;
  Visit* stack;
  size_t capacity, stack_depth, stack_capacity, ordered;
  uint64_t stop_before;
} Builder;

/** @brief Enter the node if it has not been visited, rejecting a back edge into the active stack. */
static datamunge_status visit(Builder* build, void* node) {
  datamunge_nn_BackwardPlan* plan = &build->plan;
  const size_t existing = datamunge_nn_backward_find_inline(plan, node);
  if (existing != SIZE_MAX) {
    return plan->nodes[existing].finished ? DATAMUNGE_OK :
        datamunge_error(DATAMUNGE_LOGIC_ERROR, "autograd: cycle in backward graph");
  }
  if (build->reader.pin)
    DATAMUNGE_TRY(build->reader.pin(build->reader.userdata, node));
  if (plan->count == plan->bucket_count / 2)
    DATAMUNGE_TRY(rehash(plan));
  if (plan->count == build->capacity) {
    if (build->capacity > SIZE_MAX / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "autograd: node count overflow");
    const size_t capacity = build->capacity ? build->capacity * 2 : 16;
    void* fresh = NULL;
    DATAMUNGE_TRY(grow(plan->nodes, capacity, sizeof *plan->nodes, &fresh));
    plan->nodes = fresh;
    DATAMUNGE_TRY(grow(plan->postorder, capacity, sizeof *plan->postorder, &fresh));
    plan->postorder = fresh;
    build->capacity = capacity;
  }
  if (build->stack_depth == build->stack_capacity) {
    if (build->stack_capacity > SIZE_MAX / 2)
      return datamunge_error(DATAMUNGE_OVERFLOW, "autograd: traversal depth overflow");
    const size_t capacity = build->stack_capacity ? build->stack_capacity * 2 : 16;
    void* fresh = NULL;
    DATAMUNGE_TRY(grow(build->stack, capacity, sizeof *build->stack, &fresh));
    build->stack = fresh;
    build->stack_capacity = capacity;
  }
  const datamunge_nn_BackwardInfo info = build->reader.describe(build->reader.userdata, node);
  const bool boundary = info.sequence < build->stop_before;
  const size_t index = plan->count++;
  plan->nodes[index] = (datamunge_nn_BackwardNode){
      .node = node, .edges = boundary ? 0 : info.edges, .boundary = boundary, .slots = info.slots};
  plan->buckets[datamunge_nn_backward_bucket(plan, node)] = index;
  build->stack[build->stack_depth++] = (Visit){index, 0};
  return DATAMUNGE_OK;
}

/** @brief Complete each root's traversal before starting the next one. */
static datamunge_status discover(Builder* build, size_t roots) {
  for (size_t i = 0; i < roots; ++i) {
    void* root = build->reader.root(build->reader.userdata, i);
    if (!root)
      continue;
    DATAMUNGE_TRY(visit(build, root));
    while (build->stack_depth) {
      Visit* frame = &build->stack[build->stack_depth - 1];
      datamunge_nn_BackwardNode* entry = &build->plan.nodes[frame->index];
      if (frame->next < entry->edges) {
        void* next = build->reader.edge(build->reader.userdata, entry->node, frame->next++);
        if (next)
          DATAMUNGE_TRY(visit(build, next));
      } else {
        entry->finished = true;
        build->plan.postorder[build->ordered++] = frame->index;
        --build->stack_depth;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Group requests by node without collapsing duplicates. */
static int compare_capture(const void* a, const void* b) {
  const size_t first = ((const datamunge_nn_BackwardCaptureSlot*)a)->node;
  const size_t second = ((const datamunge_nn_BackwardCaptureSlot*)b)->node;
  return (first > second) - (first < second);
}

/** @brief Assign slots to the requested subgraph in upstream-first order. */
static datamunge_status assign_slots(Builder* build, size_t captures, bool capture_only) {
  datamunge_nn_BackwardPlan* plan = &build->plan;
  const datamunge_nn_BackwardReader reader = build->reader;
  if (captures && plan->count) {
    void* storage = NULL;
    DATAMUNGE_TRY(grow(NULL, captures, sizeof *plan->captures, &storage));
    plan->captures = storage;
  }
  for (size_t i = 0; i < captures; ++i) {
    const datamunge_nn_BackwardCapture target = reader.capture(reader.userdata, i);
    const size_t index = datamunge_nn_backward_find_inline(plan, target.node);
    if (index != SIZE_MAX) {
      plan->nodes[index].captured = true;
      plan->captures[plan->capture_count++] = (datamunge_nn_BackwardCaptureSlot){index, i, target.slot};
    }
  }
  if (plan->capture_count > 1)
    qsort(plan->captures, plan->capture_count, sizeof *plan->captures, compare_capture);
  for (size_t i = 0; i < plan->count; ++i) {
    datamunge_nn_BackwardNode* entry = &plan->nodes[plan->postorder[i]];
    if (capture_only) {
      for (size_t j = 0; j < entry->edges; ++j) {
        const size_t next = datamunge_nn_backward_find_inline(plan, reader.edge(reader.userdata, entry->node, j));
        if (next != SIZE_MAX && plan->nodes[next].needed) {
          entry->upstream = true;
          break;
        }
      }
    }
    entry->needed = !capture_only || entry->captured || entry->upstream;
    const size_t slots = entry->slots;
    entry->offset = plan->slots;
    if (entry->needed) {
      if (slots > SIZE_MAX - plan->slots)
        return datamunge_error(DATAMUNGE_OVERFLOW, "autograd: gradient slot count overflow");
      plan->slots += slots;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_backward_plan_build(
    datamunge_nn_BackwardReader reader, size_t root_count, size_t capture_count,
    bool capture_only, uint64_t stop_before, datamunge_nn_BackwardPlan* out) {
  if (!out || (root_count && (!reader.root || !reader.describe || !reader.edge)) ||
      (capture_count && !reader.capture))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "autograd: missing graph reader or output");
  Builder build = {.reader = reader, .stop_before = stop_before};
  build.plan.capture_only = capture_only;
  datamunge_status status = discover(&build, root_count);
  if (status == DATAMUNGE_OK)
    status = assign_slots(&build, capture_count, capture_only);
  datamunge_free(build.stack);
  if (status == DATAMUNGE_OK)
    *out = build.plan;
  else
    datamunge_nn_backward_plan_free(&build.plan);
  return status;
}

size_t datamunge_nn_backward_plan_find(const datamunge_nn_BackwardPlan* plan, const void* node) {
  return plan ? datamunge_nn_backward_find_inline(plan, node) : SIZE_MAX;
}

void datamunge_nn_backward_plan_free(datamunge_nn_BackwardPlan* plan) {
  if (plan) {
    datamunge_free(plan->nodes);
    datamunge_free(plan->postorder);
    datamunge_free(plan->buckets);
    datamunge_free(plan->captures);
    *plan = (datamunge_nn_BackwardPlan){0};
  }
}

datamunge_status datamunge_nn_backward_seed(
    datamunge_nn_BackwardPlan* plan, size_t roots, const datamunge_nn_BackwardExecutor* executor) {
  if (!plan || (roots && (!executor || !executor->root || !executor->seed)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "autograd: missing seed reader or plan");
  for (size_t i = 0; i < plan->count; ++i)
    plan->nodes[i].received = false;
  for (size_t i = 0; i < roots; ++i) {
    const datamunge_nn_BackwardCapture root = executor->root(executor->userdata, i);
    const size_t index = datamunge_nn_backward_find_inline(plan, root.node);
    if (index == SIZE_MAX || !plan->nodes[index].needed)
      continue;
    datamunge_nn_BackwardNode* target = &plan->nodes[index];
    if (root.slot >= target->slots)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "autograd: seed slot out of range");
    DATAMUNGE_TRY(executor->seed(executor->userdata, i, target->offset + root.slot));
    target->received = true;
  }
  return DATAMUNGE_OK;
}

/** @brief Route contributions after a rule has run and its saved values were handled. */
static datamunge_status send_gradients(
    datamunge_nn_BackwardPlan* plan, const datamunge_nn_BackwardExecutor* executor,
    const void* node, size_t count) {
  if (!count)
    return DATAMUNGE_OK;
  void* user = executor->userdata;
  const size_t edges = executor->edge_count(user, node);
  if (count != edges)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "autograd: backward of '%s' returned %zu gradients for %zu inputs",
                           executor->name(user, node), count, edges);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_BackwardCapture edge = executor->edge(user, node, i);
    const size_t index = datamunge_nn_backward_find_inline(plan, edge.node);
    if (index == SIZE_MAX || !plan->nodes[index].needed)
      continue;
    datamunge_nn_BackwardNode* target = &plan->nodes[index];
    if (edge.slot >= target->slots)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "autograd: contribution slot out of range");
    bool received = false;
    DATAMUNGE_TRY(executor->send(user, node, i, target->offset + edge.slot, &received));
    target->received = target->received || received;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_backward_execute(
    datamunge_nn_BackwardPlan* plan, bool retain_graph, const datamunge_nn_BackwardExecutor* executor) {
  if (!plan || !executor || !executor->receive || !executor->apply || !executor->edge_count ||
      !executor->edge || !executor->name || !executor->send || !executor->discard ||
      (!retain_graph && !executor->release) ||
      (plan->capture_only && (!executor->capture || !executor->leaf)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "autograd: incomplete backward executor");
  void* user = executor->userdata;
  for (size_t remaining = plan->count; remaining-- > 0;) {
    const size_t index = plan->postorder[remaining];
    const datamunge_nn_BackwardNode* state = &plan->nodes[index];
    if (!state->needed)
      continue;
    if (!state->received) {
      if (!retain_graph)
        DATAMUNGE_TRY(executor->release(user, state->node));
      continue;
    }

    DATAMUNGE_TRY(executor->receive(user, state->node, state->offset, state->slots));
    if (plan->capture_only) {
      if (state->captured)
        for (size_t i = datamunge_nn_backward_capture_begin(plan, index);
             i < plan->capture_count && plan->captures[i].node == index; ++i) {
          const datamunge_nn_BackwardCaptureSlot capture = plan->captures[i];
          if (capture.slot < state->slots)
            DATAMUNGE_TRY(executor->capture(user, capture.position, capture.slot));
        }
      if (state->boundary || executor->leaf(user, state->node))
        continue;
      if (!state->upstream) {
        if (!retain_graph)
          DATAMUNGE_TRY(executor->release(user, state->node));
        continue;
      }
    }

    size_t count = 0;
    bool ran = false;
    DATAMUNGE_TRY(executor->apply(user, state->node, &count, &ran));
    if (!ran)
      continue;
    if (!retain_graph)
      DATAMUNGE_TRY(executor->release(user, state->node));
    DATAMUNGE_TRY(send_gradients(plan, executor, state->node, count));
    if (count)
      executor->discard(user);
  }
  return DATAMUNGE_OK;
}
