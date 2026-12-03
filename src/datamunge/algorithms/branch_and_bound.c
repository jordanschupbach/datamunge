/** @file branch_and_bound.c
 *  @brief Exact density ordering, rational bounds and optional records from iterative knapsack DFS. */
#include <datamunge/algorithms/branch_and_bound.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "knapsack: out of memory"); }

static int reserve(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 16;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

/* Positive-profit item with its original index. */
typedef struct item {
  int value;
  int weight;
  size_t original;
} item;

static datamunge_status add_bound(int64_t value, int64_t extra, int64_t* out) {
  if (value > INT64_MAX - extra) return datamunge_error(DATAMUNGE_OVERFLOW, "knapsack: bound exceeds int64");
  *out = value + extra;
  return DATAMUNGE_OK;
}

/* Exact density order: zero-weight items first, then value/weight descending, original index ties. */
static int density_before(const item* a, const item* b) {
  if (a->weight == 0 || b->weight == 0) {
    if ((a->weight == 0) != (b->weight == 0)) return a->weight == 0;
    return a->original < b->original;
  }
  const int64_t left = (int64_t)a->value * b->weight, right = (int64_t)b->value * a->weight;
  return left != right ? left > right : a->original < b->original;
}

/* The order is a strict total order (original indices are distinct), so the sort result is unique. */
static int density_compare(const void* x, const void* y) {
  const item* a = (const item*)x;
  const item* b = (const item*)y;
  return density_before(a, b) ? -1 : (density_before(b, a) ? 1 : 0);
}

static datamunge_status bound(const item* items, size_t count, size_t level, int weight, int value, int capacity,
                              datamunge_algorithms_KnapsackBound* out) {
  out->whole_value = value;
  out->fractional_numerator = 0;
  out->fractional_denominator = 1;
  out->fractional_item = DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX;
  int room = capacity - weight;
  for (size_t i = level; i < count; ++i) {
    const item* it = &items[i];
    if (it->weight <= room) {
      room -= it->weight;
      DATAMUNGE_TRY(add_bound(out->whole_value, it->value, &out->whole_value));
    } else {
      out->fractional_numerator = (int64_t)it->value * room;
      out->fractional_denominator = it->weight;
      out->fractional_item = it->original;
      break;
    }
  }
  DATAMUNGE_TRY(add_bound(out->whole_value, out->fractional_numerator / out->fractional_denominator, &out->integer_upper));
  out->relaxation_value = (double)out->whole_value + (double)out->fractional_numerator / out->fractional_denominator;
  return DATAMUNGE_OK;
}

/* Explicit DFS activation; stage 0 enters, 1 returns from take, 2 returns from skip. */
typedef struct frame {
  size_t level;
  int weight;
  int64_t value;
  size_t parent;
  size_t item_index;
  bool took;
  unsigned stage;
  size_t node_id;
} frame;

void datamunge_algorithms_KnapsackResult_free(datamunge_algorithms_KnapsackResult* result) {
  if (!result) return;
  datamunge_free(result->chosen);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_KnapsackTrace_free(datamunge_algorithms_KnapsackTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_KnapsackResult_free(&trace->result);
  datamunge_free(trace->item_order);
  datamunge_free(trace->nodes);
  memset(trace, 0, sizeof *trace);
}

static datamunge_status solve(const int* values, size_t value_count, const int* weights, size_t weight_count,
                              int capacity, bool record, datamunge_algorithms_KnapsackTrace* out) {
  memset(out, 0, sizeof *out);
  if (value_count != weight_count || capacity < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knapsack: mismatched lengths or negative capacity");
  for (size_t i = 0; i < weight_count; ++i)
    if (weights[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knapsack: negative weight");
  const size_t n = value_count;
  out->original_size = n;
  out->result.chosen_count = n;
  if (n == 0) return DATAMUNGE_OK;
  datamunge_status status = DATAMUNGE_OK;
  item* items = (item*)datamunge_alloc(n * sizeof(item));
  int* take = (int*)datamunge_calloc(n, sizeof(int));
  int* best_take = (int*)datamunge_calloc(n, sizeof(int));
  frame* stack = (frame*)datamunge_alloc((n + 1) * sizeof(frame));
  out->result.chosen = (int*)datamunge_calloc(n, sizeof(int));
  size_t node_capacity = 0;
  if (!items || !take || !best_take || !stack || !out->result.chosen) goto oom;
  size_t count = 0;
  for (size_t i = 0; i < n; ++i)
    if (values[i] > 0) {
      items[count].value = values[i];
      items[count].weight = weights[i];
      items[count].original = i;
      ++count;
    }
  if (count > 1) qsort(items, count, sizeof(item), density_compare);
  if (record && count) {
    out->item_order = (size_t*)datamunge_alloc(count * sizeof(size_t));
    if (!out->item_order) goto oom;
    for (size_t i = 0; i < count; ++i) out->item_order[i] = items[i].original;
    out->item_order_count = count;
  }
  int best = 0;
  size_t depth = 0;
  stack[depth++] = (frame){0, 0, 0, DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX, DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX, false, 0,
                           DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX};
  while (depth > 0) {
    frame* f = &stack[depth - 1];
    if (f->stage == 0) {
      if (out->result.nodes_explored == LLONG_MAX) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "knapsack: visit count exceeds long long");
        goto fail;
      }
      ++out->result.nodes_explored;
      if (f->value > INT_MAX) {
        status = datamunge_error(DATAMUNGE_OVERFLOW, "knapsack: optimum exceeds int");
        goto fail;
      }
      const int value = (int)f->value, before = best;
      if (value > best) {
        best = value;
        memcpy(best_take, take, count * sizeof(int));
      }
      datamunge_algorithms_KnapsackBound upper;
      status = bound(items, count, f->level, f->weight, value, capacity, &upper);
      if (status != DATAMUNGE_OK) goto fail;
      const datamunge_algorithms_KnapsackNodeState state =
          f->level == count ? DATAMUNGE_ALGORITHMS_KNAPSACK_LEAF
                            : (upper.integer_upper <= best ? DATAMUNGE_ALGORITHMS_KNAPSACK_PRUNED : DATAMUNGE_ALGORITHMS_KNAPSACK_BRANCH);
      if (record) {
        f->node_id = out->node_count;
        if (!reserve((void**)&out->nodes, &node_capacity, out->node_count + 1, sizeof *out->nodes)) goto oom;
        datamunge_algorithms_KnapsackNode* node = &out->nodes[out->node_count++];
        node->parent = f->parent;
        node->item_index = f->item_index;
        node->took_item = f->took;
        node->level = f->level;
        node->weight = f->weight;
        node->value = value;
        node->bound = upper;
        node->incumbent_before = before;
        node->incumbent_after = best;
        node->state = state;
        if (state == DATAMUNGE_ALGORITHMS_KNAPSACK_PRUNED) ++out->bound_prunes;
        if (state == DATAMUNGE_ALGORITHMS_KNAPSACK_LEAF) ++out->leaves;
      }
      if (state != DATAMUNGE_ALGORITHMS_KNAPSACK_BRANCH) {
        --depth;
        continue;
      }
      f->stage = 1;
      const item* it = &items[f->level];
      if (it->weight <= capacity - f->weight) {
        take[f->level] = 1;
        stack[depth++] = (frame){f->level + 1, f->weight + it->weight, f->value + it->value, f->node_id, it->original, true, 0,
                                 DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX};
        continue;
      }
      if (record) ++out->infeasible_takes;
    }
    if (f->stage == 1) {
      take[f->level] = 0;
      f->stage = 2;
      stack[depth++] = (frame){f->level + 1, f->weight, f->value, f->node_id, items[f->level].original, false, 0,
                               DATAMUNGE_ALGORITHMS_KNAPSACK_NO_INDEX};
      continue;
    }
    --depth;
  }
  out->result.value = best;
  for (size_t k = 0; k < count; ++k)
    if (best_take[k]) out->result.chosen[items[k].original] = 1;
  goto done;
oom:
  status = no_memory();
fail:
  datamunge_algorithms_KnapsackTrace_free(out);
done:
  datamunge_free(items);
  datamunge_free(take);
  datamunge_free(best_take);
  datamunge_free(stack);
  return status;
}

datamunge_status datamunge_algorithms_knapsack_branch_and_bound(const int* values, size_t value_count, const int* weights,
                                                                size_t weight_count, int capacity,
                                                                datamunge_algorithms_KnapsackResult* out) {
  datamunge_algorithms_KnapsackTrace trace;
  const datamunge_status status = solve(values, value_count, weights, weight_count, capacity, false, &trace);
  if (status != DATAMUNGE_OK) {
    memset(out, 0, sizeof *out);
    return status;
  }
  *out = trace.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_knapsack_branch_and_bound_trace(const int* values, size_t value_count,
                                                                      const int* weights, size_t weight_count, int capacity,
                                                                      datamunge_algorithms_KnapsackTrace* out) {
  return solve(values, value_count, weights, weight_count, capacity, true, out);
}


void datamunge_algorithms_knapsack_instances_free(datamunge_algorithms_KnapsackInstance* instances, size_t count) {
  if (!instances) return;
  for (size_t i = 0; i < count; ++i) {
    datamunge_free(instances[i].values);
    datamunge_free(instances[i].weights);
  }
  datamunge_free(instances);
}

datamunge_status datamunge_algorithms_knapsack_random_instances(const size_t* sizes, size_t count, int capacity_per_item,
                                                                uint32_t seed, int max_value, int max_weight,
                                                                datamunge_algorithms_KnapsackInstance** out) {
  *out = NULL;
  if (capacity_per_item < 0 || max_value <= 0 || max_weight <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "knapsack_random_instances: invalid ranges or capacity multiplier");
  for (size_t i = 0; i < count; ++i)
    if (capacity_per_item > 0 && sizes[i] > (size_t)(INT_MAX / capacity_per_item))
      return datamunge_error(DATAMUNGE_OVERFLOW, "knapsack_random_instances: capacity exceeds int");
  for (size_t i = 0; i < count; ++i)
    if (sizes[i] > (size_t)PTRDIFF_MAX / sizeof(int))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vector::_M_default_append");
  datamunge_random_MersenneTwister32* engine = (datamunge_random_MersenneTwister32*)datamunge_alloc(sizeof *engine);
  datamunge_algorithms_KnapsackInstance* result =
      (datamunge_algorithms_KnapsackInstance*)datamunge_calloc(count ? count : 1, sizeof *result);
  if (!engine || !result) {
    datamunge_free(engine);
    datamunge_free(result);
    return no_memory();
  }
  datamunge_random_MersenneTwister32_seed(engine, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister32_source(engine);
  for (size_t i = 0; i < count; ++i) {
    const size_t n = sizes[i];
    datamunge_algorithms_KnapsackInstance* instance = &result[i];
    instance->size = n;
    instance->capacity = capacity_per_item == 0 ? 0 : (int)n * capacity_per_item;
    instance->values = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
    instance->weights = (int*)datamunge_alloc((n ? n : 1) * sizeof(int));
    if (!instance->values || !instance->weights) {
      datamunge_algorithms_knapsack_instances_free(result, count);
      datamunge_free(engine);
      return no_memory();
    }
    uint64_t draw = 0;
    for (size_t k = 0; k < n; ++k) {
      datamunge_random_uniform_u64(&source, 1, (uint64_t)max_value, &draw);
      instance->values[k] = (int)draw;
    }
    for (size_t k = 0; k < n; ++k) {
      datamunge_random_uniform_u64(&source, 1, (uint64_t)max_weight, &draw);
      instance->weights[k] = (int)draw;
    }
  }
  datamunge_free(engine);
  *out = result;
  return DATAMUNGE_OK;
}
