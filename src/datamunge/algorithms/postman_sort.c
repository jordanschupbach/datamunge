/** @file postman_sort.c
 *  @brief Byte-MSD recursion with stable distribution, insertion fallback and checked event
 *         counters (see postman_sort.h). */
#include <datamunge/algorithms/postman_sort.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <stdint.h>
#include <string.h>

/** @brief Per-run state. */
typedef struct pm_ctx {
  datamunge_algorithms_PostmanOptions options;
  uint32_t* a;
  datamunge_algorithms_PostmanRun* run;
  datamunge_algorithms_PostmanTrace* trace; /* NULL unless capturing */
  size_t entries, node_cap;
} pm_ctx;

/** @brief Admits one selected event and bumps @p counter. */
static datamunge_status pm_event(pm_ctx* c, size_t* counter) {
  if (c->run->operations == SIZE_MAX || (c->options.max_operations && c->run->operations >= c->options.max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "postman work cap");
  ++c->run->operations;
  ++*counter;
  return DATAMUNGE_OK;
}

/** @brief Appends a node record. */
static datamunge_status pm_push(pm_ctx* c, const datamunge_algorithms_PostmanNode* node) {
  datamunge_algorithms_PostmanTrace* t = c->trace;
  if (t->node_count == c->node_cap) {
    const size_t grow = c->node_cap ? c->node_cap * 2 : 8;
    if (grow > SIZE_MAX / sizeof *t->nodes) return datamunge_error(DATAMUNGE_NO_MEMORY, "postman: out of memory");
    datamunge_algorithms_PostmanNode* p =
        (datamunge_algorithms_PostmanNode*)datamunge_realloc(t->nodes, grow * sizeof *p);
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "postman: out of memory");
    t->nodes = p;
    c->node_cap = grow;
  }
  t->nodes[t->node_count++] = *node;
  return DATAMUNGE_OK;
}

/** @brief Processes the half-open range [lo, hi) at byte @p shift. */
static datamunge_status pm_recurse(pm_ctx* c, size_t lo, size_t hi, int shift) {
  datamunge_algorithms_PostmanRun* r = c->run;
  uint32_t* a = c->a;
  ++r->nodes;
  const bool insertion = hi - lo <= c->options.insertion_cutoff || shift < 0;
  datamunge_algorithms_PostmanNode node;
  memset(&node, 0, sizeof node);
  node.lo = lo;
  node.hi = hi;
  node.shift = shift;
  node.insertion = insertion;
  if (c->trace) {
    const size_t cost = insertion ? 1 : 514;
    if (cost > SIZE_MAX - c->entries || (c->options.max_trace_entries && cost > c->options.max_trace_entries - c->entries))
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "postman history cap");
    c->entries += cost;
  }
  if (insertion) {
    if (c->trace) DATAMUNGE_TRY(pm_push(c, &node));
    for (size_t i = lo + 1; i < hi; ++i) {
      const uint32_t key = a[i];
      size_t j = i;
      while (j > lo) {
        DATAMUNGE_TRY(pm_event(c, &r->comparisons));
        if (!(a[j - 1] > key)) break;
        DATAMUNGE_TRY(pm_event(c, &r->moves));
        a[j] = a[j - 1];
        --j;
      }
      DATAMUNGE_TRY(pm_event(c, &r->moves));
      a[j] = key;
    }
    return DATAMUNGE_OK;
  }
  ++r->radix_nodes;
  size_t count[257] = {0};
  for (size_t i = lo; i < hi; ++i) {
    DATAMUNGE_TRY(pm_event(c, &r->key_scans));
    ++count[((a[i] >> shift) & 255u) + 1];
  }
  for (size_t i = 0; i < 256; ++i) node.counts[i] = count[i + 1];
  for (size_t i = 1; i < 257; ++i) {
    DATAMUNGE_TRY(pm_event(c, &r->prefix_steps));
    count[i] += count[i - 1];
  }
  memcpy(node.offsets, count, sizeof count);
  if (c->trace) DATAMUNGE_TRY(pm_push(c, &node));
  uint32_t* tmp = (uint32_t*)datamunge_alloc((hi - lo) * sizeof *tmp);
  if (!tmp) return datamunge_error(DATAMUNGE_NO_MEMORY, "postman: out of memory");
  size_t cursor[256];
  memcpy(cursor, count, sizeof cursor);
  datamunge_status st = DATAMUNGE_OK;
  for (size_t i = lo; i < hi && st == DATAMUNGE_OK; ++i) {
    st = pm_event(c, &r->distributions);
    if (st == DATAMUNGE_OK) tmp[cursor[(a[i] >> shift) & 255u]++] = a[i];
  }
  for (size_t i = lo; i < hi && st == DATAMUNGE_OK; ++i) {
    st = pm_event(c, &r->copybacks);
    if (st == DATAMUNGE_OK) a[i] = tmp[i - lo];
  }
  datamunge_free(tmp);
  if (st != DATAMUNGE_OK) return st;
  for (size_t i = 0; i < 256; ++i)
    if (count[i + 1] - count[i] > 1) DATAMUNGE_TRY(pm_recurse(c, lo + count[i], lo + count[i + 1], shift - 8));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_postman_sort(uint32_t* a, size_t n, datamunge_algorithms_PostmanOptions options,
                                                   datamunge_algorithms_PostmanRun* run) {
  datamunge_algorithms_PostmanRun local;
  if (!run) run = &local;
  memset(run, 0, sizeof *run);
  pm_ctx c = {options, a, run, NULL, 0, 0};
  return n > 1 ? pm_recurse(&c, 0, n, 24) : DATAMUNGE_OK;
}

void datamunge_algorithms_PostmanTrace_free(datamunge_algorithms_PostmanTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->nodes);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_postman_sort_trace(uint32_t* a, size_t n,
                                                         datamunge_algorithms_PostmanOptions options,
                                                         datamunge_algorithms_PostmanTrace* out) {
  memset(out, 0, sizeof *out);
  pm_ctx c = {options, a, &out->run, out, 0, 0};
  const datamunge_status st = n > 1 ? pm_recurse(&c, 0, n, 24) : DATAMUNGE_OK;
  if (st != DATAMUNGE_OK) datamunge_algorithms_PostmanTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_postman_uniform_keys(size_t count, uint64_t seed, size_t max_keys,
                                                           uint32_t** out) {
  *out = NULL;
  if (max_keys && count > max_keys) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "postman fixture count");
  if (count > (size_t)PTRDIFF_MAX / sizeof(uint32_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "cannot create std::vector larger than max_size()");
  uint32_t* keys = (uint32_t*)datamunge_alloc(count * sizeof *keys);
  if (!keys) return datamunge_error(DATAMUNGE_NO_MEMORY, "postman: out of memory");
  datamunge_random_MersenneTwister64 rng;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  for (size_t i = 0; i < count; ++i) keys[i] = (uint32_t)datamunge_random_MersenneTwister64_next(&rng);
  *out = keys;
  return DATAMUNGE_OK;
}
