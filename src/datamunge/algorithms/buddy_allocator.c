/** @file buddy_allocator.c
 *  @brief Binary buddy allocator over logical offsets, with sorted free sets per order. */
#include <datamunge/algorithms/buddy_allocator.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Sorted set of distinct offsets. */
typedef struct int_set {
  int* data;
  size_t size;
  size_t capacity;
} int_set;

/* One live allocation. */
typedef struct live {
  int offset;
  int order;
  int requested;
} live;

struct datamunge_algorithms_BuddyAllocator {
  int total;
  int min_block;
  int max_order;
  int_set* free_lists; /* max_order + 1 sets. */
  live* allocs;        /* Sorted by offset. */
  size_t alloc_count;
  size_t alloc_capacity;
};

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "buddy allocator: out of memory"); }

static int grow(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 4;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

/* First index with data[i] >= value. */
static size_t set_lower(const int_set* s, int value) {
  size_t lo = 0, hi = s->size;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (s->data[mid] < value) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static bool set_contains(const int_set* s, int value) {
  const size_t i = set_lower(s, value);
  return i < s->size && s->data[i] == value;
}

/* Inserts a value not yet present; capacity must have been reserved. */
static void set_insert(int_set* s, int value) {
  const size_t i = set_lower(s, value);
  if (i < s->size && s->data[i] == value) return;
  memmove(s->data + i + 1, s->data + i, (s->size - i) * sizeof(int));
  s->data[i] = value;
  ++s->size;
}

static void set_erase(int_set* s, int value) {
  const size_t i = set_lower(s, value);
  if (i == s->size || s->data[i] != value) return;
  memmove(s->data + i, s->data + i + 1, (s->size - i - 1) * sizeof(int));
  --s->size;
}

static size_t live_lower(const datamunge_algorithms_BuddyAllocator* a, int offset) {
  size_t lo = 0, hi = a->alloc_count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (a->allocs[mid].offset < offset) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static bool power_of_two(int value) { return value > 0 && (value & (value - 1)) == 0; }

static int block_size(const datamunge_algorithms_BuddyAllocator* a, int order) { return a->min_block << order; }

datamunge_status datamunge_algorithms_BuddyAllocator_create(int total_size, int min_block, datamunge_algorithms_BuddyAllocator** out) {
  *out = NULL;
  if (!power_of_two(total_size) || !power_of_two(min_block) || min_block > total_size)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "buddy dimensions must be positive powers of two with minimum<=total");
  datamunge_algorithms_BuddyAllocator* a = (datamunge_algorithms_BuddyAllocator*)datamunge_calloc(1, sizeof *a);
  if (!a) return no_memory();
  a->total = total_size;
  a->min_block = min_block;
  for (int ratio = total_size / min_block; ratio > 1; ratio /= 2) ++a->max_order;
  a->free_lists = (int_set*)datamunge_calloc((size_t)a->max_order + 1, sizeof(int_set));
  if (!a->free_lists || !grow((void**)&a->free_lists[a->max_order].data, &a->free_lists[a->max_order].capacity, 1, sizeof(int))) {
    datamunge_algorithms_BuddyAllocator_free(a);
    return no_memory();
  }
  set_insert(&a->free_lists[a->max_order], 0);
  *out = a;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_BuddyAllocator_clone(const datamunge_algorithms_BuddyAllocator* allocator,
                                                           datamunge_algorithms_BuddyAllocator** out) {
  *out = NULL;
  datamunge_algorithms_BuddyAllocator* a = (datamunge_algorithms_BuddyAllocator*)datamunge_calloc(1, sizeof *a);
  if (!a) return no_memory();
  a->total = allocator->total;
  a->min_block = allocator->min_block;
  a->max_order = allocator->max_order;
  a->free_lists = (int_set*)datamunge_calloc((size_t)a->max_order + 1, sizeof(int_set));
  if (!a->free_lists) goto oom;
  for (int k = 0; k <= a->max_order; ++k) {
    const int_set* src = &allocator->free_lists[k];
    if (!src->size) continue;
    if (!grow((void**)&a->free_lists[k].data, &a->free_lists[k].capacity, src->size, sizeof(int))) goto oom;
    memcpy(a->free_lists[k].data, src->data, src->size * sizeof(int));
    a->free_lists[k].size = src->size;
  }
  if (allocator->alloc_count) {
    if (!grow((void**)&a->allocs, &a->alloc_capacity, allocator->alloc_count, sizeof(live))) goto oom;
    memcpy(a->allocs, allocator->allocs, allocator->alloc_count * sizeof(live));
    a->alloc_count = allocator->alloc_count;
  }
  *out = a;
  return DATAMUNGE_OK;
oom:
  datamunge_algorithms_BuddyAllocator_free(a);
  return no_memory();
}

void datamunge_algorithms_BuddyAllocator_free(datamunge_algorithms_BuddyAllocator* allocator) {
  if (!allocator) return;
  if (allocator->free_lists)
    for (int k = 0; k <= allocator->max_order; ++k) datamunge_free(allocator->free_lists[k].data);
  datamunge_free(allocator->free_lists);
  datamunge_free(allocator->allocs);
  datamunge_free(allocator);
}

datamunge_status datamunge_algorithms_BuddyAllocator_order_for_size(const datamunge_algorithms_BuddyAllocator* allocator,
                                                                    int size, int* out) {
  if (size <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "buddy request must be positive");
  uint64_t block = (unsigned int)allocator->min_block;
  int order = 0;
  while (block < (unsigned int)size) {
    block *= 2;
    ++order;
  }
  *out = order;
  return DATAMUNGE_OK;
}

static datamunge_status allocate_impl(datamunge_algorithms_BuddyAllocator* a, int size, int* offset_out,
                                      datamunge_algorithms_BuddyAllocationTrace* trace) {
  *offset_out = -1;
  int desired = 0;
  DATAMUNGE_TRY(datamunge_algorithms_BuddyAllocator_order_for_size(a, size, &desired));
  if (trace) trace->desired_order = desired;
  int source = desired;
  while (source <= a->max_order) {
    if (trace) ++trace->orders_examined;
    if (a->free_lists[source].size) break;
    ++source;
  }
  if (source > a->max_order) return DATAMUNGE_OK;
  /* Reserve everything first so that a failure leaves the state unchanged. */
  for (int order = source; order > desired; --order) {
    int_set* s = &a->free_lists[order - 1];
    if (!grow((void**)&s->data, &s->capacity, s->size + 1, sizeof(int))) return no_memory();
  }
  if (!grow((void**)&a->allocs, &a->alloc_capacity, a->alloc_count + 1, sizeof(live))) return no_memory();
  if (trace && source > desired) {
    trace->splits = (datamunge_algorithms_BuddySplit*)datamunge_alloc((size_t)(source - desired) * sizeof *trace->splits);
    if (!trace->splits) return no_memory();
  }
  const int offset = a->free_lists[source].data[0];
  for (int order = source; order > desired; --order) {
    const int half = block_size(a, order - 1);
    set_insert(&a->free_lists[order - 1], offset + half);
    if (trace) {
      datamunge_algorithms_BuddySplit* split = &trace->splits[trace->split_count++];
      split->offset = offset;
      split->parent_order = order;
      split->half_size = half;
    }
  }
  const size_t i = live_lower(a, offset);
  memmove(a->allocs + i + 1, a->allocs + i, (a->alloc_count - i) * sizeof(live));
  a->allocs[i].offset = offset;
  a->allocs[i].order = desired;
  a->allocs[i].requested = size;
  ++a->alloc_count;
  set_erase(&a->free_lists[source], offset);
  if (trace) {
    trace->source_order = source;
    trace->offset = offset;
  }
  *offset_out = offset;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_BuddyAllocator_allocate(datamunge_algorithms_BuddyAllocator* allocator, int size,
                                                              int* offset) {
  return allocate_impl(allocator, size, offset, NULL);
}

datamunge_status datamunge_algorithms_BuddyAllocator_allocate_trace(datamunge_algorithms_BuddyAllocator* allocator, int size,
                                                                    datamunge_algorithms_BuddyAllocationTrace* out) {
  memset(out, 0, sizeof *out);
  out->requested = size;
  out->source_order = -1;
  out->offset = -1;
  int offset;
  const datamunge_status status = allocate_impl(allocator, size, &offset, out);
  if (status != DATAMUNGE_OK) datamunge_algorithms_BuddyAllocationTrace_free(out);
  return status;
}

static datamunge_status free_impl(datamunge_algorithms_BuddyAllocator* a, int offset,
                                  datamunge_algorithms_BuddyFreeTrace* trace) {
  const size_t index = live_lower(a, offset);
  if (index == a->alloc_count || a->allocs[index].offset != offset) return DATAMUNGE_OK;
  if (trace) {
    trace->probes = (datamunge_algorithms_BuddyProbe*)datamunge_alloc(((size_t)a->max_order + 1) * sizeof *trace->probes);
    if (!trace->probes) return no_memory();
  }
  int path_orders[64];
  int path_offsets[64];
  size_t merges = 0;
  int start = offset, order = a->allocs[index].order;
  while (order < a->max_order) {
    const int buddy = start ^ block_size(a, order);
    const bool available = set_contains(&a->free_lists[order], buddy);
    if (trace) {
      datamunge_algorithms_BuddyProbe* probe = &trace->probes[trace->probe_count++];
      probe->offset = start;
      probe->order = order;
      probe->buddy_offset = buddy;
      probe->buddy_free = available;
    }
    if (!available) break;
    path_orders[merges] = order;
    path_offsets[merges] = buddy;
    ++merges;
    start = buddy < start ? buddy : start;
    ++order;
  }
  int_set* target = &a->free_lists[order];
  if (!grow((void**)&target->data, &target->capacity, target->size + 1, sizeof(int))) return no_memory();
  set_insert(target, start);
  for (size_t i = 0; i < merges; ++i) set_erase(&a->free_lists[path_orders[i]], path_offsets[i]);
  memmove(a->allocs + index, a->allocs + index + 1, (a->alloc_count - index - 1) * sizeof(live));
  --a->alloc_count;
  if (trace) {
    trace->released = true;
    trace->final_offset = start;
    trace->final_order = order;
    trace->merges = merges;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_BuddyAllocator_release(datamunge_algorithms_BuddyAllocator* allocator, int offset) {
  return free_impl(allocator, offset, NULL);
}

datamunge_status datamunge_algorithms_BuddyAllocator_release_trace(datamunge_algorithms_BuddyAllocator* allocator, int offset,
                                                                   datamunge_algorithms_BuddyFreeTrace* out) {
  memset(out, 0, sizeof *out);
  out->requested_offset = offset;
  out->final_offset = -1;
  out->final_order = -1;
  const datamunge_status status = free_impl(allocator, offset, out);
  if (status != DATAMUNGE_OK) datamunge_algorithms_BuddyFreeTrace_free(out);
  return status;
}

int datamunge_algorithms_BuddyAllocator_allocated_bytes(const datamunge_algorithms_BuddyAllocator* allocator) {
  int total = 0;
  for (size_t i = 0; i < allocator->alloc_count; ++i) total += block_size(allocator, allocator->allocs[i].order);
  return total;
}

int datamunge_algorithms_BuddyAllocator_requested_bytes(const datamunge_algorithms_BuddyAllocator* allocator) {
  int total = 0;
  for (size_t i = 0; i < allocator->alloc_count; ++i) total += allocator->allocs[i].requested;
  return total;
}

int datamunge_algorithms_BuddyAllocator_max_order(const datamunge_algorithms_BuddyAllocator* allocator) {
  return allocator->max_order;
}

void datamunge_algorithms_BuddyAllocator_free_blocks_per_order(const datamunge_algorithms_BuddyAllocator* allocator,
                                                               int* counts) {
  for (int k = 0; k <= allocator->max_order; ++k) counts[k] = (int)allocator->free_lists[k].size;
}

datamunge_status datamunge_algorithms_BuddyAllocator_block_size(const datamunge_algorithms_BuddyAllocator* allocator,
                                                                int order, int* out) {
  if (order < 0 || order > allocator->max_order) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "buddy block order outside arena");
  *out = block_size(allocator, order);
  return DATAMUNGE_OK;
}

static int compare_blocks(const void* x, const void* y) {
  const int a = ((const datamunge_algorithms_BuddyBlock*)x)->offset, b = ((const datamunge_algorithms_BuddyBlock*)y)->offset;
  return (a > b) - (a < b);
}

void datamunge_algorithms_BuddySnapshot_free(datamunge_algorithms_BuddySnapshot* snapshot) {
  if (!snapshot) return;
  datamunge_free(snapshot->blocks);
  datamunge_free(snapshot->free_offsets);
  datamunge_free(snapshot->free_offset_starts);
  memset(snapshot, 0, sizeof *snapshot);
}

datamunge_status datamunge_algorithms_BuddyAllocator_snapshot(const datamunge_algorithms_BuddyAllocator* allocator,
                                                              datamunge_algorithms_BuddySnapshot* out) {
  const datamunge_algorithms_BuddyAllocator* a = allocator;
  memset(out, 0, sizeof *out);
  out->total_bytes = a->total;
  out->min_block = a->min_block;
  out->allocated_bytes = datamunge_algorithms_BuddyAllocator_allocated_bytes(a);
  out->requested_bytes = datamunge_algorithms_BuddyAllocator_requested_bytes(a);
  out->internal_fragmentation = out->allocated_bytes - out->requested_bytes;
  out->free_bytes = a->total - out->allocated_bytes;
  out->order_count = (size_t)a->max_order + 1;
  size_t free_total = 0;
  for (int k = 0; k <= a->max_order; ++k) free_total += a->free_lists[k].size;
  out->free_offset_starts = (size_t*)datamunge_alloc((out->order_count + 1) * sizeof(size_t));
  out->free_offsets = (int*)datamunge_alloc((free_total ? free_total : 1) * sizeof(int));
  out->blocks = (datamunge_algorithms_BuddyBlock*)datamunge_alloc((free_total + a->alloc_count ? free_total + a->alloc_count : 1) *
                                                                  sizeof *out->blocks);
  if (!out->free_offset_starts || !out->free_offsets || !out->blocks) {
    datamunge_algorithms_BuddySnapshot_free(out);
    return no_memory();
  }
  size_t w = 0;
  for (int k = 0; k <= a->max_order; ++k) {
    const int size = block_size(a, k);
    out->free_offset_starts[k] = w;
    for (size_t i = 0; i < a->free_lists[k].size; ++i) {
      const int offset = a->free_lists[k].data[i];
      out->free_offsets[w++] = offset;
      datamunge_algorithms_BuddyBlock* b = &out->blocks[out->block_count++];
      b->offset = offset;
      b->order = k;
      b->size = size;
      b->requested = 0;
      b->allocated = false;
    }
    if (a->free_lists[k].size) out->largest_free_block = size;
  }
  out->free_offset_starts[out->order_count] = w;
  for (size_t i = 0; i < a->alloc_count; ++i) {
    datamunge_algorithms_BuddyBlock* b = &out->blocks[out->block_count++];
    b->offset = a->allocs[i].offset;
    b->order = a->allocs[i].order;
    b->size = block_size(a, a->allocs[i].order);
    b->requested = a->allocs[i].requested;
    b->allocated = true;
  }
  /* Offsets are distinct (blocks partition the arena), so the order is unique. */
  qsort(out->blocks, out->block_count, sizeof *out->blocks, compare_blocks);
  return DATAMUNGE_OK;
}

void datamunge_algorithms_BuddyAllocationTrace_free(datamunge_algorithms_BuddyAllocationTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->splits);
  memset(trace, 0, sizeof *trace);
}

void datamunge_algorithms_BuddyFreeTrace_free(datamunge_algorithms_BuddyFreeTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}
