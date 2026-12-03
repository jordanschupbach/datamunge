/** @file burstsort.c
 *  @brief Flat burst-trie insertion, merge-sorted leaves and ordered collection (see burstsort.h). */
#include <datamunge/algorithms/burstsort.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_BurstSortTrace bs_trace;
typedef datamunge_algorithms_BurstSortNode bs_node;

/** @brief Growable size_t array. */
typedef struct bs_vec {
  size_t* data;
  size_t size, cap;
} bs_vec;

/** @brief Appends to a vector. */
static datamunge_status bs_push(bs_vec* v, size_t x) {
  if (v->size == v->cap) {
    const size_t cap = v->cap ? 2 * v->cap : 8;
    size_t* d = datamunge_realloc(v->data, cap * sizeof *d);
    if (!d) return DATAMUNGE_NO_MEMORY;
    v->data = d;
    v->cap = cap;
  }
  v->data[v->size++] = x;
  return DATAMUNGE_OK;
}

/** @brief Grows an array of @p elem-byte items to hold @p need. */
static datamunge_status bs_grow(void** p, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t next = *cap ? 2 * *cap : 8;
  while (next < need) next *= 2;
  void* q = datamunge_realloc(*p, next * elem);
  if (!q) return DATAMUNGE_NO_MEMORY;
  *p = q;
  *cap = next;
  return DATAMUNGE_OK;
}

/** @brief Checked counter addition. */
static datamunge_status bs_add(size_t* target, size_t amount) {
  if (amount > SIZE_MAX - *target) return datamunge_error(DATAMUNGE_OVERFLOW, "burstsort trace counter overflow");
  *target += amount;
  return DATAMUNGE_OK;
}

/** @brief Private slot. */
typedef struct bs_slot {
  size_t node;
  unsigned char value;
  size_t child;
  bs_vec bucket;
} bs_slot;

/** @brief Kernel state. */
typedef struct bs_state {
  const datamunge_text* in;
  bs_trace* t; /* NULL: ordinary */
  bs_node* nodes;
  size_t node_count, node_cap;
  size_t* handles; /* node_cap*256 */
  bs_slot* slots;
  size_t slot_count, slot_cap;
  bs_vec pending_node, pending_id;
  bs_vec term_node, term_id;
  size_t* term_pool;
  size_t* tmp;
  size_t* slot_cmp; /* comparator counter for the current leaf */
  bs_vec frame_node, frame_next;
} bs_state;

/** @brief Adds a node. */
static datamunge_status bs_new_node(bs_state* s, size_t parent, unsigned char incoming, size_t depth) {
  const size_t old_cap = s->node_cap;
  DATAMUNGE_TRY(bs_grow((void**)&s->nodes, &s->node_cap, s->node_count + 1, sizeof *s->nodes));
  if (s->node_cap != old_cap) {
    size_t* h = datamunge_realloc(s->handles, s->node_cap * 256 * sizeof(size_t));
    if (!h) {
      s->node_cap = old_cap;
      return DATAMUNGE_NO_MEMORY;
    }
    s->handles = h;
  }
  bs_node* n = &s->nodes[s->node_count];
  memset(n, 0, sizeof *n);
  n->parent = parent;
  n->incoming_byte = incoming;
  n->depth = depth;
  memset(s->handles + s->node_count * 256, 0, 256 * sizeof(size_t));
  ++s->node_count;
  return DATAMUNGE_OK;
}

/** @brief std::string::compare ordering, ties by id. */
static datamunge_status bs_less(bs_state* s, size_t a, size_t b, int* out) {
  if (s->t) {
    DATAMUNGE_TRY(bs_add(&s->t->leaf_comparisons, 1));
    DATAMUNGE_TRY(bs_add(s->slot_cmp, 1));
  }
  const datamunge_text x = s->in[a], y = s->in[b];
  const size_t m = x.size < y.size ? x.size : y.size;
  int order = m ? memcmp(x.data, y.data, m) : 0;
  if (!order) order = x.size < y.size ? -1 : (x.size > y.size ? 1 : 0);
  *out = order < 0 || (order == 0 && a < b);
  return DATAMUNGE_OK;
}

/** @brief Top-down merge sort of a[lo,hi). */
static datamunge_status bs_msort(bs_state* s, size_t* a, size_t lo, size_t hi) {
  if (hi - lo < 2) return DATAMUNGE_OK;
  const size_t mid = lo + (hi - lo) / 2;
  DATAMUNGE_TRY(bs_msort(s, a, lo, mid));
  DATAMUNGE_TRY(bs_msort(s, a, mid, hi));
  size_t i = lo, j = mid, k = lo;
  while (i < mid && j < hi) {
    int right_first = 0;
    DATAMUNGE_TRY(bs_less(s, a[j], a[i], &right_first));
    s->tmp[k++] = right_first ? a[j++] : a[i++];
  }
  while (i < mid) s->tmp[k++] = a[i++];
  while (j < hi) s->tmp[k++] = a[j++];
  memcpy(a + lo, s->tmp + lo, (hi - lo) * sizeof *a);
  return DATAMUNGE_OK;
}

/** @brief Insertion phase. */
static datamunge_status bs_insert(bs_state* s, size_t count, datamunge_algorithms_BurstSortOptions o) {
  bs_trace* t = s->t;
  size_t burst_cap = 0;
  DATAMUNGE_TRY(bs_new_node(s, 0, 0, 0));
  for (size_t original = 0; original < count; ++original) {
    DATAMUNGE_TRY(bs_push(&s->pending_node, 0));
    DATAMUNGE_TRY(bs_push(&s->pending_id, original));
    while (s->pending_node.size) {
      const size_t wn = s->pending_node.data[--s->pending_node.size];
      const size_t wid = s->pending_id.data[--s->pending_id.size];
      const size_t depth = s->nodes[wn].depth;
      ++s->nodes[wn].strings;
      if (t) DATAMUNGE_TRY(bs_add(&t->insertion_visits, 1));
      const datamunge_text text = s->in[wid];
      if (depth == text.size) {
        DATAMUNGE_TRY(bs_push(&s->term_node, wn));
        DATAMUNGE_TRY(bs_push(&s->term_id, wid));
        continue;
      }
      const unsigned char value = (unsigned char)text.data[depth];
      if (t) DATAMUNGE_TRY(bs_add(&t->byte_routes, 1));
      size_t handle = s->handles[wn * 256 + value];
      if (!handle) {
        DATAMUNGE_TRY(bs_grow((void**)&s->slots, &s->slot_cap, s->slot_count + 1, sizeof *s->slots));
        bs_slot* ns = &s->slots[s->slot_count++];
        memset(ns, 0, sizeof *ns);
        ns->node = wn;
        ns->value = value;
        handle = s->slot_count;
        s->handles[wn * 256 + value] = handle;
      }
      const size_t slot = handle - 1;
      if (s->slots[slot].child) {
        DATAMUNGE_TRY(bs_push(&s->pending_node, s->slots[slot].child));
        DATAMUNGE_TRY(bs_push(&s->pending_id, wid));
        continue;
      }
      DATAMUNGE_TRY(bs_push(&s->slots[slot].bucket, wid));
      if (s->slots[slot].bucket.size > o.bucket_capacity) {
        if (o.max_nodes && s->node_count >= o.max_nodes)
          return datamunge_error(DATAMUNGE_LENGTH_ERROR, "burstsort node budget exceeded");
        const size_t child = s->node_count;
        DATAMUNGE_TRY(bs_new_node(s, wn, value, depth + 1));
        s->slots[slot].child = child;
        bs_vec red = s->slots[slot].bucket;
        memset(&s->slots[slot].bucket, 0, sizeof red);
        datamunge_status st = DATAMUNGE_OK;
        if (t) {
          st = bs_grow((void**)&t->bursts, &burst_cap, t->burst_count + 1, sizeof *t->bursts);
          if (st == DATAMUNGE_OK) {
            datamunge_algorithms_BurstSortBurst* b = &t->bursts[t->burst_count++];
            b->node = wn;
            b->value = value;
            b->child = child;
            b->child_depth = depth + 1;
            b->strings = red.size;
            b->trigger_input_index = wid;
            st = bs_add(&t->redistributed_strings, red.size);
            if (t->max_depth < depth + 1) t->max_depth = depth + 1;
          }
        }
        for (size_t i = red.size; i > 0 && st == DATAMUNGE_OK; --i) {
          st = bs_push(&s->pending_node, child);
          if (st == DATAMUNGE_OK) st = bs_push(&s->pending_id, red.data[i - 1]);
        }
        datamunge_free(red.data);
        if (st != DATAMUNGE_OK) return st;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Groups terminal ids per node, stably. */
static datamunge_status bs_group_terminals(bs_state* s) {
  const size_t m = s->term_id.size;
  s->term_pool = datamunge_alloc((m ? m : 1) * sizeof(size_t));
  if (!s->term_pool) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < m; ++i) ++s->nodes[s->term_node.data[i]].terminal_count;
  size_t at = 0;
  for (size_t v = 0; v < s->node_count; ++v) {
    s->nodes[v].terminal_begin = at;
    at += s->nodes[v].terminal_count;
    s->nodes[v].terminal_count = 0;
  }
  for (size_t i = 0; i < m; ++i) {
    bs_node* n = &s->nodes[s->term_node.data[i]];
    s->term_pool[n->terminal_begin + n->terminal_count++] = s->term_id.data[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Starts scanning @p node after emitting its terminals. */
static datamunge_status bs_enter(bs_state* s, size_t node, size_t* order, size_t* emitted) {
  const bs_node* n = &s->nodes[node];
  memcpy(order + *emitted, s->term_pool + n->terminal_begin, n->terminal_count * sizeof(size_t));
  *emitted += n->terminal_count;
  DATAMUNGE_TRY(bs_push(&s->frame_node, node));
  return bs_push(&s->frame_next, 0);
}

/** @brief Ordered collection with leaf sorting. */
static datamunge_status bs_collect(bs_state* s, size_t count, size_t* order) {
  bs_trace* t = s->t;
  size_t emitted = 0, slot_cap = 0, pool_cap = 0, pool_size = 0;
  s->tmp = datamunge_alloc(count * sizeof(size_t));
  if (!s->tmp) return DATAMUNGE_NO_MEMORY;
  DATAMUNGE_TRY(bs_enter(s, 0, order, &emitted));
  while (s->frame_node.size) {
    const size_t top = s->frame_node.size - 1;
    const size_t node = s->frame_node.data[top];
    if (s->frame_next.data[top] == 256) {
      --s->frame_node.size;
      --s->frame_next.size;
      continue;
    }
    const size_t value = s->frame_next.data[top]++;
    if (t) DATAMUNGE_TRY(bs_add(&t->collection_slot_scans, 1));
    const size_t handle = s->handles[node * 256 + value];
    if (!handle) continue;
    bs_slot* sl = &s->slots[handle - 1];
    const size_t child = sl->child;
    datamunge_algorithms_BurstSortSlot* obs = NULL;
    if (t) {
      DATAMUNGE_TRY(bs_grow((void**)&t->slots, &slot_cap, t->slot_count + 1, sizeof *t->slots));
      obs = &t->slots[t->slot_count];
      memset(obs, 0, sizeof *obs);
      obs->node = node;
      obs->value = (unsigned char)value;
      obs->child = child;
      obs->strings = child ? s->nodes[child].strings : sl->bucket.size;
      obs->indices_begin = pool_size;
      if (!child) {
        const size_t need = pool_size + sl->bucket.size;
        size_t cap = pool_cap;
        DATAMUNGE_TRY(bs_grow((void**)&t->slot_input_indices, &cap, need, sizeof(size_t)));
        cap = pool_cap;
        DATAMUNGE_TRY(bs_grow((void**)&t->slot_sorted_indices, &cap, need, sizeof(size_t)));
        pool_cap = cap;
        if (sl->bucket.size) memcpy(t->slot_input_indices + pool_size, sl->bucket.data, sl->bucket.size * sizeof(size_t));
        obs->indices_count = sl->bucket.size;
      }
    }
    if (child) {
      if (t) ++t->slot_count;
      DATAMUNGE_TRY(bs_enter(s, child, order, &emitted));
    } else {
      size_t local = 0;
      s->slot_cmp = obs ? &obs->sort_comparisons : &local;
      DATAMUNGE_TRY(bs_msort(s, sl->bucket.data, 0, sl->bucket.size));
      if (sl->bucket.size) memcpy(order + emitted, sl->bucket.data, sl->bucket.size * sizeof(size_t));
      emitted += sl->bucket.size;
      if (t) {
        if (sl->bucket.size) memcpy(t->slot_sorted_indices + pool_size, sl->bucket.data, sl->bucket.size * sizeof(size_t));
        pool_size += sl->bucket.size;
        ++t->slot_count;
      }
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Releases kernel state. */
static void bs_state_free(bs_state* s) {
  datamunge_free(s->nodes);
  datamunge_free(s->handles);
  for (size_t i = 0; i < s->slot_count; ++i) datamunge_free(s->slots[i].bucket.data);
  datamunge_free(s->slots);
  datamunge_free(s->pending_node.data);
  datamunge_free(s->pending_id.data);
  datamunge_free(s->term_node.data);
  datamunge_free(s->term_id.data);
  datamunge_free(s->term_pool);
  datamunge_free(s->tmp);
  datamunge_free(s->frame_node.data);
  datamunge_free(s->frame_next.data);
}

/** @brief Shared driver for count >= 2. */
static datamunge_status bs_run(const datamunge_text* in, size_t count, datamunge_algorithms_BurstSortOptions o, bs_trace* t,
                               size_t* order) {
  bs_state s;
  memset(&s, 0, sizeof s);
  s.in = in;
  s.t = t;
  datamunge_status st = bs_insert(&s, count, o);
  if (st == DATAMUNGE_OK) st = bs_group_terminals(&s);
  if (st == DATAMUNGE_OK) st = bs_collect(&s, count, order);
  if (st == DATAMUNGE_OK && t) {
    t->nodes = s.nodes;
    t->node_count = s.node_count;
    t->terminal_indices = s.term_pool;
    s.nodes = NULL;
    s.term_pool = NULL;
  }
  bs_state_free(&s);
  return st;
}

datamunge_status datamunge_algorithms_burstsort(const datamunge_text* in, size_t count, datamunge_algorithms_BurstSortOptions o,
                                                size_t* order) {
  if (!o.bucket_capacity) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "burstsort bucket capacity must be positive");
  if (count < 2) {
    for (size_t i = 0; i < count; ++i) order[i] = i;
    return DATAMUNGE_OK;
  }
  return bs_run(in, count, o, NULL, order);
}

void datamunge_algorithms_BurstSortTrace_free(bs_trace* t) {
  if (!t) return;
  datamunge_free(t->output_input_indices);
  datamunge_free(t->nodes);
  datamunge_free(t->terminal_indices);
  datamunge_free(t->slots);
  datamunge_free(t->slot_input_indices);
  datamunge_free(t->slot_sorted_indices);
  datamunge_free(t->bursts);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_burstsort_trace(const datamunge_text* in, size_t count,
                                                      datamunge_algorithms_BurstSortOptions o, bs_trace* out) {
  memset(out, 0, sizeof *out);
  if (!o.bucket_capacity) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "burstsort bucket capacity must be positive");
  out->bucket_capacity = o.bucket_capacity;
  out->shortcut = true;
  out->count = count;
  out->output_input_indices = datamunge_calloc(count ? count : 1, sizeof(size_t));
  if (!out->output_input_indices) {
    datamunge_algorithms_BurstSortTrace_free(out);
    return DATAMUNGE_NO_MEMORY;
  }
  if (count < 2) return DATAMUNGE_OK; /* historical shortcut: indices are zero */
  out->shortcut = false;
  const datamunge_status s = bs_run(in, count, o, out, out->output_input_indices);
  if (s != DATAMUNGE_OK) datamunge_algorithms_BurstSortTrace_free(out);
  return s;
}

datamunge_status datamunge_algorithms_burstsort_prefix(const bs_node* nodes, size_t node_count, size_t node, char** prefix,
                                                       size_t* size) {
  *prefix = NULL;
  *size = 0;
  if (node >= node_count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "burstsort node is absent");
  if (nodes[0].parent || nodes[0].depth)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "burstsort root metadata is malformed");
  size_t len = 0;
  for (size_t v = node; v;) {
    const bs_node* cur = &nodes[v];
    if (cur->parent >= v) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "burstsort parent is not an earlier node");
    const bs_node* par = &nodes[cur->parent];
    if (par->depth == SIZE_MAX || cur->depth != par->depth + 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "burstsort prefix depths are inconsistent");
    ++len;
    v = cur->parent;
  }
  char* p = datamunge_alloc(len + 1);
  if (!p) return DATAMUNGE_NO_MEMORY;
  size_t at = len;
  for (size_t v = node; v; v = nodes[v].parent) p[--at] = (char)nodes[v].incoming_byte;
  p[len] = '\0';
  *prefix = p;
  *size = len;
  return DATAMUNGE_OK;
}
