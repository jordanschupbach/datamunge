/** @file kdtree.c
 *  @brief Deterministic balanced build and widened nearest/k/radius traversals. */
#include <datamunge/geometry/kdtree.h>

#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_geometry_Point2D kd_pt;

#define KD_NONE SIZE_MAX

typedef struct kd_node {
  kd_pt point;
  size_t index; /* original identity */
  int axis;
  size_t left, right; /* node slots, KD_NONE when absent */
} kd_node;

struct datamunge_geometry_KDTree2D {
  kd_node* nodes;
  size_t size;
  size_t root;
};

typedef struct kd_item {
  kd_pt point;
  size_t index;
} kd_item;

static int kd_item_less(const kd_item* a, const kd_item* b, int axis) {
  const double a0 = axis ? a->point.y : a->point.x, b0 = axis ? b->point.y : b->point.x;
  const double a1 = axis ? a->point.x : a->point.y, b1 = axis ? b->point.x : b->point.y;
  if (a0 < b0) return 1;
  if (b0 < a0) return 0;
  if (a1 < b1) return 1;
  if (b1 < a1) return 0;
  return a->index < b->index;
}

static int kd_cmp_x(const void* x, const void* y) {
  const kd_item* a = (const kd_item*)x;
  const kd_item* b = (const kd_item*)y;
  return kd_item_less(a, b, 0) ? -1 : kd_item_less(b, a, 0) ? 1 : 0;
}

static int kd_cmp_y(const void* x, const void* y) {
  const kd_item* a = (const kd_item*)x;
  const kd_item* b = (const kd_item*)y;
  return kd_item_less(a, b, 1) ? -1 : kd_item_less(b, a, 1) ? 1 : 0;
}

/* The order is total on finite points (unique indices), so the median subsets are unique. */
static size_t kd_build(datamunge_geometry_KDTree2D* t, kd_item* items, size_t lo, size_t hi, size_t depth,
                       size_t* used) {
  if (lo == hi) return KD_NONE;
  const int axis = (int)(depth % 2);
  const size_t mid = lo + (hi - lo) / 2;
  qsort(items + lo, hi - lo, sizeof(kd_item), axis ? kd_cmp_y : kd_cmp_x);
  const size_t slot = (*used)++;
  kd_node* node = &t->nodes[slot];
  node->point = items[mid].point;
  node->index = items[mid].index;
  node->axis = axis;
  const size_t left = kd_build(t, items, lo, mid, depth + 1, used);
  const size_t right = kd_build(t, items, mid + 1, hi, depth + 1, used);
  t->nodes[slot].left = left;
  t->nodes[slot].right = right;
  return slot;
}

static datamunge_status kd_validate(kd_pt q) {
  if (!isfinite(q.x) || !isfinite(q.y)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KDTree finite point");
  return DATAMUNGE_OK;
}

static datamunge_status kd_distance(kd_pt a, kd_pt b, long double* out) {
  // Materialize the widened operands before the call for TinyCC's x87 code generation.
  const long double dx = (long double)a.x - b.x;
  const long double dy = (long double)a.y - b.y;
  const long double d = hypotl(dx, dy);
  if (!isfinite(d)) return datamunge_error(DATAMUNGE_OVERFLOW, "KDTree widened distance");
  *out = d;
  return DATAMUNGE_OK;
}

static long double kd_coordinate(kd_pt p, int axis) { return axis ? p.y : p.x; }

datamunge_status datamunge_geometry_KDTree2D_create(const datamunge_geometry_Point2D* points, size_t n,
                                                    size_t max_points, datamunge_geometry_KDTree2D** out) {
  *out = NULL;
  for (size_t i = 0; i < n; ++i) DATAMUNGE_TRY(kd_validate(points[i]));
  if ((max_points && n > max_points) || n > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KDTree complete points");
  datamunge_geometry_KDTree2D* t = (datamunge_geometry_KDTree2D*)datamunge_calloc(1, sizeof *t);
  kd_item* items = (kd_item*)datamunge_calloc(n ? n : 1, sizeof(kd_item));
  if (t) t->nodes = (kd_node*)datamunge_calloc(n ? n : 1, sizeof(kd_node));
  if (!t || !items || !t->nodes) {
    datamunge_free(items);
    datamunge_geometry_KDTree2D_free(t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
  }
  for (size_t i = 0; i < n; ++i) {
    items[i].point = points[i];
    items[i].index = i;
  }
  size_t used = 0;
  t->size = n;
  t->root = kd_build(t, items, 0, n, 0, &used);
  datamunge_free(items);
  *out = t;
  return DATAMUNGE_OK;
}

void datamunge_geometry_KDTree2D_free(datamunge_geometry_KDTree2D* tree) {
  if (!tree) return;
  datamunge_free(tree->nodes);
  datamunge_free(tree);
}

size_t datamunge_geometry_KDTree2D_size(const datamunge_geometry_KDTree2D* tree) { return tree ? tree->size : 0; }

typedef struct kd_best {
  long double distance;
  size_t node; /* KD_NONE until the first visit */
} kd_best;

typedef struct kd_rec {
  datamunge_geometry_KDNearestTrace* t;
  size_t cap;
  size_t capacity;
} kd_rec;

static datamunge_status kd_admit(kd_rec* r) {
  if (r->t && ((r->cap && r->t->probe_count >= r->cap) ||
               r->t->probe_count == SIZE_MAX / sizeof(datamunge_geometry_KDNearestProbe)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KDTree actual record ceiling");
  return DATAMUNGE_OK;
}

static datamunge_status kd_push(kd_rec* r, const datamunge_geometry_KDNearestProbe* p) {
  datamunge_geometry_KDNearestTrace* t = r->t;
  if (t->probe_count == r->capacity) {
    const size_t cap = r->capacity ? r->capacity * 2 : 16;
    datamunge_geometry_KDNearestProbe* grown =
        (datamunge_geometry_KDNearestProbe*)datamunge_realloc(t->probes, cap * sizeof *grown);
    if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
    t->probes = grown;
    r->capacity = cap;
  }
  t->probes[t->probe_count++] = *p;
  return DATAMUNGE_OK;
}

static datamunge_status kd_nearest(const datamunge_geometry_KDTree2D* tree, size_t slot, kd_pt q, kd_best* best,
                                   kd_rec* r) {
  if (slot == KD_NONE) return DATAMUNGE_OK;
  const kd_node* node = &tree->nodes[slot];
  DATAMUNGE_TRY(kd_admit(r));
  const kd_best before = *best;
  long double measure = 0;
  DATAMUNGE_TRY(kd_distance(q, node->point, &measure));
  if (best->node == KD_NONE || measure < best->distance ||
      (measure == best->distance && node->index < tree->nodes[best->node].index)) {
    best->distance = measure;
    best->node = slot;
  }
  if (r->t) {
    ++r->t->work.visited_nodes;
    datamunge_geometry_KDNearestProbe p;
    memset(&p, 0, sizeof p);
    p.action = DATAMUNGE_GEOMETRY_KD_PROBE_VISIT;
    p.original_index = node->index;
    p.child_index = KD_NONE;
    p.axis = node->axis;
    p.measure = measure;
    p.best_index_before = before.node != KD_NONE ? tree->nodes[before.node].index : KD_NONE;
    p.best_index_after = tree->nodes[best->node].index;
    p.best_distance_before = before.distance;
    p.best_distance_after = best->distance;
    p.explore_far = false;
    DATAMUNGE_TRY(kd_push(r, &p));
  }
  const long double diff = kd_coordinate(q, node->axis) - kd_coordinate(node->point, node->axis);
  const size_t near_slot = diff < 0 ? node->left : node->right, far_slot = diff < 0 ? node->right : node->left;
  DATAMUNGE_TRY(kd_nearest(tree, near_slot, q, best, r));
  if (far_slot != KD_NONE) {
    DATAMUNGE_TRY(kd_admit(r));
    const long double bound = fabsl(diff);
    const bool explore = bound <= best->distance;
    if (r->t) {
      ++r->t->work.plane_tests;
      r->t->work.pruned_subtrees += !explore;
      datamunge_geometry_KDNearestProbe p;
      memset(&p, 0, sizeof p);
      p.action = DATAMUNGE_GEOMETRY_KD_PROBE_FAR_PLANE;
      p.original_index = node->index;
      p.child_index = tree->nodes[far_slot].index;
      p.axis = node->axis;
      p.measure = bound;
      p.best_index_before = tree->nodes[best->node].index;
      p.best_index_after = tree->nodes[best->node].index;
      p.best_distance_before = best->distance;
      p.best_distance_after = best->distance;
      p.explore_far = explore;
      DATAMUNGE_TRY(kd_push(r, &p));
    }
    if (explore) DATAMUNGE_TRY(kd_nearest(tree, far_slot, q, best, r));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_KDTree2D_nearest(const datamunge_geometry_KDTree2D* tree,
                                                     datamunge_geometry_Point2D query,
                                                     datamunge_geometry_Point2D* out) {
  DATAMUNGE_TRY(kd_validate(query));
  if (!tree || tree->root == KD_NONE) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "KDTree nearest on empty");
  kd_best best = {INFINITY, KD_NONE};
  kd_rec r = {NULL, 0, 0};
  DATAMUNGE_TRY(kd_nearest(tree, tree->root, query, &best, &r));
  *out = tree->nodes[best.node].point;
  return DATAMUNGE_OK;
}

void datamunge_geometry_KDNearestTrace_free(datamunge_geometry_KDNearestTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->points);
  datamunge_free(trace->probes);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_geometry_KDTree2D_nearest_trace(const datamunge_geometry_KDTree2D* tree,
                                                           datamunge_geometry_Point2D query, size_t max_entries,
                                                           datamunge_geometry_KDNearestTrace* out) {
  memset(out, 0, sizeof *out);
  DATAMUNGE_TRY(kd_validate(query));
  if (!tree || tree->root == KD_NONE) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "KDTree nearest on empty");
  out->query = query;
  out->points = (kd_pt*)datamunge_calloc(tree->size, sizeof(kd_pt));
  if (!out->points) return datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
  out->point_count = tree->size;
  for (size_t i = 0; i < tree->size; ++i) out->points[tree->nodes[i].index] = tree->nodes[i].point;
  kd_best best = {INFINITY, KD_NONE};
  kd_rec r = {out, max_entries, 0};
  const datamunge_status st = kd_nearest(tree, tree->root, query, &best, &r);
  if (st != DATAMUNGE_OK) {
    datamunge_geometry_KDNearestTrace_free(out);
    return st;
  }
  out->point = tree->nodes[best.node].point;
  out->original_index = tree->nodes[best.node].index;
  out->distance = best.distance;
  return DATAMUNGE_OK;
}

/* Max-heap of (distance, original index): the root is the worst retained candidate. */
typedef struct kd_entry {
  long double distance;
  size_t node;
  size_t index;
} kd_entry;

static int kd_entry_less(const kd_entry* a, const kd_entry* b) {
  return a->distance < b->distance || (a->distance == b->distance && a->index < b->index);
}

static void kd_heap_sift_down(kd_entry* h, size_t n, size_t i) {
  for (;;) {
    size_t l = 2 * i + 1, big = i;
    if (l < n && kd_entry_less(&h[big], &h[l])) big = l;
    if (l + 1 < n && kd_entry_less(&h[big], &h[l + 1])) big = l + 1;
    if (big == i) return;
    const kd_entry tmp = h[i];
    h[i] = h[big];
    h[big] = tmp;
    i = big;
  }
}

static void kd_heap_push(kd_entry* h, size_t* n, kd_entry e) {
  size_t i = (*n)++;
  h[i] = e;
  while (i > 0) {
    const size_t p = (i - 1) / 2;
    if (!kd_entry_less(&h[p], &h[i])) break;
    const kd_entry tmp = h[i];
    h[i] = h[p];
    h[p] = tmp;
    i = p;
  }
}

typedef struct kd_heap {
  kd_entry* h;
  size_t n, k;
} kd_heap;

static datamunge_status kd_k(const datamunge_geometry_KDTree2D* tree, size_t slot, kd_pt q, kd_heap* heap) {
  if (slot == KD_NONE) return DATAMUNGE_OK;
  const kd_node* node = &tree->nodes[slot];
  kd_entry c;
  DATAMUNGE_TRY(kd_distance(q, node->point, &c.distance));
  c.node = slot;
  c.index = node->index;
  if (heap->n < heap->k)
    kd_heap_push(heap->h, &heap->n, c);
  else if (kd_entry_less(&c, &heap->h[0])) {
    heap->h[0] = c;
    kd_heap_sift_down(heap->h, heap->n, 0);
  }
  const long double diff = kd_coordinate(q, node->axis) - kd_coordinate(node->point, node->axis);
  const size_t near_slot = diff < 0 ? node->left : node->right, far_slot = diff < 0 ? node->right : node->left;
  DATAMUNGE_TRY(kd_k(tree, near_slot, q, heap));
  if (heap->n < heap->k || fabsl(diff) <= heap->h[0].distance) DATAMUNGE_TRY(kd_k(tree, far_slot, q, heap));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_KDTree2D_k_nearest(const datamunge_geometry_KDTree2D* tree,
                                                       datamunge_geometry_Point2D query, size_t k,
                                                       datamunge_geometry_Point2D** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(kd_validate(query));
  if (!tree || tree->root == KD_NONE || !k) return DATAMUNGE_OK;
  k = tree->size < k ? tree->size : k;
  kd_heap heap = {(kd_entry*)datamunge_calloc(k, sizeof(kd_entry)), 0, k};
  if (!heap.h) return datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
  datamunge_status st = kd_k(tree, tree->root, query, &heap);
  kd_pt* res = NULL;
  if (st == DATAMUNGE_OK) {
    res = (kd_pt*)datamunge_calloc(heap.n ? heap.n : 1, sizeof(kd_pt));
    if (!res) st = datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
  }
  if (st == DATAMUNGE_OK) {
    /* Pop the worst first, filling from the back: nearest-first output. */
    const size_t total = heap.n;
    for (size_t i = total; i > 0; --i) {
      res[i - 1] = tree->nodes[heap.h[0].node].point;
      heap.h[0] = heap.h[--heap.n];
      kd_heap_sift_down(heap.h, heap.n, 0);
    }
    *out = res;
    *count = total;
  }
  datamunge_free(heap.h);
  return st;
}

typedef struct kd_list {
  kd_pt* v;
  size_t n, cap;
} kd_list;

static datamunge_status kd_radius(const datamunge_geometry_KDTree2D* tree, size_t slot, kd_pt q, long double radius,
                                  kd_list* out) {
  if (slot == KD_NONE) return DATAMUNGE_OK;
  const kd_node* node = &tree->nodes[slot];
  int include = isinf(radius);
  if (!include) {
    long double d = 0;
    DATAMUNGE_TRY(kd_distance(q, node->point, &d));
    include = d <= radius;
  }
  if (include) {
    if (out->n == out->cap) {
      const size_t cap = out->cap ? out->cap * 2 : 16;
      kd_pt* grown = (kd_pt*)datamunge_realloc(out->v, cap * sizeof *grown);
      if (!grown) return datamunge_error(DATAMUNGE_NO_MEMORY, "KDTree: out of memory");
      out->v = grown;
      out->cap = cap;
    }
    out->v[out->n++] = node->point;
  }
  const long double diff = kd_coordinate(q, node->axis) - kd_coordinate(node->point, node->axis);
  const size_t near_slot = diff < 0 ? node->left : node->right, far_slot = diff < 0 ? node->right : node->left;
  DATAMUNGE_TRY(kd_radius(tree, near_slot, q, radius, out));
  if (fabsl(diff) <= radius) DATAMUNGE_TRY(kd_radius(tree, far_slot, q, radius, out));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_geometry_KDTree2D_points_in_radius(const datamunge_geometry_KDTree2D* tree,
                                                              datamunge_geometry_Point2D query, double radius,
                                                              datamunge_geometry_Point2D** out, size_t* count) {
  *out = NULL;
  *count = 0;
  DATAMUNGE_TRY(kd_validate(query));
  if (isnan(radius) || radius < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KDTree radius");
  kd_list list = {NULL, 0, 0};
  if (!tree) return DATAMUNGE_OK;
  const datamunge_status st = kd_radius(tree, tree->root, query, radius, &list);
  if (st != DATAMUNGE_OK) {
    datamunge_free(list.v);
    return st;
  }
  *out = list.v;
  *count = list.n;
  return DATAMUNGE_OK;
}
