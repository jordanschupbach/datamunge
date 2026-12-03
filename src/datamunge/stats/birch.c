/** @file birch.c
 *  @brief Path-copying cluster-feature insertion and count-weighted Ward clustering (birch.h). */
#include "../base/platform/atomic.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/birch.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Entry of a node: a leaf feature or the cached aggregate of a child. */
typedef struct bf_entry {
  size_t                count;  /**< Observations summarized. */
  long double           radius; /**< RMS radius about the centre. */
  struct bf_node*       child;  /**< Child subtree (owned reference), NULL in a leaf node. */
} bf_entry;

/** @brief Shared immutable node; centres of the entries are stored row-major. */
typedef struct bf_node {
  atomic_size_t refs;       /**< Owning references. */
  size_t        height;     /**< Level count of the subtree. */
  size_t        size;       /**< Entries in use. */
  size_t        agg_count;  /**< Aggregate count. */
  long double   agg_radius; /**< Aggregate radius. */
  bf_entry*     entries;    /**< Entries. */
  long double*  centers;    /**< size x dimensions entry centres. */
  long double*  agg;        /**< Aggregate centre. */
} bf_node;

struct datamunge_stats_Birch {
  size_t                       dimensions; /**< Required input width. */
  datamunge_stats_BirchOptions options;    /**< Threshold and branching factor. */
  bf_node*                     root;       /**< Owned reference to the snapshot root, or NULL. */
};

datamunge_stats_BirchOptions datamunge_stats_BirchOptions_default(void) {
  datamunge_stats_BirchOptions o = {0.5, 50};
  return o;
}

/** @brief std::lerp for long double, per the P0811R3 reference algorithm. */
static long double bf_lerp(long double a, long double b, long double t) {
  long double x;
  if ((a <= 0 && b >= 0) || (a >= 0 && b <= 0)) return t * b + (1 - t) * a;
  if (t == 1) return b;
  x = a + t * (b - a);
  return (t > 1) == (b > a) ? (b < x ? x : b) : (b > x ? x : b);
}

/** @brief Three-argument hypotenuse, scaled by the largest magnitude. */
static long double bf_hypot3(long double x, long double y, long double z) {
  long double m;
  x = fabsl(x);
  y = fabsl(y);
  z = fabsl(z);
  m = x < y ? (y < z ? z : y) : (x < z ? z : x);
  if (m == 0) return 0;
  return m * sqrtl((x / m) * (x / m) + (y / m) * (y / m) + (z / m) * (z / m));
}

/** @brief Euclidean distance accumulated with hypotl. */
static long double bf_distance(const long double* a, const long double* b, size_t d) {
  long double r = 0;
  size_t      j;
  for (j = 0; j < d; ++j) r = hypotl(r, a[j] - b[j]);
  return r;
}

/** @brief Combines feature a with b into (out_count, out_center, out_radius); out may alias a. */
static void bf_combine(size_t ac, const long double* a, long double ar, size_t bc, const long double* b,
                       long double br, size_t d, size_t* oc, long double* o, long double* orad) {
  size_t      count, j;
  long double wa, wb, radius;
  if (ac == 0) {
    *oc = bc;
    if (o != b) memcpy(o, b, d * sizeof(long double));
    *orad = br;
    return;
  }
  count  = ac + bc;
  wa     = (long double)ac / (long double)count;
  wb     = (long double)bc / (long double)count;
  radius = bf_hypot3(sqrtl(wa) * ar, sqrtl(wb) * br, sqrtl(wa * wb) * bf_distance(a, b, d));
  for (j = 0; j < d; ++j) o[j] = bf_lerp(a[j], b[j], wb);
  *oc   = count;
  *orad = radius;
}

/** @brief A fresh node (one reference) with room for @p capacity entries. */
static bf_node* bf_node_new(size_t capacity, size_t height, size_t d) {
  bf_node* n = (bf_node*)datamunge_alloc(sizeof(bf_node));
  if (!n) return NULL;
  n->entries = (bf_entry*)datamunge_alloc(capacity * sizeof(bf_entry));
  n->centers = (long double*)datamunge_alloc(capacity * d * sizeof(long double));
  n->agg     = (long double*)datamunge_alloc(d * sizeof(long double));
  if (!n->entries || !n->centers || !n->agg) {
    datamunge_free(n->entries);
    datamunge_free(n->centers);
    datamunge_free(n->agg);
    datamunge_free(n);
    return NULL;
  }
  atomic_init(&n->refs, 1);
  n->height     = height;
  n->size       = 0;
  n->agg_count  = 0;
  n->agg_radius = 0;
  return n;
}

/** @brief Frees the storage of @p n without touching its children. */
static void bf_node_destroy(bf_node* n) {
  datamunge_free(n->entries);
  datamunge_free(n->centers);
  datamunge_free(n->agg);
  datamunge_free(n);
}

/** @brief Drops one reference, freeing the subtree it was the last owner of. */
static void bf_release(bf_node* n) {
  size_t i;
  if (!n || atomic_fetch_sub(&n->refs, 1) != 1) return;
  for (i = 0; i < n->size; ++i) bf_release(n->entries[i].child);
  bf_node_destroy(n);
}

/** @brief Appends an entry with centre @p c; takes over the child reference. */
static void bf_push(bf_node* n, size_t count, const long double* c, long double radius, bf_node* child, size_t d) {
  n->entries[n->size].count  = count;
  n->entries[n->size].radius = radius;
  n->entries[n->size].child  = child;
  memcpy(n->centers + n->size * d, c, d * sizeof(long double));
  ++n->size;
}

/** @brief Recomputes the aggregate of @p n as the fold of its entries. */
static void bf_aggregate(bf_node* n, size_t d) {
  size_t i;
  n->agg_count = 0;
  for (i = 0; i < n->size; ++i)
    bf_combine(n->agg_count, n->agg, n->agg_radius, n->entries[i].count, n->centers + i * d, n->entries[i].radius, d,
               &n->agg_count, n->agg, &n->agg_radius);
}

/** @brief Splits the overfull @p full around its farthest pair into two new nodes; frees @p full. */
static datamunge_status bf_split(bf_node* full, size_t d, bf_node** left, bf_node** right) {
  size_t      a = 0, b = 1, i, j, nl = 0;
  long double largest = -1;
  const long double *first, *second;
  bf_node *          l, *r;
  for (i = 0; i < full->size; ++i)
    for (j = i + 1; j < full->size; ++j) {
      const long double current = bf_distance(full->centers + i * d, full->centers + j * d, d);
      if (current > largest) {
        a       = i;
        b       = j;
        largest = current;
      }
    }
  first  = full->centers + a * d;
  second = full->centers + b * d;
  for (i = 0; i < full->size; ++i) {
    const long double* c = full->centers + i * d;
    if (i == a || (i != b && bf_distance(c, first, d) <= bf_distance(c, second, d))) ++nl;
  }
  l = bf_node_new(nl, full->height, d);
  r = bf_node_new(full->size - nl, full->height, d);
  if (!l || !r) {
    if (l) bf_node_destroy(l);
    if (r) bf_node_destroy(r);
    bf_release(full);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  }
  for (i = 0; i < full->size; ++i) {
    const long double* c      = full->centers + i * d;
    bf_node*           target = (i == a || (i != b && bf_distance(c, first, d) <= bf_distance(c, second, d))) ? l : r;
    bf_push(target, full->entries[i].count, c, full->entries[i].radius, full->entries[i].child, d);
  }
  bf_node_destroy(full); /* children moved */
  bf_aggregate(l, d);
  bf_aggregate(r, d);
  *left  = l;
  *right = r;
  return DATAMUNGE_OK;
}

/** @brief Descends by nearest centroid and path-copies the affected nodes. */
static datamunge_status bf_insert(const datamunge_stats_Birch* t, const bf_node* node, const long double* point,
                                  long double* scratch, bf_node** out, bf_node** sibling) {
  const size_t d = t->dimensions;
  size_t       nearest = 0, j;
  long double  best    = bf_distance(node->centers, point, d);
  bf_node*     copy;
  for (j = 1; j < node->size; ++j) {
    const long double current = bf_distance(node->centers + j * d, point, d);
    if (current < best) {
      best    = current;
      nearest = j;
    }
  }
  copy = bf_node_new(node->size + 1, node->height, d);
  if (!copy) return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  memcpy(copy->entries, node->entries, node->size * sizeof(bf_entry));
  memcpy(copy->centers, node->centers, node->size * d * sizeof(long double));
  copy->size = node->size;
  for (j = 0; j < copy->size; ++j)
    if (copy->entries[j].child) atomic_fetch_add(&copy->entries[j].child->refs, 1);
  *sibling = NULL;
  if (node->height == 1) {
    bf_entry*   e = &copy->entries[nearest];
    size_t      mc;
    long double mr;
    bf_combine(e->count, copy->centers + nearest * d, e->radius, 1, point, 0, d, &mc, scratch, &mr);
    if (mr <= t->options.threshold) {
      e->count  = mc;
      e->radius = mr;
      memcpy(copy->centers + nearest * d, scratch, d * sizeof(long double));
    } else
      bf_push(copy, 1, point, 0, NULL, d);
  } else {
    bf_node *        child = NULL, *sib = NULL, *old = copy->entries[nearest].child;
    datamunge_status st    = bf_insert(t, old, point, scratch, &child, &sib);
    if (st != DATAMUNGE_OK) {
      bf_release(copy);
      return st;
    }
    copy->entries[nearest].count  = child->agg_count;
    copy->entries[nearest].radius = child->agg_radius;
    copy->entries[nearest].child  = child;
    memcpy(copy->centers + nearest * d, child->agg, d * sizeof(long double));
    bf_release(old); /* the reference taken by the copy; the original node still owns one */
    if (sib) bf_push(copy, sib->agg_count, sib->agg, sib->agg_radius, sib, d);
  }
  if (copy->size > t->options.branching_factor) return bf_split(copy, d, out, sibling);
  bf_combine(node->agg_count, node->agg, node->agg_radius, 1, point, 0, d, &copy->agg_count, copy->agg,
             &copy->agg_radius);
  *out = copy;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_Birch_create(size_t dimensions, const datamunge_stats_BirchOptions* options,
                                              datamunge_stats_Birch** out) {
  datamunge_stats_Birch* t;
  if (dimensions == 0 || !(options->threshold >= 0) || !isfinite(options->threshold) || options->branching_factor < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "BIRCH: invalid feature width, radius threshold or branching factor");
  t = (datamunge_stats_Birch*)datamunge_alloc(sizeof *t);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  t->dimensions = dimensions;
  t->options    = *options;
  t->root       = NULL;
  *out          = t;
  return DATAMUNGE_OK;
}

void datamunge_stats_Birch_free(datamunge_stats_Birch* birch) {
  if (!birch) return;
  bf_release(birch->root);
  datamunge_free(birch);
}

datamunge_status datamunge_stats_Birch_clone(const datamunge_stats_Birch* birch, datamunge_stats_Birch** out) {
  datamunge_stats_Birch* t = (datamunge_stats_Birch*)datamunge_alloc(sizeof *t);
  if (!t) return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  *t = *birch;
  if (t->root) atomic_fetch_add(&t->root->refs, 1);
  *out = t;
  return DATAMUNGE_OK;
}

size_t datamunge_stats_Birch_observations(const datamunge_stats_Birch* birch) {
  return birch && birch->root ? birch->root->agg_count : 0;
}

size_t datamunge_stats_Birch_height(const datamunge_stats_Birch* birch) {
  return birch && birch->root ? birch->root->height : 0;
}

datamunge_status datamunge_stats_Birch_partial_fit(datamunge_stats_Birch* birch, datamunge_cmat_f64 observations) {
  const size_t     d = birch->dimensions;
  size_t           i, j;
  long double *    point, *scratch;
  bf_node*         next = birch->root;
  datamunge_status st   = DATAMUNGE_OK;
  if (observations.cols != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BIRCH: invalid input data shape or values");
  for (i = 0; i < observations.rows; ++i)
    for (j = 0; j < d; ++j)
      if (!isfinite(datamunge_cmat_f64_get(observations, i, j)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BIRCH: invalid input data shape or values");
  if (observations.rows > SIZE_MAX - datamunge_stats_Birch_observations(birch))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "BIRCH: total observation count overflows");
  point = (long double*)datamunge_alloc(2 * d * sizeof(long double));
  if (!point) return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  scratch = point + d;
  if (next) atomic_fetch_add(&next->refs, 1);
  for (i = 0; i < observations.rows; ++i) {
    bf_node *n = NULL, *s = NULL;
    for (j = 0; j < d; ++j) point[j] = datamunge_cmat_f64_get(observations, i, j);
    if (!next) {
      next = bf_node_new(1, 1, d);
      if (!next) {
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
        break;
      }
      bf_push(next, 1, point, 0, NULL, d);
      bf_aggregate(next, d);
      continue;
    }
    st = bf_insert(birch, next, point, scratch, &n, &s);
    if (st != DATAMUNGE_OK) break;
    if (s) {
      bf_node* root = bf_node_new(2, next->height + 1, d);
      if (!root) {
        bf_release(n);
        bf_release(s);
        st = datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
        break;
      }
      bf_push(root, n->agg_count, n->agg, n->agg_radius, n, d);
      bf_push(root, s->agg_count, s->agg, s->agg_radius, s, d);
      bf_aggregate(root, d);
      n = root;
    }
    bf_release(next);
    next = n;
  }
  datamunge_free(point);
  if (st != DATAMUNGE_OK) {
    bf_release(next);
    return st;
  }
  bf_release(birch->root);
  birch->root = next;
  return DATAMUNGE_OK;
}

void datamunge_stats_BirchSummaries_free(datamunge_stats_BirchSummaries* s) {
  if (!s) return;
  datamunge_free(s->counts);
  datamunge_free(s->centroids);
  datamunge_free(s->radii);
  s->counts    = NULL;
  s->centroids = NULL;
  s->radii     = NULL;
  s->size      = 0;
}

void datamunge_stats_BirchTreeEntries_free(datamunge_stats_BirchTreeEntries* e) {
  if (!e) return;
  datamunge_stats_BirchSummaries_free(&e->features);
  datamunge_free(e->entries);
  e->entries = NULL;
}

void datamunge_stats_BirchPartition_free(datamunge_stats_BirchPartition* p) {
  if (!p) return;
  datamunge_stats_BirchSummaries_free(&p->leaves);
  datamunge_stats_BirchSummaries_free(&p->clusters);
  datamunge_free(p->leaf_labels);
  p->leaf_labels = NULL;
}

/** @brief Allocates summaries for @p size features of width @p d. */
static datamunge_status bf_summaries_new(size_t size, size_t d, datamunge_stats_BirchSummaries* s) {
  s->size       = size;
  s->dimensions = d;
  s->counts     = (size_t*)datamunge_alloc((size + 1) * sizeof(size_t));
  s->centroids  = (double*)datamunge_alloc((size * d + 1) * sizeof(double));
  s->radii      = (long double*)datamunge_alloc((size + 1) * sizeof(long double));
  if (!s->counts || !s->centroids || !s->radii) {
    datamunge_stats_BirchSummaries_free(s);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  }
  return DATAMUNGE_OK;
}

/** @brief Writes feature @p k of @p s. */
static void bf_report(datamunge_stats_BirchSummaries* s, size_t k, size_t count, const long double* c,
                      long double radius) {
  size_t j;
  s->counts[k] = count;
  s->radii[k]  = radius;
  for (j = 0; j < s->dimensions; ++j) s->centroids[k * s->dimensions + j] = (double)c[j];
}

/** @brief Counts leaf features and all entries below @p n. */
static void bf_count(const bf_node* n, size_t* leaves, size_t* entries) {
  size_t i;
  *entries += n->size;
  if (n->height == 1) *leaves += n->size;
  else
    for (i = 0; i < n->size; ++i) bf_count(n->entries[i].child, leaves, entries);
}

/** @brief Writes the leaf features below @p n in order. */
static void bf_collect(const bf_node* n, datamunge_stats_BirchSummaries* s, size_t* k) {
  size_t i;
  for (i = 0; i < n->size; ++i)
    if (n->height == 1) {
      bf_report(s, *k, n->entries[i].count, n->centers + i * s->dimensions, n->entries[i].radius);
      ++*k;
    } else
      bf_collect(n->entries[i].child, s, k);
}

datamunge_status datamunge_stats_Birch_leaf_summaries(const datamunge_stats_Birch* birch,
                                                      datamunge_stats_BirchSummaries* out) {
  size_t leaves = 0, entries = 0, k = 0;
  if (birch->root) bf_count(birch->root, &leaves, &entries);
  DATAMUNGE_TRY(bf_summaries_new(leaves, birch->dimensions, out));
  if (birch->root) bf_collect(birch->root, out, &k);
  return DATAMUNGE_OK;
}

/** @brief Preorder walk writing every entry. */
static void bf_walk(const bf_node* n, size_t depth, size_t parent, datamunge_stats_BirchTreeEntries* e, size_t* k,
                    size_t* leaves) {
  size_t i;
  for (i = 0; i < n->size; ++i) {
    const size_t index = (*k)++;
    bf_report(&e->features, index, n->entries[i].count, n->centers + i * e->features.dimensions, n->entries[i].radius);
    e->entries[index].depth      = depth;
    e->entries[index].parent     = parent;
    e->entries[index].leaf       = n->entries[i].child == NULL;
    e->entries[index].leaf_index = n->entries[i].child ? SIZE_MAX : (*leaves)++;
    if (n->entries[i].child) bf_walk(n->entries[i].child, depth + 1, index, e, k, leaves);
  }
}

datamunge_status datamunge_stats_Birch_tree_entries(const datamunge_stats_Birch* birch,
                                                    datamunge_stats_BirchTreeEntries* out) {
  size_t leaves = 0, entries = 0, k = 0;
  if (birch->root) bf_count(birch->root, &leaves, &entries);
  DATAMUNGE_TRY(bf_summaries_new(entries, birch->dimensions, &out->features));
  out->entries = (datamunge_stats_BirchTreeEntry*)datamunge_alloc((entries + 1) * sizeof(datamunge_stats_BirchTreeEntry));
  if (!out->entries) {
    datamunge_stats_BirchSummaries_free(&out->features);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
  }
  leaves = 0;
  if (birch->root) bf_walk(birch->root, 0, SIZE_MAX, out, &k, &leaves);
  return DATAMUNGE_OK;
}

/** @brief A candidate Ward merge. */
typedef struct bf_pair {
  long double cost; /**< Square root of the residual sum of squares increase. */
  size_t      i, j; /**< Cluster identifiers. */
} bf_pair;

/** @brief Strict order by (cost, i, j). */
static int bf_before(const bf_pair* a, const bf_pair* b) {
  if (a->cost < b->cost) return 1;
  if (b->cost < a->cost) return 0;
  return a->i < b->i || (a->i == b->i && a->j < b->j);
}

/** @brief Binary min-heap of merges. */
typedef struct bf_heap {
  bf_pair* data;     /**< Heap array. */
  size_t   size;     /**< Elements. */
  size_t   capacity; /**< Allocated elements. */
} bf_heap;

/** @brief Pushes @p p. */
static datamunge_status bf_heap_push(bf_heap* h, bf_pair p) {
  size_t k;
  if (h->size == h->capacity) {
    const size_t cap  = h->capacity ? 2 * h->capacity : 16;
    bf_pair*     grow = (bf_pair*)datamunge_alloc(cap * sizeof(bf_pair));
    if (!grow) return datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
    if (h->size) memcpy(grow, h->data, h->size * sizeof(bf_pair));
    datamunge_free(h->data);
    h->data     = grow;
    h->capacity = cap;
  }
  k = h->size++;
  while (k > 0 && bf_before(&p, &h->data[(k - 1) / 2])) {
    h->data[k] = h->data[(k - 1) / 2];
    k          = (k - 1) / 2;
  }
  h->data[k] = p;
  return DATAMUNGE_OK;
}

/** @brief Pops the least element. */
static bf_pair bf_heap_pop(bf_heap* h) {
  const bf_pair top = h->data[0], last = h->data[--h->size];
  size_t        k = 0;
  for (;;) {
    size_t c = 2 * k + 1;
    if (c >= h->size) break;
    if (c + 1 < h->size && bf_before(&h->data[c + 1], &h->data[c])) ++c;
    if (!bf_before(&h->data[c], &last)) break;
    h->data[k] = h->data[c];
    k          = c;
  }
  if (h->size) h->data[k] = last;
  return top;
}

/** @brief Working features of the Ward merge. */
typedef struct bf_ward {
  size_t       d;       /**< Width. */
  size_t*      counts;  /**< Counts. */
  long double* radii;   /**< Radii. */
  long double* centers; /**< Centres. */
  bf_heap      heap;    /**< Candidate merges. */
} bf_ward;

/** @brief Queues the merge of features @p i and @p j. */
static datamunge_status bf_put(bf_ward* w, size_t i, size_t j) {
  const long double weight =
      (long double)w->counts[i] / (long double)(w->counts[i] + w->counts[j]) * (long double)w->counts[j];
  bf_pair p;
  p.cost = sqrtl(weight) * bf_distance(w->centers + i * w->d, w->centers + j * w->d, w->d);
  p.i    = i;
  p.j    = j;
  return bf_heap_push(&w->heap, p);
}

/** @brief Leaf features in working precision (count, radius, centre). */
static void bf_collect_work(const bf_node* n, bf_ward* w, size_t* k) {
  size_t i;
  for (i = 0; i < n->size; ++i)
    if (n->height == 1) {
      w->counts[*k] = n->entries[i].count;
      w->radii[*k]  = n->entries[i].radius;
      memcpy(w->centers + *k * w->d, n->centers + i * w->d, w->d * sizeof(long double));
      ++*k;
    } else
      bf_collect_work(n->entries[i].child, w, k);
}

datamunge_status datamunge_stats_Birch_cluster_leaves(const datamunge_stats_Birch* birch, size_t clusters,
                                                      datamunge_stats_BirchPartition* out) {
  const size_t                   d = birch->dimensions;
  size_t                         n = 0, entries = 0, k = 0, i, j, terminal, size, *parent = NULL, *root = NULL,
         *labels = NULL, made = 0;
  bf_ward                        w;
  datamunge_stats_BirchPartition p;
  datamunge_status               st = DATAMUNGE_OK;
  memset(&w, 0, sizeof w);
  memset(&p, 0, sizeof p);
  if (birch->root) bf_count(birch->root, &n, &entries);
  if (clusters == 0 || clusters > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BIRCH: cluster count is outside the leaf count");
  /* Capacity limits of the C++ std::vector<Feature> (48 bytes) and std::vector<WardPair> (32 bytes). */
  if (n > (size_t)PTRDIFF_MAX / 48 / 2 || n > (size_t)PTRDIFF_MAX / 32 / n) {
    if (clusters != n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "BIRCH: Ward merge queue exceeds storage capacity");
  }
  terminal  = 2 * n - clusters;
  w.d       = d;
  w.counts  = (size_t*)datamunge_alloc(terminal * sizeof(size_t));
  w.radii   = (long double*)datamunge_alloc(terminal * sizeof(long double));
  w.centers = (long double*)datamunge_alloc(terminal * d * sizeof(long double));
  parent    = (size_t*)datamunge_alloc(3 * terminal * sizeof(size_t));
  if (!w.counts || !w.radii || !w.centers || !parent) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory");
    goto done;
  }
  root   = parent + terminal;
  labels = root + terminal;
  bf_collect_work(birch->root, &w, &k);
#define BF_TRY(expr)                                                                                                 \
  do {                                                                                                               \
    st = (expr);                                                                                                     \
    if (st != DATAMUNGE_OK) goto done;                                                                               \
  } while (0)
  BF_TRY(bf_summaries_new(n, d, &p.leaves));
  for (i = 0; i < n; ++i) bf_report(&p.leaves, i, w.counts[i], w.centers + i * d, w.radii[i]);
  p.leaf_labels = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!p.leaf_labels) BF_TRY(datamunge_error(DATAMUNGE_NO_MEMORY, "BIRCH: out of memory"));
  size = n;
  if (clusters < n) {
    for (j = 1; j < n; ++j)
      for (i = 0; i < j; ++i) BF_TRY(bf_put(&w, i, j));
  }
  for (i = 0; i < terminal; ++i) parent[i] = terminal;
  while (size < terminal) {
    const bf_pair top = bf_heap_pop(&w.heap);
    size_t        id;
    if (parent[top.i] != terminal || parent[top.j] != terminal) continue;
    id             = size;
    parent[top.i]  = parent[top.j] = id;
    bf_combine(w.counts[top.i], w.centers + top.i * d, w.radii[top.i], w.counts[top.j], w.centers + top.j * d,
               w.radii[top.j], d, &w.counts[id], w.centers + id * d, &w.radii[id]);
    ++size;
    if (size < terminal)
      for (k = 0; k < id; ++k)
        if (parent[k] == terminal) BF_TRY(bf_put(&w, k, id));
  }
  /* Parent identifiers are larger than those of their children. */
  for (i = terminal; i-- > 0;) root[i] = parent[i] == terminal ? i : root[parent[i]];
  for (i = 0; i < terminal; ++i) labels[i] = terminal;
  BF_TRY(bf_summaries_new(clusters, d, &p.clusters));
  for (i = 0; i < n; ++i) {
    const size_t r = root[i];
    if (labels[r] == terminal) {
      labels[r] = made;
      bf_report(&p.clusters, made++, w.counts[r], w.centers + r * d, w.radii[r]);
    }
    p.leaf_labels[i] = labels[r];
  }
#undef BF_TRY
done:
  datamunge_free(w.counts);
  datamunge_free(w.radii);
  datamunge_free(w.centers);
  datamunge_free(w.heap.data);
  datamunge_free(parent);
  if (st != DATAMUNGE_OK) {
    datamunge_stats_BirchPartition_free(&p);
    return st;
  }
  *out = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_birch_predict(const double* const* centroids, const size_t* centroid_sizes,
                                               size_t leaf_count, const size_t* leaf_labels, size_t label_count,
                                               size_t cluster_count, datamunge_cmat_f64 observations, size_t* out) {
  const size_t d = observations.cols;
  size_t       i, j, l;
  int          bad = d == 0 || leaf_count == 0 || leaf_count != label_count;
  for (i = 0; i < observations.rows && !bad; ++i)
    for (j = 0; j < d && !bad; ++j) bad = !isfinite(datamunge_cmat_f64_get(observations, i, j));
  if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BIRCH: invalid input geometry or partition");
  for (l = 0; l < leaf_count; ++l) {
    bad = leaf_labels[l] >= cluster_count || centroid_sizes[l] != d;
    for (j = 0; j < d && !bad; ++j) bad = !isfinite(centroids[l][j]);
    if (bad) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BIRCH: invalid partition centroid or label");
  }
  for (i = 0; i < observations.rows; ++i) {
    size_t      nearest = 0;
    long double best    = 0;
    for (l = 0; l < leaf_count; ++l) {
      long double current = 0;
      for (j = 0; j < d; ++j)
        current = hypotl(current, (long double)datamunge_cmat_f64_get(observations, i, j) - centroids[l][j]);
      if (l == 0 || current < best) {
        best    = current;
        nearest = l;
      }
    }
    out[i] = leaf_labels[nearest];
  }
  return DATAMUNGE_OK;
}
