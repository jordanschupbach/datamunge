/** @file minimum_degree.c
 *  @brief Shared checked elimination producer with sorted-array vertex sets and fill capture.
 */
#include <datamunge/algorithms/minimum_degree.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

/** @brief Sorted set of vertex ids. */
typedef struct md_set {
  int* data;
  size_t size, cap;
} md_set;

static size_t md_lower(const md_set* s, int v) {
  size_t lo = 0, hi = s->size;
  while (lo < hi) {
    size_t mid = lo + (hi - lo) / 2;
    if (s->data[mid] < v) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

static bool md_contains(const md_set* s, int v) {
  size_t i = md_lower(s, v);
  return i < s->size && s->data[i] == v;
}

static datamunge_status md_insert(md_set* s, int v) {
  size_t i = md_lower(s, v);
  if (i < s->size && s->data[i] == v) return DATAMUNGE_OK;
  if (s->size == s->cap) {
    size_t nc = s->cap ? s->cap * 2 : 4;
    int* p = (int*)datamunge_realloc(s->data, nc * sizeof(int));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "elimination: out of memory");
    s->data = p;
    s->cap = nc;
  }
  memmove(s->data + i + 1, s->data + i, (s->size - i) * sizeof(int));
  s->data[i] = v;
  ++s->size;
  return DATAMUNGE_OK;
}

static void md_erase(md_set* s, int v) {
  size_t i = md_lower(s, v);
  if (i < s->size && s->data[i] == v) {
    memmove(s->data + i, s->data + i + 1, (s->size - i - 1) * sizeof(int));
    --s->size;
  }
}

/** @brief Growable buffer of ints. */
typedef struct md_ints {
  int* data;
  size_t size, cap;
} md_ints;

static datamunge_status md_push(md_ints* b, int v) {
  if (b->size == b->cap) {
    size_t nc = b->cap ? b->cap * 2 : 16;
    int* p = (int*)datamunge_realloc(b->data, nc * sizeof(int));
    if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "elimination: out of memory");
    b->data = p;
    b->cap = nc;
  }
  b->data[b->size++] = v;
  return DATAMUNGE_OK;
}

static datamunge_status md_admit(datamunge_algorithms_MinimumDegreeTrace* out, size_t cap, size_t amount) {
  if (!out) return DATAMUNGE_OK;
  if (amount > SIZE_MAX - out->captured_entries ||
      (cap && (out->captured_entries > cap || amount > cap - out->captured_entries)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "elimination: capture quota exceeded");
  out->captured_entries += amount;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_MinimumDegreeTrace_free(datamunge_algorithms_MinimumDegreeTrace* t) {
  if (!t) return;
  datamunge_free(t->order);
  datamunge_free(t->steps);
  datamunge_free(t->neighbors);
  datamunge_free(t->fill);
  memset(t, 0, sizeof *t);
}

/** @brief The shared producer; @p out may be NULL (ordering only, written to @p order). */
static datamunge_status md_run(const int* entries, const size_t* offsets, size_t count, const int* prescribed,
                               size_t prescribed_size, datamunge_algorithms_MinimumDegreeTrace* out, size_t cap,
                               int* order) {
  if (out) memset(out, 0, sizeof *out);
  if (count > (size_t)INT_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "elimination: too many vertices");
  const int n = (int)count;
  for (size_t i = 0; i < count; ++i)
    for (size_t k = offsets[i]; k < offsets[i + 1]; ++k)
      if (entries[k] < 0 || entries[k] >= n)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elimination: invalid graph ID");
  datamunge_status st = DATAMUNGE_OK;
  if (prescribed) {
    if (prescribed_size != count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elimination: incomplete permutation");
    bool* seen = (bool*)datamunge_alloc(count ? count : 1);
    if (!seen) return datamunge_error(DATAMUNGE_NO_MEMORY, "elimination: out of memory");
    memset(seen, 0, count);
    for (size_t i = 0; i < count; ++i) {
      int v = prescribed[i];
      if (v < 0 || v >= n || seen[v]) {
        datamunge_free(seen);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elimination: invalid permutation");
      }
      seen[v] = true;
    }
    datamunge_free(seen);
  }
  if (out) {
    DATAMUNGE_TRY(md_admit(out, cap, count));
    for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(md_admit(out, cap, offsets[i + 1] - offsets[i]));
    out->vertex_count = count;
  }
  md_set* adj = (md_set*)datamunge_alloc((count ? count : 1) * sizeof(md_set));
  bool* gone = (bool*)datamunge_alloc(count ? count : 1);
  int* neighbors = (int*)datamunge_alloc((count ? count : 1) * sizeof(int));
  md_ints nb = {0}, fill = {0};
  if (!adj || !gone || !neighbors) {
    datamunge_free(adj);
    datamunge_free(gone);
    datamunge_free(neighbors);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "elimination: out of memory");
  }
  memset(adj, 0, (count ? count : 1) * sizeof(md_set));
  memset(gone, 0, count ? count : 1);
  if (out) {
    out->order = (int*)datamunge_alloc((count ? count : 1) * sizeof(int));
    out->steps = (datamunge_algorithms_MinimumDegreeStep*)datamunge_alloc((count ? count : 1) *
                                                                         sizeof(datamunge_algorithms_MinimumDegreeStep));
    if (!out->order || !out->steps) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "elimination: out of memory");
      goto done;
    }
    order = out->order;
  }
  for (int i = 0; i < n; ++i)
    for (size_t k = offsets[i]; k < offsets[i + 1]; ++k) {
      int v = entries[k];
      if (v != i) {
        if ((st = md_insert(&adj[i], v)) != DATAMUNGE_OK) goto done;
        if ((st = md_insert(&adj[v], i)) != DATAMUNGE_OK) goto done;
      }
    }
  for (int step = 0; step < n; ++step) {
    int v = -1;
    if (prescribed)
      v = prescribed[step];
    else
      for (int i = 0; i < n; ++i)
        if (!gone[i] && (v < 0 || adj[i].size < adj[v].size)) v = i;
    size_t m = adj[v].size;
    if (m) memcpy(neighbors, adj[v].data, m * sizeof(int));
    datamunge_algorithms_MinimumDegreeStep* rec = NULL;
    if (out) {
      if ((st = md_admit(out, cap, 2)) != DATAMUNGE_OK) goto done;
      if ((st = md_admit(out, cap, m)) != DATAMUNGE_OK) goto done;
      rec = &out->steps[step];
      rec->vertex = v;
      rec->neighbor_first = nb.size;
      rec->neighbor_count = m;
      rec->fill_first = fill.size / 2;
      rec->fill_count = 0;
      for (size_t i = 0; i < m; ++i)
        if ((st = md_push(&nb, neighbors[i])) != DATAMUNGE_OK) goto done;
    }
    order[step] = v;
    gone[v] = true;
    for (size_t i = 0; i < m; ++i)
      for (size_t j = i + 1; j < m; ++j) {
        int a = neighbors[i], b = neighbors[j];
        if (out) ++out->pair_trials;
        if (!md_contains(&adj[a], b)) {
          if (out) {
            if ((st = md_admit(out, cap, 1)) != DATAMUNGE_OK) goto done;
            if ((st = md_push(&fill, a)) != DATAMUNGE_OK) goto done;
            if ((st = md_push(&fill, b)) != DATAMUNGE_OK) goto done;
            ++rec->fill_count;
            ++out->fill_edges;
          }
          if ((st = md_insert(&adj[a], b)) != DATAMUNGE_OK) goto done;
          if ((st = md_insert(&adj[b], a)) != DATAMUNGE_OK) goto done;
        }
      }
    for (size_t i = 0; i < m; ++i) md_erase(&adj[neighbors[i]], v);
    adj[v].size = 0;
  }
  if (out) {
    out->neighbors = nb.data;
    out->neighbor_total = nb.size;
    out->fill = fill.data;
    nb.data = NULL;
    fill.data = NULL;
  }
done:
  for (size_t i = 0; i < count; ++i) datamunge_free(adj[i].data);
  datamunge_free(adj);
  datamunge_free(gone);
  datamunge_free(neighbors);
  datamunge_free(nb.data);
  datamunge_free(fill.data);
  if (st != DATAMUNGE_OK && out) datamunge_algorithms_MinimumDegreeTrace_free(out);
  return st;
}

datamunge_status datamunge_algorithms_minimum_degree_ordering(const int* entries, const size_t* offsets, size_t n,
                                                              int* order) {
  return md_run(entries, offsets, n, NULL, 0, NULL, 0, order);
}

datamunge_status datamunge_algorithms_minimum_degree_trace(const int* entries, const size_t* offsets, size_t n,
                                                           size_t max_entries,
                                                           datamunge_algorithms_MinimumDegreeTrace* out) {
  return md_run(entries, offsets, n, NULL, 0, out, max_entries, NULL);
}

datamunge_status datamunge_algorithms_elimination_trace(const int* entries, const size_t* offsets, size_t n,
                                                        const int* order, size_t order_size, size_t max_entries,
                                                        datamunge_algorithms_MinimumDegreeTrace* out) {
  static const int empty = 0;
  return md_run(entries, offsets, n, order ? order : &empty, order_size, out, max_entries, NULL);
}

datamunge_status datamunge_algorithms_minimum_degree_arrow_check(int vertices) {
  if (vertices < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "minimum_degree_arrow: negative size");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_minimum_degree_arrow(int n, size_t* offsets, int* entries) {
  DATAMUNGE_TRY(datamunge_algorithms_minimum_degree_arrow_check(n));
  if (n == 0) return DATAMUNGE_OK;
  offsets[0] = 0;
  offsets[1] = (size_t)(n - 1);
  for (int i = 1; i < n; ++i) {
    entries[i - 1] = i;
    entries[n - 1 + i - 1] = 0;
    offsets[i + 1] = (size_t)(n - 1 + i);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_elimination_natural_order(int n, int* order) {
  if (n < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elimination_natural_order: negative size");
  for (int i = 0; i < n; ++i) order[i] = i;
  return DATAMUNGE_OK;
}
