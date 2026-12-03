/** @file blossom.c
 *  @brief Edmonds' unweighted blossom search with optional recording of contractions and lifted paths. */
#include <datamunge/algorithms/blossom.h>
#include <datamunge/base/alloc.h>

#include <limits.h>
#include <stdbool.h>
#include <string.h>

/* Grows *data (elements of `size` bytes) to hold at least `need`; 0 on allocation failure. */
static int reserve(void** data, size_t* capacity, size_t need, size_t size) {
  if (need <= *capacity) return 1;
  size_t c = *capacity ? *capacity * 2 : 4;
  if (c < need) c = need;
  void* p = datamunge_realloc(*data, c * size);
  if (!p) return 0;
  *data = p;
  *capacity = c;
  return 1;
}

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "blossom_maximum_matching: out of memory"); }

/* Snapshot of the internal mate array. */
static datamunge_status snapshot(const int* match, size_t n, size_t size, datamunge_algorithms_GeneralMatchingResult* out) {
  out->mate = NULL;
  out->vertex_count = n;
  out->size = size;
  if (n) {
    out->mate = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!out->mate) return no_memory();
  }
  for (size_t v = 0; v < n; ++v)
    out->mate[v] = match[v] != -1 ? (size_t)match[v] : DATAMUNGE_ALGORITHMS_GENERAL_MATCHING_UNMATCHED;
  return DATAMUNGE_OK;
}

void datamunge_algorithms_GeneralMatchingResult_free(datamunge_algorithms_GeneralMatchingResult* result) {
  if (!result) return;
  datamunge_free(result->mate);
  memset(result, 0, sizeof *result);
}

void datamunge_algorithms_GeneralMatchingTrace_free(datamunge_algorithms_GeneralMatchingTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_GeneralMatchingResult_free(&trace->result);
  for (size_t i = 0; i < trace->contraction_count; ++i) datamunge_free(trace->contractions[i].members);
  datamunge_free(trace->contractions);
  for (size_t i = 0; i < trace->augmentation_count; ++i) {
    datamunge_free(trace->augmentations[i].path);
    datamunge_algorithms_GeneralMatchingResult_free(&trace->augmentations[i].matching);
  }
  datamunge_free(trace->augmentations);
  memset(trace, 0, sizeof *trace);
}

typedef struct state {
  int n;
  size_t* start; /* CSR adjacency offsets, n + 1. */
  int* adj;
  int *match, *parent, *base, *queue;
  bool *used, *blossom, *seen;
  bool record;
  datamunge_algorithms_GeneralMatchingTrace* trace;
  size_t contraction_capacity, augmentation_capacity;
} state;

static int lca(state* s, int a, int b) {
  memset(s->seen, 0, (size_t)s->n * sizeof(bool));
  for (;;) {
    a = s->base[a];
    s->seen[a] = true;
    if (s->match[a] == -1) break;
    a = s->parent[s->match[a]];
  }
  for (;;) {
    b = s->base[b];
    if (s->seen[b]) return b;
    b = s->parent[s->match[b]];
  }
}

static void mark_path(state* s, int v, int blossom_base, int child) {
  while (s->base[v] != blossom_base) {
    s->blossom[s->base[v]] = s->blossom[s->base[s->match[v]]] = true;
    s->parent[v] = child;
    child = s->match[v];
    v = s->parent[s->match[v]];
  }
}

/* BFS from root; *found receives a free endpoint or -1. */
static datamunge_status find_path(state* s, int root, int* found) {
  const int n = s->n;
  for (int i = 0; i < n; ++i) {
    s->used[i] = false;
    s->parent[i] = -1;
    s->base[i] = i;
  }
  size_t head = 0, tail = 0;
  s->queue[tail++] = root;
  s->used[root] = true;
  while (head < tail) {
    const int v = s->queue[head++];
    for (size_t e = s->start[v]; e < s->start[v + 1]; ++e) {
      int u = s->adj[e];
      if (s->record) ++s->trace->edge_scans;
      if (s->base[v] == s->base[u] || s->match[v] == u) continue;
      if (u == root || (s->match[u] != -1 && s->parent[s->match[u]] != -1)) {
        const int current_base = lca(s, v, u);
        memset(s->blossom, 0, (size_t)n * sizeof(bool));
        mark_path(s, v, current_base, u);
        mark_path(s, u, current_base, v);
        if (s->record) {
          datamunge_algorithms_GeneralMatchingTrace* t = s->trace;
          if (!reserve((void**)&t->contractions, &s->contraction_capacity, t->contraction_count + 1,
                       sizeof *t->contractions))
            return no_memory();
          datamunge_algorithms_BlossomContraction* event = &t->contractions[t->contraction_count];
          event->search_index = t->searches - 1;
          event->root = (size_t)root;
          event->base = (size_t)current_base;
          event->first = (size_t)v;
          event->second = (size_t)u;
          event->members = NULL;
          event->member_count = 0;
          ++t->contraction_count;
          size_t count = 0;
          for (int i = 0; i < n; ++i)
            if (s->base[i] == current_base || s->blossom[s->base[i]]) ++count;
          if (count) {
            event->members = (size_t*)datamunge_alloc(count * sizeof(size_t));
            if (!event->members) return no_memory();
          }
          for (int i = 0; i < n; ++i)
            if (s->base[i] == current_base || s->blossom[s->base[i]]) event->members[event->member_count++] = (size_t)i;
        }
        for (int i = 0; i < n; ++i)
          if (s->blossom[s->base[i]]) {
            s->base[i] = current_base;
            if (!s->used[i]) {
              s->used[i] = true;
              s->queue[tail++] = i;
            }
          }
      } else if (s->parent[u] == -1) {
        s->parent[u] = v;
        if (s->match[u] == -1) {
          *found = u;
          return DATAMUNGE_OK;
        }
        u = s->match[u];
        s->used[u] = true;
        s->queue[tail++] = u;
      }
    }
  }
  *found = -1;
  return DATAMUNGE_OK;
}

static datamunge_status solve(size_t vertex_count, const size_t* edges, size_t edge_count, bool record,
                              datamunge_algorithms_GeneralMatchingTrace* trace) {
  memset(trace, 0, sizeof *trace);
  if (vertex_count > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "blossom_maximum_matching: vertex count exceeds INT_MAX");
  for (size_t e = 0; e < edge_count; ++e)
    if (edges[2 * e] >= vertex_count || edges[2 * e + 1] >= vertex_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "blossom_maximum_matching: edge endpoint out of range");
  const int n = (int)vertex_count;
  const size_t nn = vertex_count ? vertex_count : 1;
  state s;
  memset(&s, 0, sizeof s);
  s.n = n;
  s.record = record;
  s.trace = trace;
  datamunge_status status = DATAMUNGE_OK;
  size_t entries = 0;
  for (size_t e = 0; e < edge_count; ++e)
    if (edges[2 * e] != edges[2 * e + 1]) entries += 2;
  s.start = (size_t*)datamunge_calloc(nn + 1, sizeof(size_t));
  s.adj = (int*)datamunge_alloc((entries ? entries : 1) * sizeof(int));
  s.match = (int*)datamunge_alloc(nn * sizeof(int));
  s.parent = (int*)datamunge_alloc(nn * sizeof(int));
  s.base = (int*)datamunge_alloc(nn * sizeof(int));
  s.queue = (int*)datamunge_alloc((2 * nn + 1) * sizeof(int));
  s.used = (bool*)datamunge_calloc(nn, sizeof(bool));
  s.blossom = (bool*)datamunge_calloc(nn, sizeof(bool));
  s.seen = (bool*)datamunge_calloc(nn, sizeof(bool));
  if (!s.start || !s.adj || !s.match || !s.parent || !s.base || !s.queue || !s.used || !s.blossom || !s.seen) {
    status = no_memory();
    goto done;
  }
  /* Adjacency in input order: u gets v, then v gets u, for each non-loop edge. */
  for (size_t e = 0; e < edge_count; ++e) {
    const size_t u = edges[2 * e], v = edges[2 * e + 1];
    if (u == v) continue;
    ++s.start[u + 1];
    ++s.start[v + 1];
  }
  for (size_t v = 0; v < vertex_count; ++v) s.start[v + 1] += s.start[v];
  {
    size_t* fill = (size_t*)datamunge_alloc(nn * sizeof(size_t));
    if (!fill) {
      status = no_memory();
      goto done;
    }
    memcpy(fill, s.start, vertex_count * sizeof(size_t));
    for (size_t e = 0; e < edge_count; ++e) {
      const size_t u = edges[2 * e], v = edges[2 * e + 1];
      if (u == v) continue;
      s.adj[fill[u]++] = (int)v;
      s.adj[fill[v]++] = (int)u;
    }
    datamunge_free(fill);
  }
  for (int i = 0; i < n; ++i) s.match[i] = -1;
  size_t matching_size = 0;
  for (int root = 0; root < n; ++root) {
    if (s.match[root] != -1) continue;
    if (record) ++trace->searches;
    int v = -1;
    status = find_path(&s, root, &v);
    if (status != DATAMUNGE_OK) goto done;
    if (v == -1) continue;
    datamunge_algorithms_MatchingAugmentation* event = NULL;
    size_t path_capacity = 0;
    if (record) {
      if (!reserve((void**)&trace->augmentations, &s.augmentation_capacity, trace->augmentation_count + 1,
                   sizeof *trace->augmentations)) {
        status = no_memory();
        goto done;
      }
      event = &trace->augmentations[trace->augmentation_count++];
      memset(event, 0, sizeof *event);
      event->search_index = trace->searches - 1;
    }
    while (v != -1) {
      const int previous = s.parent[v], next = previous == -1 ? -1 : s.match[previous];
      if (record) {
        if (!reserve((void**)&event->path, &path_capacity, event->path_count + 2, sizeof(size_t))) {
          status = no_memory();
          goto done;
        }
        event->path[event->path_count++] = (size_t)v;
        if (previous != -1) event->path[event->path_count++] = (size_t)previous;
      }
      s.match[v] = previous;
      if (previous != -1) s.match[previous] = v;
      v = next;
    }
    ++matching_size;
    if (record) {
      for (size_t i = 0, j = event->path_count; i + 1 < j; ++i, --j) {
        const size_t t = event->path[i];
        event->path[i] = event->path[j - 1];
        event->path[j - 1] = t;
      }
      status = snapshot(s.match, vertex_count, matching_size, &event->matching);
      if (status != DATAMUNGE_OK) goto done;
    }
  }
  status = snapshot(s.match, vertex_count, matching_size, &trace->result);
done:
  datamunge_free(s.start);
  datamunge_free(s.adj);
  datamunge_free(s.match);
  datamunge_free(s.parent);
  datamunge_free(s.base);
  datamunge_free(s.queue);
  datamunge_free(s.used);
  datamunge_free(s.blossom);
  datamunge_free(s.seen);
  if (status != DATAMUNGE_OK) datamunge_algorithms_GeneralMatchingTrace_free(trace);
  return status;
}

datamunge_status datamunge_algorithms_blossom_maximum_matching(size_t vertex_count, const size_t* edges, size_t edge_count,
                                                               datamunge_algorithms_GeneralMatchingResult* out) {
  datamunge_algorithms_GeneralMatchingTrace trace;
  const datamunge_status status = solve(vertex_count, edges, edge_count, false, &trace);
  if (status != DATAMUNGE_OK) {
    memset(out, 0, sizeof *out);
    return status;
  }
  *out = trace.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_blossom_maximum_matching_trace(size_t vertex_count, const size_t* edges,
                                                                     size_t edge_count,
                                                                     datamunge_algorithms_GeneralMatchingTrace* out) {
  return solve(vertex_count, edges, edge_count, true, out);
}
