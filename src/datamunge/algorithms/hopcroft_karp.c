/** @file hopcroft_karp.c
 *  @brief Shortest-layer, iterative blocking-path Hopcroft-Karp with histories (hopcroft_karp.h). */
#include <datamunge/algorithms/hopcroft_karp.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#define INF SIZE_MAX
#define UNMATCHED DATAMUNGE_ALGORITHMS_BIPARTITE_UNMATCHED
/* libstdc++ vector max_size() bounds of the C++ API. */
#define ADJ_MAX ((size_t)PTRDIFF_MAX / (3 * sizeof(void*)))
#define IDX_MAX ((size_t)PTRDIFF_MAX / sizeof(size_t))

static datamunge_status add(size_t a, size_t b, size_t* out) {
  if (b > INF - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft-Karp count overflow");
  *out = a + b;
  return DATAMUNGE_OK;
}

#define BUMP(x) DATAMUNGE_TRY(add((x), 1, &(x)))

static datamunge_status admit(size_t value, size_t cap) {
  if (cap && value > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft-Karp policy limit");
  return DATAMUNGE_OK;
}

static datamunge_status nomem(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Hopcroft-Karp: out of memory"); }

/* Growable array of fixed-size elements. */
typedef struct vec {
  void* data;
  size_t size, cap, elem;
} vec;

static void* vec_reserve(vec* v, size_t extra) {
  if (v->size + extra > v->cap) {
    size_t nc = v->cap ? v->cap : 16;
    void* d;
    while (nc < v->size + extra) {
      if (nc > SIZE_MAX / 2) return NULL;
      nc *= 2;
    }
    if (nc > SIZE_MAX / v->elem) return NULL;
    d = datamunge_realloc(v->data, nc * v->elem);
    if (!d) return NULL;
    v->data = d;
    v->cap = nc;
  }
  return (char*)v->data + v->size * v->elem;
}

static datamunge_status vec_push(vec* v, const void* items, size_t count) {
  void* p;
  if (!count) return DATAMUNGE_OK;
  p = vec_reserve(v, count);
  if (!p) return nomem();
  memcpy(p, items, count * v->elem);
  v->size += count;
  return DATAMUNGE_OK;
}

typedef struct capture {
  size_t* captured;
  size_t cap;
  vec phases, distances, paths, left, right;
} capture;

static datamunge_status take_units(capture* c, size_t units) {
  size_t total = 0;
  if (!c) return DATAMUNGE_OK;
  DATAMUNGE_TRY(add(*c->captured, units, &total));
  DATAMUNGE_TRY(admit(total, c->cap));
  *c->captured = total;
  return DATAMUNGE_OK;
}

typedef struct graph {
  size_t *off, *adj;
} graph;

static datamunge_status kernel(size_t nl, size_t nr, const graph* g, datamunge_algorithms_HopcroftKarpRun* run,
                               capture* c, size_t* dist, size_t* cursor, size_t* stack, size_t* path_right,
                               size_t* queue, char* seen_right, vec* cover_left, vec* cover_right) {
  size_t* ml = run->match_left;
  size_t* mr = run->match_right;
  datamunge_algorithms_HopcroftKarpWork* w = &run->work;
  for (;;) {
    size_t u, head = 0, tail = 0, shortest = INF, root;
    datamunge_algorithms_HopcroftKarpPhase phase;
    if (c) {
      size_t units = 0;
      DATAMUNGE_TRY(add(1, nl, &units));
      DATAMUNGE_TRY(take_units(c, units));
    }
    BUMP(w->bfs_calls);
    phase.bfs_index = w->bfs_calls;
    phase.shortest_pairs = 0;
    phase.first_augmentation = c ? c->paths.size : 0;
    phase.augmentation_count = 0;
    for (u = 0; u < nl; ++u) {
      dist[u] = ml[u] == UNMATCHED ? 0 : INF;
      if (dist[u] == 0) queue[tail++] = u;
      BUMP(w->initialized_left);
    }
    if (nr) memset(seen_right, 0, nr);
    while (head < tail) {
      size_t k;
      u = queue[head++];
      BUMP(w->queue_pops);
      if (dist[u] >= shortest) continue;
      for (k = g->off[u]; k < g->off[u + 1]; ++k) {
        const size_t v = g->adj[k];
        size_t x, next = 0;
        BUMP(w->bfs_edges);
        seen_right[v] = 1;
        x = mr[v];
        DATAMUNGE_TRY(add(dist[u], 1, &next));
        if (x == UNMATCHED)
          shortest = next < shortest ? next : shortest;
        else if (dist[x] == INF && next < shortest) {
          dist[x] = next;
          queue[tail++] = x;
        }
      }
    }
    if (c) {
      phase.shortest_pairs = shortest == INF ? 0 : shortest;
      DATAMUNGE_TRY(vec_push(&c->distances, dist, nl));
    }
    if (shortest == INF) {
      size_t v;
      if (c) DATAMUNGE_TRY(vec_push(&c->phases, &phase, 1));
      for (u = 0; u < nl; ++u)
        if (dist[u] == INF) DATAMUNGE_TRY(vec_push(cover_left, &u, 1));
      for (v = 0; v < nr; ++v)
        if (seen_right[v]) DATAMUNGE_TRY(vec_push(cover_right, &v, 1));
      return DATAMUNGE_OK;
    }
    BUMP(run->augmenting_phases);
    for (u = 0; u < nl; ++u) cursor[u] = 0;
    for (root = 0; root < nl; ++root) {
      size_t depth = 0, rights = 0;
      int augmented = 0;
      if (ml[root] != UNMATCHED) continue;
      BUMP(w->dfs_roots);
      stack[depth++] = root;
      if (w->max_path_left_vertices < depth) w->max_path_left_vertices = depth;
      while (depth && !augmented) {
        const size_t x = stack[depth - 1];
        int descended = 0;
        while (cursor[x] < g->off[x + 1] - g->off[x]) {
          const size_t v = g->adj[g->off[x] + cursor[x]++];
          size_t y, next = 0;
          BUMP(w->dfs_edges);
          y = mr[v];
          if (y == UNMATCHED) {
            size_t i;
            DATAMUNGE_TRY(add(dist[x], 1, &next));
            if (next != shortest) continue;
            path_right[rights++] = v;
            if (c) {
              size_t units = 0, inner = 0;
              datamunge_algorithms_HopcroftKarpPath p;
              DATAMUNGE_TRY(add(depth, rights, &inner));
              DATAMUNGE_TRY(add(1, inner, &units));
              DATAMUNGE_TRY(take_units(c, units));
              p.offset = c->left.size;
              p.length = depth;
              DATAMUNGE_TRY(vec_push(&c->left, stack, depth));
              DATAMUNGE_TRY(vec_push(&c->right, path_right, rights));
              DATAMUNGE_TRY(vec_push(&c->paths, &p, 1));
              ++phase.augmentation_count;
            }
            for (i = 0; i < depth; ++i) {
              ml[stack[i]] = path_right[i];
              mr[path_right[i]] = stack[i];
              BUMP(w->path_pairs_written);
            }
            BUMP(run->size);
            augmented = 1;
            break;
          }
          if (dist[y] != INF) {
            DATAMUNGE_TRY(add(dist[x], 1, &next));
            if (dist[y] == next && dist[y] < shortest) {
              stack[depth++] = y;
              path_right[rights++] = v;
              descended = 1;
              if (w->max_path_left_vertices < depth) w->max_path_left_vertices = depth;
              break;
            }
          }
        }
        if (!augmented && !descended) {
          dist[x] = INF;
          --depth;
          if (rights) --rights;
        }
      }
    }
    if (c) DATAMUNGE_TRY(vec_push(&c->phases, &phase, 1));
  }
}

static datamunge_status execute(size_t nl, size_t nr, const size_t* edges, size_t m,
                                datamunge_algorithms_HopcroftKarpOptions options,
                                datamunge_algorithms_HopcroftKarpRun* run, capture* c) {
  size_t e, u, vertices = 0;
  graph g = {NULL, NULL};
  size_t *fill = NULL, *dist = NULL, *cursor = NULL, *stack = NULL, *path_right = NULL, *queue = NULL;
  char* seen = NULL;
  vec cover_left = {NULL, 0, 0, sizeof(size_t)}, cover_right = {NULL, 0, 0, sizeof(size_t)};
  datamunge_status st = DATAMUNGE_OK;
  for (e = 0; e < m; ++e)
    if (edges[2 * e] >= nl || edges[2 * e + 1] >= nr)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hopcroft_karp: edge endpoint out of range");
  DATAMUNGE_TRY(add(nl, nr, &vertices));
  DATAMUNGE_TRY(admit(vertices, options.max_vertices));
  DATAMUNGE_TRY(admit(m, options.max_edges));
  if (nl > ADJ_MAX || nl > IDX_MAX || nr > IDX_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopcroft-Karp vector size");
  run->n_left = nl;
  run->n_right = nr;
  g.off = (size_t*)datamunge_calloc(nl + 1, sizeof(size_t));
  g.adj = (size_t*)datamunge_alloc(m * sizeof(size_t) + 1);
  fill = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  dist = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  cursor = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  stack = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  path_right = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  queue = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  seen = (char*)datamunge_alloc(nr + 1);
  run->match_left = (size_t*)datamunge_alloc(nl * sizeof(size_t) + 1);
  run->match_right = (size_t*)datamunge_alloc(nr * sizeof(size_t) + 1);
  if (!g.off || !g.adj || !fill || !dist || !cursor || !stack || !path_right || !queue || !seen || !run->match_left ||
      !run->match_right) {
    st = nomem();
    goto done;
  }
  for (e = 0; e < m; ++e) ++g.off[edges[2 * e] + 1];
  for (u = 0; u < nl; ++u) g.off[u + 1] += g.off[u];
  if (nl) memcpy(fill, g.off, nl * sizeof(size_t));
  for (e = 0; e < m; ++e) {
    g.adj[fill[edges[2 * e]]++] = edges[2 * e + 1];
    if ((st = add(run->work.adjacency_edges, 1, &run->work.adjacency_edges)) != DATAMUNGE_OK) goto done;
  }
  for (u = 0; u < nl; ++u) run->match_left[u] = UNMATCHED;
  for (u = 0; u < nr; ++u) run->match_right[u] = UNMATCHED;
  st = kernel(nl, nr, &g, run, c, dist, cursor, stack, path_right, queue, seen, &cover_left, &cover_right);
  if (st == DATAMUNGE_OK) {
    run->cover_left = (size_t*)cover_left.data;
    run->cover_left_count = cover_left.size;
    run->cover_right = (size_t*)cover_right.data;
    run->cover_right_count = cover_right.size;
    cover_left.data = NULL;
    cover_right.data = NULL;
  }
done:
  datamunge_free(cover_left.data);
  datamunge_free(cover_right.data);
  datamunge_free(g.off);
  datamunge_free(g.adj);
  datamunge_free(fill);
  datamunge_free(dist);
  datamunge_free(cursor);
  datamunge_free(stack);
  datamunge_free(path_right);
  datamunge_free(queue);
  datamunge_free(seen);
  return st;
}

datamunge_status datamunge_algorithms_hopcroft_karp_run(size_t n_left, size_t n_right, const size_t* edges,
                                                        size_t edge_count,
                                                        datamunge_algorithms_HopcroftKarpOptions options,
                                                        datamunge_algorithms_HopcroftKarpRun* out) {
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  st = execute(n_left, n_right, edges, edge_count, options, out, NULL);
  if (st != DATAMUNGE_OK) datamunge_algorithms_HopcroftKarpRun_free(out);
  return st;
}

datamunge_status datamunge_algorithms_hopcroft_karp_trace(size_t n_left, size_t n_right, const size_t* edges,
                                                          size_t edge_count,
                                                          datamunge_algorithms_HopcroftKarpOptions options,
                                                          datamunge_algorithms_HopcroftKarpTrace* out) {
  capture c;
  datamunge_status st;
  memset(out, 0, sizeof(*out));
  memset(&c, 0, sizeof(c));
  c.captured = &out->captured_entries;
  c.cap = options.max_trace_entries;
  c.phases.elem = sizeof(datamunge_algorithms_HopcroftKarpPhase);
  c.distances.elem = sizeof(size_t);
  c.paths.elem = sizeof(datamunge_algorithms_HopcroftKarpPath);
  c.left.elem = sizeof(size_t);
  c.right.elem = sizeof(size_t);
  st = execute(n_left, n_right, edges, edge_count, options, &out->run, &c);
  out->phases = (datamunge_algorithms_HopcroftKarpPhase*)c.phases.data;
  out->phase_count = c.phases.size;
  out->phase_distances = (size_t*)c.distances.data;
  out->augmentations = (datamunge_algorithms_HopcroftKarpPath*)c.paths.data;
  out->augmentation_count = c.paths.size;
  out->path_left = (size_t*)c.left.data;
  out->path_right = (size_t*)c.right.data;
  if (st != DATAMUNGE_OK) datamunge_algorithms_HopcroftKarpTrace_free(out);
  return st;
}

void datamunge_algorithms_HopcroftKarpRun_free(datamunge_algorithms_HopcroftKarpRun* run) {
  if (!run) return;
  datamunge_free(run->match_left);
  datamunge_free(run->match_right);
  datamunge_free(run->cover_left);
  datamunge_free(run->cover_right);
  memset(run, 0, sizeof(*run));
}

void datamunge_algorithms_HopcroftKarpTrace_free(datamunge_algorithms_HopcroftKarpTrace* trace) {
  if (!trace) return;
  datamunge_algorithms_HopcroftKarpRun_free(&trace->run);
  datamunge_free(trace->phases);
  datamunge_free(trace->phase_distances);
  datamunge_free(trace->augmentations);
  datamunge_free(trace->path_left);
  datamunge_free(trace->path_right);
  memset(trace, 0, sizeof(*trace));
}
