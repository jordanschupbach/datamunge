/** @file search_batch.c
 *  @brief Backtracking, best-first, beam, beam-stack and bidirectional searches (search_batch.h). */
#include <datamunge/algorithms/bidirectional_search.h>
#include <datamunge/algorithms/search_batch.h>
#include <datamunge/base/alloc.h>
#include <string.h>

typedef datamunge_algorithms_UnweightedSearchResult Result;

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "search: out of memory"); }

/* ---- growable size_t list ---- */
typedef struct List {
  size_t* v;
  size_t n, cap;
} List;

static datamunge_status list_push(List* l, size_t x) {
  if (l->n == l->cap) {
    const size_t next = l->cap ? l->cap * 2 : 8;
    void* p = datamunge_realloc(l->v, next * sizeof(size_t));
    if (!p) return no_memory();
    l->v = (size_t*)p;
    l->cap = next;
  }
  l->v[l->n++] = x;
  return DATAMUNGE_OK;
}

/* ---- adjacency (CSR in insertion order) ---- */
typedef struct Adj {
  size_t* start; /* n + 1 */
  size_t* to;
} Adj;

static void adj_free(Adj* a) {
  datamunge_free(a->start);
  datamunge_free(a->to);
}

static datamunge_status terminals(size_t n, size_t s, size_t g) {
  if (s >= n || g >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search: terminal out of range");
  return DATAMUNGE_OK;
}

static datamunge_status graph(size_t n, const size_t* e, size_t m, bool directed, Adj* a) {
  size_t i, *fill;
  const size_t entries = directed ? m : 2 * m;
  a->start = NULL;
  a->to = NULL;
  for (i = 0; i < m; ++i)
    if (e[2 * i] >= n || e[2 * i + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "search: endpoint out of range");
  a->start = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  a->to = (size_t*)datamunge_alloc((entries ? entries : 1) * sizeof(size_t));
  fill = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!a->start || !a->to || !fill) {
    datamunge_free(fill);
    adj_free(a);
    return no_memory();
  }
  memset(a->start, 0, (n + 1) * sizeof(size_t));
  for (i = 0; i < m; ++i) {
    ++a->start[e[2 * i] + 1];
    if (!directed) ++a->start[e[2 * i + 1] + 1];
  }
  for (i = 0; i < n; ++i) a->start[i + 1] += a->start[i];
  memcpy(fill, a->start, n * sizeof(size_t));
  /* each vertex's list keeps the order in which the C++ vector<vector> received entries */
  for (i = 0; i < m; ++i) {
    const size_t u = e[2 * i], v = e[2 * i + 1];
    a->to[fill[u]++] = v;
    if (!directed) a->to[fill[v]++] = u;
  }
  datamunge_free(fill);
  return DATAMUNGE_OK;
}

static datamunge_status finish(Result* out, List* path, List* order) {
  out->path = path->n ? path->v : NULL;
  out->path_size = path->n;
  out->order = order->n ? order->v : NULL;
  out->order_size = order->n;
  if (!path->n) datamunge_free(path->v);
  if (!order->n) datamunge_free(order->v);
  return DATAMUNGE_OK;
}

/* ---- backtracking ---- */
datamunge_status datamunge_algorithms_backtracking_search(size_t n, const size_t* edges, size_t m, size_t s,
                                                          size_t goal, bool directed, Result* out) {
  Adj a;
  List path = {NULL, 0, 0}, order = {NULL, 0, 0};
  size_t* cursor = NULL;
  unsigned char* on = NULL;
  datamunge_status st;
  bool found = false;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(terminals(n, s, goal));
  DATAMUNGE_TRY(graph(n, edges, m, directed, &a));
  on = (unsigned char*)datamunge_alloc(n);
  cursor = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!on || !cursor) {
    st = no_memory();
    goto done;
  }
  memset(on, 0, n);
  /* Iterative form of: visit(u) { order+=u; path+=u; if u==goal return true; on[u]=1;
     for v in adj[u]: if !on[v] && visit(v) return true; on[u]=0; path.pop(); return false; } */
  if ((st = list_push(&order, s)) != DATAMUNGE_OK || (st = list_push(&path, s)) != DATAMUNGE_OK) goto done;
  if (s == goal) {
    found = true;
  } else {
    on[s] = 1;
    cursor[s] = a.start[s];
    while (path.n) {
      const size_t u = path.v[path.n - 1];
      if (cursor[u] < a.start[u + 1]) {
        const size_t v = a.to[cursor[u]++];
        if (on[v]) continue;
        if ((st = list_push(&order, v)) != DATAMUNGE_OK || (st = list_push(&path, v)) != DATAMUNGE_OK) goto done;
        if (v == goal) {
          found = true;
          break;
        }
        on[v] = 1;
        cursor[v] = a.start[v];
      } else {
        on[u] = 0;
        --path.n;
      }
    }
  }
  st = DATAMUNGE_OK;
  if (!found) path.n = 0;
  out->found = found;
  finish(out, &path, &order);
  path.v = order.v = NULL;
done:
  datamunge_free(path.v);
  datamunge_free(order.v);
  datamunge_free(on);
  datamunge_free(cursor);
  adj_free(&a);
  return st;
}

/* ---- best-first ---- */
typedef struct Item {
  double h;
  size_t v;
} Item;

/* (h, v) lexicographic, the std::greater<std::pair> min-heap order */
static int less_item(Item x, Item y) { return x.h < y.h || (!(y.h < x.h) && x.v < y.v); }

static void heap_push(Item* heap, size_t* size, Item x) {
  size_t i = (*size)++;
  while (i) {
    const size_t p = (i - 1) / 2;
    if (!less_item(x, heap[p])) break;
    heap[i] = heap[p];
    i = p;
  }
  heap[i] = x;
}

static Item heap_pop(Item* heap, size_t* size) {
  const Item top = heap[0], last = heap[--*size];
  size_t i = 0;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= *size) break;
    if (c + 1 < *size && less_item(heap[c + 1], heap[c])) ++c;
    if (!less_item(heap[c], last)) break;
    heap[i] = heap[c];
    i = c;
  }
  if (*size) heap[i] = last;
  return top;
}

static datamunge_status path_from(size_t n, size_t s, size_t g, const size_t* p, List* path) {
  size_t v;
  if (s == g) return list_push(path, s);
  if (p[g] == n) return DATAMUNGE_OK;
  for (v = g;; v = p[v]) {
    DATAMUNGE_TRY(list_push(path, v));
    if (v == s) break;
  }
  {
    size_t i;
    for (i = 0; i < path->n / 2; ++i) {
      const size_t t = path->v[i];
      path->v[i] = path->v[path->n - 1 - i];
      path->v[path->n - 1 - i] = t;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_best_first_search(size_t n, const size_t* edges, size_t m, size_t s,
                                                        size_t goal, const double* h, size_t hn, bool directed,
                                                        Result* out) {
  Adj a;
  List path = {NULL, 0, 0}, order = {NULL, 0, 0};
  Item* heap = NULL;
  size_t hs = 0, *p = NULL, i;
  unsigned char* seen = NULL;
  datamunge_status st = DATAMUNGE_OK;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(terminals(n, s, goal));
  if (hn != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "best_first: heuristic size");
  DATAMUNGE_TRY(graph(n, edges, m, directed, &a));
  heap = (Item*)datamunge_alloc(n * sizeof(Item));
  seen = (unsigned char*)datamunge_alloc(n);
  p = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!heap || !seen || !p) {
    st = no_memory();
    goto done;
  }
  memset(seen, 0, n);
  for (i = 0; i < n; ++i) p[i] = n;
  {
    Item x;
    x.h = h[s];
    x.v = s;
    heap_push(heap, &hs, x);
  }
  seen[s] = 1;
  while (hs) {
    const Item top = heap_pop(heap, &hs);
    const size_t u = top.v;
    size_t k;
    if ((st = list_push(&order, u)) != DATAMUNGE_OK) goto done;
    if (u == goal) break;
    for (k = a.start[u]; k < a.start[u + 1]; ++k) {
      const size_t v = a.to[k];
      if (!seen[v]) {
        Item x;
        seen[v] = 1;
        p[v] = u;
        x.h = h[v];
        x.v = v;
        heap_push(heap, &hs, x);
      }
    }
  }
  if ((st = path_from(n, s, goal, p, &path)) != DATAMUNGE_OK) goto done;
  out->found = path.n != 0;
  finish(out, &path, &order);
  path.v = order.v = NULL;
done:
  datamunge_free(path.v);
  datamunge_free(order.v);
  datamunge_free(heap);
  datamunge_free(seen);
  datamunge_free(p);
  adj_free(&a);
  return st;
}

/* ---- beam searches ---- */
typedef struct Path {
  size_t* v;
  size_t n;
} Path;

typedef struct Paths {
  Path* p;
  size_t n, cap;
} Paths;

static void paths_clear(Paths* ps) {
  size_t i;
  for (i = 0; i < ps->n; ++i) datamunge_free(ps->p[i].v);
  ps->n = 0;
}

static void paths_free(Paths* ps) {
  paths_clear(ps);
  datamunge_free(ps->p);
  ps->p = NULL;
  ps->cap = 0;
}

static datamunge_status paths_push(Paths* ps, Path x) {
  if (ps->n == ps->cap) {
    const size_t next = ps->cap ? ps->cap * 2 : 8;
    void* q = datamunge_realloc(ps->p, next * sizeof(Path));
    if (!q) return no_memory();
    ps->p = (Path*)q;
    ps->cap = next;
  }
  ps->p[ps->n++] = x;
  return DATAMUNGE_OK;
}

static datamunge_status extended(const Path* p, size_t v, Path* out) {
  out->n = p->n + 1;
  out->v = (size_t*)datamunge_alloc(out->n * sizeof(size_t));
  if (!out->v) return no_memory();
  memcpy(out->v, p->v, p->n * sizeof(size_t));
  out->v[p->n] = v;
  return DATAMUNGE_OK;
}

static int contains(const Path* p, size_t v) {
  size_t i;
  for (i = 0; i < p->n; ++i)
    if (p->v[i] == v) return 1;
  return 0;
}

/* Stable merge sort by ascending h[back]; equals std::sort's result for up to 16 paths. */
static datamunge_status sort_paths(Paths* ps, const double* h) {
  Path* tmp;
  size_t width, i;
  if (ps->n < 2) return DATAMUNGE_OK;
  tmp = (Path*)datamunge_alloc(ps->n * sizeof(Path));
  if (!tmp) return no_memory();
  for (width = 1; width < ps->n; width *= 2) {
    for (i = 0; i < ps->n; i += 2 * width) {
      const size_t mid = i + width < ps->n ? i + width : ps->n, hi = i + 2 * width < ps->n ? i + 2 * width : ps->n;
      size_t l = i, r = mid, k = i;
      while (l < mid && r < hi) {
        if (h[ps->p[r].v[ps->p[r].n - 1]] < h[ps->p[l].v[ps->p[l].n - 1]])
          tmp[k++] = ps->p[r++];
        else
          tmp[k++] = ps->p[l++];
      }
      while (l < mid) tmp[k++] = ps->p[l++];
      while (r < hi) tmp[k++] = ps->p[r++];
    }
    memcpy(ps->p, tmp, ps->n * sizeof(Path));
  }
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

static datamunge_status found_path(Result* out, const Path* p, List* order) {
  out->path = (size_t*)datamunge_alloc(p->n * sizeof(size_t));
  if (!out->path) return no_memory();
  memcpy(out->path, p->v, p->n * sizeof(size_t));
  out->path_size = p->n;
  out->found = true;
  out->order = order->n ? order->v : NULL;
  out->order_size = order->n;
  if (!order->n) datamunge_free(order->v);
  order->v = NULL;
  return DATAMUNGE_OK;
}

/* Expands every frontier path; returns 1 in *hit when the goal is dequeued. */
static datamunge_status expand(const Adj* a, Paths* frontier, size_t goal, List* order, Paths* next, Result* out,
                               int* hit) {
  size_t i, k;
  *hit = 0;
  for (i = 0; i < frontier->n; ++i) {
    const Path* p = &frontier->p[i];
    const size_t u = p->v[p->n - 1];
    DATAMUNGE_TRY(list_push(order, u));
    if (u == goal) {
      DATAMUNGE_TRY(found_path(out, p, order));
      *hit = 1;
      return DATAMUNGE_OK;
    }
    for (k = a->start[u]; k < a->start[u + 1]; ++k)
      if (!contains(p, a->to[k])) {
        Path x;
        DATAMUNGE_TRY(extended(p, a->to[k], &x));
        if (paths_push(next, x) != DATAMUNGE_OK) {
          datamunge_free(x.v);
          return no_memory();
        }
      }
  }
  return DATAMUNGE_OK;
}

static datamunge_status beam(size_t n, const size_t* edges, size_t m, size_t s, size_t goal, const double* h,
                             size_t hn, size_t width, bool directed, int stack, Result* out) {
  Adj a;
  List order = {NULL, 0, 0};
  Paths frontier = {NULL, 0, 0}, next = {NULL, 0, 0}, deferred = {NULL, 0, 0};
  datamunge_status st;
  int hit = 0;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(terminals(n, s, goal));
  if (hn != n || width == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, stack ? "beam_stack: invalid parameter" : "beam_search: invalid parameter");
  DATAMUNGE_TRY(graph(n, edges, m, directed, &a));
  {
    Path start;
    start.n = 1;
    start.v = (size_t*)datamunge_alloc(sizeof(size_t));
    if (!start.v) {
      st = no_memory();
      goto done;
    }
    start.v[0] = s;
    if ((st = paths_push(&frontier, start)) != DATAMUNGE_OK) {
      datamunge_free(start.v);
      goto done;
    }
  }
  for (;;) {
    Paths t;
    if (stack) {
      if (!frontier.n && !deferred.n) break;
      if (!frontier.n) {
        if ((st = paths_push(&frontier, deferred.p[deferred.n - 1])) != DATAMUNGE_OK) goto done;
        --deferred.n;
      }
    } else if (!frontier.n) {
      break;
    }
    paths_clear(&next);
    if ((st = expand(&a, &frontier, goal, &order, &next, out, &hit)) != DATAMUNGE_OK) goto done;
    if (hit) break;
    if ((st = sort_paths(&next, h)) != DATAMUNGE_OK) goto done;
    if (stack) {
      while (next.n > width) {
        if ((st = paths_push(&deferred, next.p[next.n - 1])) != DATAMUNGE_OK) goto done;
        --next.n;
      }
    } else {
      while (next.n > width) datamunge_free(next.p[--next.n].v);
    }
    paths_clear(&frontier);
    t = frontier;
    frontier = next;
    next = t;
  }
  st = DATAMUNGE_OK;
  if (!hit) {
    out->order = order.n ? order.v : NULL;
    out->order_size = order.n;
    if (!order.n) datamunge_free(order.v);
    order.v = NULL;
  }
done:
  if (st != DATAMUNGE_OK) datamunge_algorithms_UnweightedSearchResult_free(out);
  datamunge_free(order.v);
  paths_free(&frontier);
  paths_free(&next);
  paths_free(&deferred);
  adj_free(&a);
  return st;
}

datamunge_status datamunge_algorithms_beam_search(size_t n, const size_t* edges, size_t m, size_t s, size_t goal,
                                                  const double* h, size_t hn, size_t width, bool directed,
                                                  Result* out) {
  return beam(n, edges, m, s, goal, h, hn, width, directed, 0, out);
}

datamunge_status datamunge_algorithms_beam_stack_search(size_t n, const size_t* edges, size_t m, size_t s,
                                                        size_t goal, const double* h, size_t hn, size_t width,
                                                        bool directed, Result* out) {
  return beam(n, edges, m, s, goal, h, hn, width, directed, 1, out);
}

datamunge_status datamunge_algorithms_bidirectional_search(size_t n, const size_t* edges, size_t m, size_t s,
                                                           size_t goal, Result* out) {
  datamunge_algorithms_PairSearchResult b;
  memset(out, 0, sizeof(*out));
  DATAMUNGE_TRY(terminals(n, s, goal));
  memset(&b, 0, sizeof b);
  DATAMUNGE_TRY(datamunge_algorithms_bidirectional_bfs(n, edges, m, s, goal, false, &b));
  out->found = b.found;
  if (b.path_size) {
    out->path = b.path;
    out->path_size = b.path_size;
    out->order = (size_t*)datamunge_alloc(b.path_size * sizeof(size_t));
    if (!out->order) {
      datamunge_algorithms_PairSearchResult_free(&b);
      memset(out, 0, sizeof(*out));
      return no_memory();
    }
    memcpy(out->order, b.path, b.path_size * sizeof(size_t));
    out->order_size = b.path_size;
    b.path = NULL;
    b.path_size = 0;
  }
  datamunge_algorithms_PairSearchResult_free(&b);
  return DATAMUNGE_OK;
}
