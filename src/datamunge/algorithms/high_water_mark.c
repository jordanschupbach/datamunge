/** @file high_water_mark.c
 *  @brief Minimax-path high-water mark and the flood regions around it (high_water_mark.h). */
#include <datamunge/algorithms/high_water_mark.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

typedef struct entry {
  double l;
  size_t u;
} entry;

/* (a.l, a.u) > (b.l, b.u) lexicographically, as std::greater<std::pair<double, size_t>>. */
static int entry_greater(entry a, entry b) { return b.l < a.l || (!(a.l < b.l) && b.u < a.u); }

static void heap_push(entry* heap, size_t* size, entry e) {
  size_t i = (*size)++;
  while (i > 0) {
    size_t p = (i - 1) / 2;
    if (!entry_greater(heap[p], e)) break;
    heap[i] = heap[p];
    i = p;
  }
  heap[i] = e;
}

static entry heap_pop(entry* heap, size_t* size) {
  entry top = heap[0], last = heap[--*size];
  size_t i = 0, n = *size;
  for (;;) {
    size_t c = 2 * i + 1;
    if (c >= n) break;
    if (c + 1 < n && entry_greater(heap[c], heap[c + 1])) ++c;
    if (!entry_greater(last, heap[c])) break;
    heap[i] = heap[c];
    i = c;
  }
  if (n) heap[i] = last;
  return top;
}

static int inside(const double* h, size_t v, double level, int strict) { return strict ? h[v] < level : h[v] <= level; }

static size_t flood(size_t start, const size_t* off, const size_t* adj, const double* h, double level, int strict,
                    char* seen, size_t* stack, size_t n) {
  size_t top = 0, count = 0, k;
  memset(seen, 0, n);
  if (inside(h, start, level, strict)) {
    seen[start] = 1;
    stack[top++] = start;
  }
  while (top) {
    const size_t u = stack[--top];
    ++count;
    for (k = off[u]; k < off[u + 1]; ++k) {
      const size_t v = adj[k];
      if (!seen[v] && inside(h, v, level, strict)) {
        seen[v] = 1;
        stack[top++] = v;
      }
    }
  }
  return count;
}

datamunge_status datamunge_algorithms_high_water_mark(size_t n, const size_t* edges, size_t edge_count, size_t start,
                                                      size_t goal, const double* heuristic, size_t heuristic_size,
                                                      int directed, datamunge_algorithms_HighWaterMark* out) {
  size_t *off = NULL, *fill = NULL, *adj = NULL, *stack = NULL, e, i, heap_size = 0, total;
  double* level = NULL;
  entry* heap = NULL;
  char* seen = NULL;
  datamunge_status st = DATAMUNGE_OK;
  datamunge_algorithms_HighWaterMark r;
  if (start >= n || goal >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "high_water_mark: vertex out of range");
  if (heuristic_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "high_water_mark: one heuristic value per vertex");
  for (e = 0; e < edge_count; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "high_water_mark: edge vertex out of range");
  total = directed ? edge_count : 2 * edge_count;
  off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  fill = (size_t*)datamunge_alloc(n * sizeof(size_t) + 1);
  adj = (size_t*)datamunge_alloc(total * sizeof(size_t) + 1);
  level = (double*)datamunge_alloc(n * sizeof(double));
  heap = (entry*)datamunge_alloc((total + 1) * sizeof(entry));
  seen = (char*)datamunge_alloc(n);
  stack = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!off || !fill || !adj || !level || !heap || !seen || !stack) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "high_water_mark: out of memory");
    goto done;
  }
  for (e = 0; e < edge_count; ++e) {
    ++off[edges[2 * e] + 1];
    if (!directed) ++off[edges[2 * e + 1] + 1];
  }
  for (i = 0; i < n; ++i) off[i + 1] += off[i];
  memcpy(fill, off, n * sizeof(size_t));
  for (e = 0; e < edge_count; ++e) {
    const size_t u = edges[2 * e], v = edges[2 * e + 1];
    adj[fill[u]++] = v;
    if (!directed) adj[fill[v]++] = u;
  }
  for (i = 0; i < n; ++i) level[i] = INFINITY;
  level[start] = heuristic[start];
  {
    entry s0;
    s0.l = level[start];
    s0.u = start;
    heap_push(heap, &heap_size, s0);
  }
  while (heap_size) {
    const entry t = heap_pop(heap, &heap_size);
    size_t k;
    if (t.l > level[t.u]) continue;
    if (t.u == goal) break;
    for (k = off[t.u]; k < off[t.u + 1]; ++k) {
      const size_t v = adj[k];
      const double cand = t.l < heuristic[v] ? heuristic[v] : t.l;
      if (cand < level[v]) {
        entry x;
        level[v] = cand;
        x.l = cand;
        x.u = v;
        heap_push(heap, &heap_size, x);
      }
    }
  }
  r.level = level[goal];
  r.below = 0;
  r.at_most = 0;
  if (r.level != INFINITY) {
    r.below = flood(start, off, adj, heuristic, r.level, 1, seen, stack, n);
    r.at_most = flood(start, off, adj, heuristic, r.level, 0, seen, stack, n);
  }
  *out = r;
done:
  datamunge_free(off);
  datamunge_free(fill);
  datamunge_free(adj);
  datamunge_free(level);
  datamunge_free(heap);
  datamunge_free(seen);
  datamunge_free(stack);
  return st;
}
