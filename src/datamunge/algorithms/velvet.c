/** @file velvet.c
 *  @brief Hashed (k-1)-mer interning, rank-sorted successors and an iterative Hierholzer walk. */
#include <datamunge/algorithms/velvet.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

void datamunge_algorithms_VelvetWork_free(datamunge_algorithms_VelvetWork* w) {
  if (!w) return;
  datamunge_free(w->sequence);
  datamunge_free(w->walk);
  datamunge_free(w->vertices);
  datamunge_free(w->edges);
  memset(w, 0, sizeof *w);
}

/** @brief FNV-1a over a byte range. */
static uint64_t hash_bytes(const char* p, size_t n) {
  uint64_t h = UINT64_C(14695981039346656037);
  for (size_t i = 0; i < n; ++i) {
    h ^= (unsigned char)p[i];
    h *= UINT64_C(1099511628211);
  }
  return h;
}

/** @brief Scratch shared by the stages. */
typedef struct velvet_state {
  size_t len;           /* vertex bytes, k - 1 */
  const char** src;     /* vertex id -> first occurrence */
  size_t* table;        /* open addressing: id + 1, 0 empty */
  size_t mask;
  size_t count;
} velvet_state;

/** @brief Interns one (k-1)-mer and returns its id. */
static size_t intern(velvet_state* s, const char* p) {
  size_t i = (size_t)hash_bytes(p, s->len) & s->mask;
  for (;;) {
    size_t e = s->table[i];
    if (!e) {
      s->src[s->count] = p;
      s->table[i] = ++s->count;
      return s->count - 1;
    }
    if (memcmp(s->src[e - 1], p, s->len) == 0) return e - 1;
    i = (i + 1) & s->mask;
  }
}

/** @brief Strict order on size_t keys with a context. */
typedef int (*less_fn)(size_t a, size_t b, const void* ctx);

/** @brief Byte-lexicographic order of two vertex ids (distinct ids have distinct strings). */
static int less_ids(size_t a, size_t b, const void* ctx) {
  const velvet_state* s = (const velvet_state*)ctx;
  return memcmp(s->src[a], s->src[b], s->len) < 0;
}

/** @brief Numeric order. */
static int less_size(size_t a, size_t b, const void* ctx) {
  (void)ctx;
  return a < b;
}

/** @brief Bottom-up merge sort of a[0..n) using tmp[0..n). */
static void merge_sort(size_t* a, size_t n, size_t* tmp, less_fn less, const void* ctx) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      size_t mid = lo + width < n ? lo + width : n;
      size_t hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = less(a[j], a[i], ctx) ? a[j++] : a[i++];
      while (i < mid) tmp[k++] = a[i++];
      while (j < hi) tmp[k++] = a[j++];
    }
    memcpy(a, tmp, n * sizeof *a);
  }
}

datamunge_status datamunge_algorithms_velvet_work(const datamunge_text* reads, size_t read_count, int k,
                                                  datamunge_algorithms_VelvetWork* out) {
  memset(out, 0, sizeof *out);
  if (k < 2 || k > 1000) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "velvet k");
  size_t bytes = 0;
  for (size_t r = 0; r < read_count; ++r) {
    if (reads[r].size > 10000000 - bytes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "velvet bytes");
    bytes += reads[r].size;
  }
  const size_t K = (size_t)k;
  size_t m = 0;
  for (size_t r = 0; r < read_count; ++r)
    if (reads[r].size >= K) {
      m += reads[r].size - K + 1;
      if (m > 1000000) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "velvet edges");
    }
  datamunge_algorithms_VelvetWork w;
  memset(&w, 0, sizeof w);
  w.vertex_size = K - 1;
  if (m == 0) {
    w.eulerian = 1;
    w.sequence = (char*)datamunge_calloc(1, 1);
    if (!w.sequence) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    *out = w;
    return DATAMUNGE_OK;
  }
  velvet_state s;
  memset(&s, 0, sizeof s);
  s.len = K - 1;
  size_t cap = 16;
  while (cap < 4 * m) cap *= 2;
  s.mask = cap - 1;
  s.table = (size_t*)datamunge_calloc(cap, sizeof(size_t));
  s.src = (const char**)datamunge_alloc(2 * m * sizeof(const char*));
  w.edges = (size_t*)datamunge_alloc(2 * m * sizeof(size_t));
  size_t *rank_tmp = NULL, *rank = NULL, *order = NULL, *start = NULL, *adj = NULL, *cursor = NULL, *stack = NULL, *circuit = NULL;
  long long* balance = NULL;
  datamunge_status st = DATAMUNGE_OK;
  if (!s.table || !s.src || !w.edges) goto oom;
  for (size_t r = 0; r < read_count; ++r)
    if (reads[r].size >= K)
      for (size_t i = 0; i <= reads[r].size - K; ++i) {
        size_t u = intern(&s, reads[r].data + i);
        size_t v = intern(&s, reads[r].data + i + 1);
        w.edges[2 * w.edge_count] = u;
        w.edges[2 * w.edge_count + 1] = v;
        ++w.edge_count;
      }
  const size_t n = s.count;
  w.vertex_count = n;
  w.vertices = (char*)datamunge_alloc(n * s.len + 1);
  if (!w.vertices) goto oom;
  for (size_t id = 0; id < n; ++id) memcpy(w.vertices + id * s.len, s.src[id], s.len);
  /* Lexicographic order of the vertices and each id's rank in it. */
  order = (size_t*)datamunge_alloc(n * sizeof(size_t));
  rank = (size_t*)datamunge_alloc(n * sizeof(size_t));
  start = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  adj = (size_t*)datamunge_alloc(m * sizeof(size_t));
  cursor = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  balance = (long long*)datamunge_calloc(n, sizeof(long long));
  rank_tmp = (size_t*)datamunge_alloc(m * sizeof(size_t));
  if (!order || !rank || !start || !adj || !cursor || !balance || !rank_tmp) goto oom;
  for (size_t id = 0; id < n; ++id) order[id] = id;
  /* cursor (n entries) is scratch until the CSR fill below. */
  merge_sort(order, n, cursor, less_ids, &s);
  for (size_t i = 0; i < n; ++i) rank[order[i]] = i;
  /* CSR adjacency holding successor ranks, sorted per row. */
  for (size_t e = 0; e < m; ++e) {
    ++start[w.edges[2 * e] + 1];
    ++balance[w.edges[2 * e]];
    --balance[w.edges[2 * e + 1]];
  }
  for (size_t u = 0; u < n; ++u) start[u + 1] += start[u];
  memcpy(cursor, start, n * sizeof(size_t));
  for (size_t e = 0; e < m; ++e) adj[cursor[w.edges[2 * e]]++] = rank[w.edges[2 * e + 1]];
  for (size_t u = 0; u < n; ++u) {
    merge_sort(adj + start[u], start[u + 1] - start[u], rank_tmp, less_size, NULL);
    for (size_t e = start[u]; e < start[u + 1]; ++e) adj[e] = order[adj[e]];
  }
  size_t begin = n;
  int positive = 0, negative = 0;
  for (size_t i = 0; i < n; ++i) {
    size_t id = order[i];
    if (balance[id] == 1) {
      begin = id;
      ++positive;
    } else if (balance[id] == -1) {
      ++negative;
    } else if (balance[id] != 0) {
      goto unresolved;
    }
  }
  if (!((positive == 1 && negative == 1) || (positive == 0 && negative == 0))) goto unresolved;
  if (!positive)
    for (size_t i = 0; i < n; ++i)
      if (start[order[i]] != start[order[i] + 1]) {
        begin = order[i];
        break;
      }
  memset(cursor, 0, n * sizeof(size_t));
  stack = (size_t*)datamunge_alloc((m + 1) * sizeof(size_t));
  circuit = (size_t*)datamunge_alloc((m + 1) * sizeof(size_t));
  if (!stack || !circuit) goto oom;
  {
    size_t top = 0, cn = 0;
    stack[top++] = begin;
    while (top) {
      size_t u = stack[top - 1];
      if (cursor[u] < start[u + 1] - start[u]) {
        stack[top++] = adj[start[u] + cursor[u]++];
        ++w.consumed;
      } else {
        circuit[cn++] = u;
        --top;
      }
    }
    if (w.consumed != m) goto unresolved;
    w.walk = (size_t*)datamunge_alloc(cn * sizeof(size_t));
    w.sequence = (char*)datamunge_alloc(s.len + cn);
    if (!w.walk || !w.sequence) goto oom;
    for (size_t i = 0; i < cn; ++i) w.walk[i] = circuit[cn - 1 - i];
    w.walk_size = cn;
    memcpy(w.sequence, s.src[w.walk[0]], s.len);
    for (size_t i = 1; i < cn; ++i) w.sequence[s.len + i - 1] = s.src[w.walk[i]][s.len - 1];
    w.sequence_size = s.len + cn - 1;
    w.sequence[w.sequence_size] = '\0';
    w.eulerian = 1;
  }
  goto finish;
unresolved:
  w.sequence = (char*)datamunge_calloc(1, 1);
  if (!w.sequence) goto oom;
  goto finish;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
finish:
  datamunge_free(s.table);
  datamunge_free((void*)s.src);
  datamunge_free(order);
  datamunge_free(rank);
  datamunge_free(rank_tmp);
  datamunge_free(start);
  datamunge_free(adj);
  datamunge_free(cursor);
  datamunge_free(balance);
  datamunge_free(stack);
  datamunge_free(circuit);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_VelvetWork_free(&w);
    return st;
  }
  *out = w;
  return DATAMUNGE_OK;
}
