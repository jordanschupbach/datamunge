/** @file tarjan_lca.c
 *  @brief Iterative offline LCA with an invocation-owned union-find (C port of tarjan_lca.cpp). */
#include <datamunge/algorithms/tarjan_lca.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

datamunge_algorithms_TarjanLCAOptions datamunge_algorithms_TarjanLCAOptions_default(void) {
  datamunge_algorithms_TarjanLCAOptions o = {1000000, 1000000, 1000000};
  return o;
}

void datamunge_algorithms_TarjanLCARun_free(datamunge_algorithms_TarjanLCARun* run) {
  if (!run) return;
  datamunge_free(run->lca);
  datamunge_free(run->entered);
  datamunge_free(run->finished);
  datamunge_free(run->steps);
  memset(run, 0, sizeof *run);
}

static datamunge_status increment(size_t* n) {
  if (*n == SIZE_MAX) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCA counter");
  ++*n;
  return DATAMUNGE_OK;
}

typedef struct Dsu {
  size_t* parent;
  size_t* rank;
  datamunge_algorithms_TarjanLCARun* run;
} Dsu;

static datamunge_status dsu_find(Dsu* d, size_t x, size_t* out) {
  size_t root = x;
  DATAMUNGE_TRY(increment(&d->run->find_calls));
  while (d->parent[root] != root) {
    DATAMUNGE_TRY(increment(&d->run->parent_hops));
    root = d->parent[root];
  }
  while (d->parent[x] != root) {
    size_t next = d->parent[x];
    d->parent[x] = root;
    x = next;
  }
  *out = root;
  return DATAMUNGE_OK;
}

static datamunge_status dsu_unite(Dsu* d, size_t a, size_t b, size_t* out) {
  size_t ra, rb;
  DATAMUNGE_TRY(dsu_find(d, a, &ra));
  DATAMUNGE_TRY(dsu_find(d, b, &rb));
  if (ra != rb) {
    if (d->rank[ra] < d->rank[rb]) {
      size_t t = ra;
      ra = rb;
      rb = t;
    }
    d->parent[rb] = ra;
    if (d->rank[ra] == d->rank[rb]) ++d->rank[ra];
    DATAMUNGE_TRY(increment(&d->run->unions));
  }
  *out = ra;
  return DATAMUNGE_OK;
}

typedef struct Frame {
  size_t node, parent, next;
} Frame;

typedef struct Ctx {
  datamunge_algorithms_TarjanLCARun* r;
  const size_t* ancestor;
  size_t cap, max_records;
  int capture;
} Ctx;

static datamunge_status record(Ctx* c, const char* action, size_t u, size_t other, size_t query, size_t rep) {
  datamunge_algorithms_TarjanLCAStep* s;
  if (!c->capture) return DATAMUNGE_OK;
  if (c->max_records && c->r->step_count >= c->max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCA history");
  if (c->r->step_count == c->cap) {
    size_t cap = c->cap ? 2 * c->cap : 64;
    datamunge_algorithms_TarjanLCAStep* g =
        (datamunge_algorithms_TarjanLCAStep*)datamunge_realloc(c->r->steps, cap * sizeof *g);
    if (!g) return datamunge_error(DATAMUNGE_NO_MEMORY, "LCA: out of memory");
    c->r->steps = g;
    c->cap = cap;
  }
  s = &c->r->steps[c->r->step_count++];
  s->action = action;
  s->vertex = u;
  s->other = other;
  s->query = query;
  s->representative = rep;
  s->ancestor = c->ancestor[rep];
  return DATAMUNGE_OK;
}

static datamunge_status execute(size_t n, size_t root, const datamunge_algorithms_TarjanLCAPair* edges,
                                size_t edge_count, const datamunge_algorithms_TarjanLCAPair* queries, size_t q,
                                const datamunge_algorithms_TarjanLCAOptions* options, int capture,
                                datamunge_algorithms_TarjanLCARun* out) {
  datamunge_algorithms_TarjanLCAOptions o = options ? *options : datamunge_algorithms_TarjanLCAOptions_default();
  datamunge_algorithms_TarjanLCARun r;
  datamunge_status st = DATAMUNGE_OK;
  size_t i, k, *adj_off = NULL, *adj = NULL, *at_off = NULL, *at_w = NULL, *at_k = NULL, *cur = NULL;
  size_t *ancestor = NULL, *reps = NULL, *dparent = NULL, *drank = NULL, *validation = NULL, nv = 0, ns = 0;
  char *seen = NULL, *black = NULL;
  Frame* stack = NULL;
  Dsu dsu;
  Ctx ctx;
  memset(out, 0, sizeof *out);
  memset(&r, 0, sizeof r);
  if (!n || root >= n || edge_count != n - 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCA tree/root count");
  if ((o.max_vertices && n > o.max_vertices) || (o.max_queries && q > o.max_queries) || n == SIZE_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LCA geometry");
  for (i = 0; i < edge_count; ++i)
    if (edges[i].first >= n || edges[i].second >= n || edges[i].first == edges[i].second)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCA tree endpoints/loop");
  for (i = 0; i < q; ++i)
    if (queries[i].first >= n || queries[i].second >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCA query endpoint");
  /* Compressed adjacency and per-vertex query lists in the reference push order. */
  adj_off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  at_off = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  cur = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  adj = (size_t*)datamunge_alloc((2 * edge_count + 1) * sizeof(size_t));
  at_w = (size_t*)datamunge_alloc((2 * q + 1) * sizeof(size_t));
  at_k = (size_t*)datamunge_alloc((2 * q + 1) * sizeof(size_t));
  seen = (char*)datamunge_calloc(n, 1);
  black = (char*)datamunge_calloc(n, 1);
  ancestor = (size_t*)datamunge_alloc(n * sizeof(size_t));
  reps = (size_t*)datamunge_alloc(n * sizeof(size_t));
  dparent = (size_t*)datamunge_alloc(n * sizeof(size_t));
  drank = (size_t*)datamunge_calloc(n, sizeof(size_t));
  validation = (size_t*)datamunge_alloc(2 * n * sizeof(size_t));
  stack = (Frame*)datamunge_alloc(n * sizeof(Frame));
  r.lca = (size_t*)datamunge_calloc(q ? q : 1, sizeof(size_t));
  r.entered = (size_t*)datamunge_alloc(n * sizeof(size_t));
  r.finished = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!adj_off || !at_off || !cur || !adj || !at_w || !at_k || !seen || !black || !ancestor || !reps || !dparent ||
      !drank || !validation || !stack || !r.lca || !r.entered || !r.finished)
    goto oom;
  r.lca_count = q;
  for (i = 0; i < edge_count; ++i) {
    ++adj_off[edges[i].first + 1];
    ++adj_off[edges[i].second + 1];
  }
  for (i = 0; i < n; ++i) adj_off[i + 1] += adj_off[i];
  memcpy(cur, adj_off, (n + 1) * sizeof(size_t));
  for (i = 0; i < edge_count; ++i) {
    adj[cur[edges[i].first]++] = edges[i].second;
    adj[cur[edges[i].second]++] = edges[i].first;
  }
  /* Validation DFS: each vertex is pushed at most once. */
  validation[0] = root;
  validation[1] = n;
  nv = 1;
  seen[root] = 1;
  while (nv) {
    size_t u = validation[2 * (nv - 1)], p = validation[2 * (nv - 1) + 1], e;
    --nv;
    ++r.preflight_nodes;
    for (e = adj_off[u]; e < adj_off[u + 1]; ++e) {
      size_t v = adj[e];
      if ((st = increment(&r.preflight_edges)) != DATAMUNGE_OK) goto fail;
      if (v == p) continue;
      if (seen[v]) {
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCA cycle/duplicate");
        goto fail;
      }
      seen[v] = 1;
      validation[2 * nv] = v;
      validation[2 * nv + 1] = u;
      ++nv;
    }
  }
  if (r.preflight_nodes != n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "LCA disconnected tree");
    goto fail;
  }
  for (k = 0; k < q; ++k) {
    ++at_off[queries[k].first + 1];
    ++at_off[queries[k].second + 1];
  }
  for (i = 0; i < n; ++i) at_off[i + 1] += at_off[i];
  memcpy(cur, at_off, (n + 1) * sizeof(size_t));
  for (k = 0; k < q; ++k) {
    size_t a = queries[k].first, b = queries[k].second;
    at_w[cur[a]] = b;
    at_k[cur[a]++] = k;
    at_w[cur[b]] = a;
    at_k[cur[b]++] = k;
  }
  for (i = 0; i < n; ++i) ancestor[i] = reps[i] = dparent[i] = i;
  dsu.parent = dparent;
  dsu.rank = drank;
  dsu.run = &r;
  ctx.r = &r;
  ctx.ancestor = ancestor;
  ctx.cap = 0;
  ctx.max_records = o.max_records;
  ctx.capture = capture;
  stack[0].node = root;
  stack[0].parent = n;
  stack[0].next = 0;
  ns = 1;
  r.node_count = n;
  r.entered[0] = root;
  {
    size_t entered = 1, finished = 0;
    if ((st = record(&ctx, "enter", root, n, q, root)) != DATAMUNGE_OK) goto fail;
    while (ns) {
      Frame* f = &stack[ns - 1];
      if (f->next < adj_off[f->node + 1] - adj_off[f->node]) {
        size_t v = adj[adj_off[f->node] + f->next++], u;
        if ((st = increment(&r.edge_visits)) != DATAMUNGE_OK) goto fail;
        if (v == f->parent) continue;
        u = f->node;
        ancestor[v] = v;
        r.entered[entered++] = v;
        if ((st = record(&ctx, "enter", v, n, q, v)) != DATAMUNGE_OK) goto fail;
        stack[ns].node = v;
        stack[ns].parent = u;
        stack[ns].next = 0;
        ++ns;
      } else {
        size_t u = f->node, p = f->parent, e;
        black[u] = 1;
        r.finished[finished++] = u;
        if ((st = record(&ctx, "black", u, n, q, reps[u])) != DATAMUNGE_OK) goto fail;
        for (e = at_off[u]; e < at_off[u + 1]; ++e) {
          size_t w = at_w[e], kk = at_k[e];
          if ((st = increment(&r.query_visits)) != DATAMUNGE_OK) goto fail;
          if (black[w]) {
            size_t rep;
            if ((st = dsu_find(&dsu, w, &rep)) != DATAMUNGE_OK) goto fail;
            r.lca[kk] = ancestor[rep];
            if ((st = increment(&r.answer_writes)) != DATAMUNGE_OK) goto fail;
            if ((st = record(&ctx, "answer", u, w, kk, rep)) != DATAMUNGE_OK) goto fail;
          }
        }
        --ns;
        if (p != n) {
          size_t rep;
          if ((st = dsu_unite(&dsu, p, u, &rep)) != DATAMUNGE_OK) goto fail;
          ancestor[rep] = p;
          reps[p] = rep;
          if ((st = record(&ctx, "union", p, u, q, rep)) != DATAMUNGE_OK) goto fail;
        }
      }
    }
  }
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "LCA: out of memory");
fail:
  datamunge_algorithms_TarjanLCARun_free(&r);
done:
  datamunge_free(adj_off);
  datamunge_free(at_off);
  datamunge_free(cur);
  datamunge_free(adj);
  datamunge_free(at_w);
  datamunge_free(at_k);
  datamunge_free(seen);
  datamunge_free(black);
  datamunge_free(ancestor);
  datamunge_free(reps);
  datamunge_free(dparent);
  datamunge_free(drank);
  datamunge_free(validation);
  datamunge_free(stack);
  if (st == DATAMUNGE_OK) *out = r;
  return st;
}

datamunge_status datamunge_algorithms_tarjan_lca_run(size_t n, size_t root, const datamunge_algorithms_TarjanLCAPair* edges,
                                                     size_t edge_count, const datamunge_algorithms_TarjanLCAPair* queries,
                                                     size_t query_count, const datamunge_algorithms_TarjanLCAOptions* options,
                                                     datamunge_algorithms_TarjanLCARun* out) {
  return execute(n, root, edges, edge_count, queries, query_count, options, 0, out);
}

datamunge_status datamunge_algorithms_tarjan_lca_trace(size_t n, size_t root,
                                                       const datamunge_algorithms_TarjanLCAPair* edges, size_t edge_count,
                                                       const datamunge_algorithms_TarjanLCAPair* queries,
                                                       size_t query_count,
                                                       const datamunge_algorithms_TarjanLCAOptions* options,
                                                       datamunge_algorithms_TarjanLCARun* out) {
  return execute(n, root, edges, edge_count, queries, query_count, options, 1, out);
}
