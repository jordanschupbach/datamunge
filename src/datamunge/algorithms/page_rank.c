/** @file page_rank.c
 *  @brief Checked sparse PageRank power loop with update and edge-transfer capture.
 */
#include <datamunge/algorithms/page_rank.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

typedef datamunge_algorithms_PageRankTrace pr_trace;

datamunge_algorithms_PageRankOptions datamunge_algorithms_page_rank_default_options(void) {
  datamunge_algorithms_PageRankOptions o = {.85, 1e-12, 1000, 1000000};
  return o;
}

static datamunge_status pr_add(size_t a, size_t b, size_t* out) {
  if (b > SIZE_MAX - a) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PageRank: count geometry");
  *out = a + b;
  return DATAMUNGE_OK;
}

static datamunge_status pr_charge(pr_trace* h, size_t cap, size_t units) {
  if (!h) return DATAMUNGE_OK;
  size_t next = 0;
  DATAMUNGE_TRY(pr_add(h->captured_entries, units, &next));
  if (cap && next > cap) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PageRank: actual capture quota");
  h->captured_entries = next;
  return DATAMUNGE_OK;
}

static datamunge_status pr_grow(void** p, size_t* cap, size_t need, size_t size) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t nc = *cap ? *cap : 16;
  while (nc < need) nc *= 2;
  void* q = datamunge_realloc(*p, nc * size);
  if (!q) return datamunge_error(DATAMUNGE_NO_MEMORY, "PageRank: out of memory");
  *p = q;
  *cap = nc;
  return DATAMUNGE_OK;
}

static datamunge_status pr_run(size_t n, const datamunge_algorithms_PageRankEdge* edges, size_t m,
                               datamunge_algorithms_PageRankOptions options, double* scores,
                               datamunge_algorithms_PageRankRun* result, pr_trace* h) {
  for (size_t i = 0; i < m; ++i)
    if (edges[i].source >= n || edges[i].destination >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PageRank: endpoint out of range");
  if (!isfinite(options.damping) || options.damping < 0 || options.damping >= 1 || !isfinite(options.tolerance) ||
      options.tolerance <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "PageRank: complete finite numerical controls required");
  /* the C++ original also bounded n by std::vector max_size() of doubles and of 24-byte adjacency rows */
  if (n > (size_t)PTRDIFF_MAX / sizeof(double) || n > (size_t)PTRDIFF_MAX / 24 || n > 9007199254740991ULL ||
      m > 9007199254740991ULL)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "PageRank: complete graph geometry");
  const size_t cap = options.max_trace_entries;
  if (h) {
    size_t e2 = 0, n2 = 0, s = 0, units = 0;
    DATAMUNGE_TRY(pr_add(m, m, &e2));
    DATAMUNGE_TRY(pr_add(n, n, &n2));
    DATAMUNGE_TRY(pr_add(e2, n2, &s));
    DATAMUNGE_TRY(pr_add(4, s, &units));
    DATAMUNGE_TRY(pr_charge(h, cap, units));
  }
  if (!scores && n) return DATAMUNGE_OK; /* validation only */
  datamunge_algorithms_PageRankRun r;
  memset(&r, 0, sizeof r);
  if (!n) {
    r.converged = true;
    *result = r;
    return DATAMUNGE_OK;
  }
  datamunge_status st = DATAMUNGE_OK;
  size_t* offsets = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  size_t* targets = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  double* rank = (double*)datamunge_alloc(n * sizeof(double));
  double* next = (double*)datamunge_alloc(n * sizeof(double));
  size_t iter_cap = 0, before_cap = 0, after_cap = 0, transfer_cap = 0;
  if (!offsets || !targets || !rank || !next) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "PageRank: out of memory");
    goto done;
  }
  /* adjacency in original insertion order per source */
  memset(offsets, 0, (n + 1) * sizeof(size_t));
  for (size_t i = 0; i < m; ++i) ++offsets[edges[i].source + 1];
  for (size_t u = 0; u < n; ++u) offsets[u + 1] += offsets[u];
  {
    size_t* fill = (size_t*)datamunge_alloc(n * sizeof(size_t));
    if (!fill) {
      st = datamunge_error(DATAMUNGE_NO_MEMORY, "PageRank: out of memory");
      goto done;
    }
    memcpy(fill, offsets, n * sizeof(size_t));
    for (size_t i = 0; i < m; ++i) targets[fill[edges[i].source]++] = edges[i].destination;
    datamunge_free(fill);
  }
  for (size_t i = 0; i < n; ++i) rank[i] = 1.0 / (double)n;
  for (size_t iteration = 0; iteration < options.max_iterations; ++iteration) {
    datamunge_algorithms_PageRankIteration step;
    memset(&step, 0, sizeof step);
    if ((st = pr_add(iteration, 1, &step.ordinal)) != DATAMUNGE_OK) goto done;
    if (h) {
      size_t n2 = 0, units = 0;
      if ((st = pr_add(n, n, &n2)) != DATAMUNGE_OK || (st = pr_add(1, n2, &units)) != DATAMUNGE_OK ||
          (st = pr_charge(h, cap, units)) != DATAMUNGE_OK)
        goto done;
      const size_t k = h->iteration_count;
      if ((st = pr_grow((void**)&h->before, &before_cap, (k + 1) * n, sizeof(double))) != DATAMUNGE_OK) goto done;
      memcpy(h->before + k * n, rank, n * sizeof(double));
      step.transfer_begin = h->transfer_count;
    }
    double dangling = 0;
    for (size_t u = 0; u < n; ++u) {
      if ((st = pr_add(r.dangling_checks, 1, &r.dangling_checks)) != DATAMUNGE_OK) goto done;
      if (offsets[u] == offsets[u + 1]) dangling += rank[u];
    }
    const double base = (1 - options.damping) / (double)n + options.damping * dangling / (double)n;
    for (size_t i = 0; i < n; ++i) next[i] = base;
    for (size_t u = 0; u < n; ++u) {
      const size_t degree = offsets[u + 1] - offsets[u];
      for (size_t k = offsets[u]; k < offsets[u + 1]; ++k) {
        const size_t v = targets[k];
        datamunge_algorithms_PageRankTransfer t;
        t.iteration = step.ordinal;
        t.source = u;
        t.destination = v;
        t.out_degree = degree;
        t.source_rank = rank[u];
        t.contribution = options.damping * rank[u] / (double)degree;
        t.destination_before = next[v];
        t.destination_after = next[v] + t.contribution;
        if (!isfinite(t.destination_after)) {
          st = datamunge_error(DATAMUNGE_OVERFLOW, "PageRank: nonfinite transfer");
          goto done;
        }
        if (h) {
          if ((st = pr_charge(h, cap, 1)) != DATAMUNGE_OK ||
              (st = pr_grow((void**)&h->transfers, &transfer_cap, h->transfer_count + 1, sizeof t)) != DATAMUNGE_OK)
            goto done;
          h->transfers[h->transfer_count++] = t;
        }
        next[v] = t.destination_after;
        if ((st = pr_add(r.edge_transfers, 1, &r.edge_transfers)) != DATAMUNGE_OK) goto done;
      }
    }
    double error = 0;
    for (size_t i = 0; i < n; ++i) error += fabs(next[i] - rank[i]);
    if (!isfinite(error) || !isfinite(base) || !isfinite(dangling)) {
      st = datamunge_error(DATAMUNGE_OVERFLOW, "PageRank: nonfinite iteration");
      goto done;
    }
    double* swap = rank;
    rank = next;
    next = swap;
    r.iterations = step.ordinal;
    r.last_change = error;
    r.contraction_bound = options.damping / (1 - options.damping) * error;
    if (h) {
      const size_t k = h->iteration_count;
      if ((st = pr_grow((void**)&h->after, &after_cap, (k + 1) * n, sizeof(double))) != DATAMUNGE_OK ||
          (st = pr_grow((void**)&h->iterations, &iter_cap, k + 1, sizeof step)) != DATAMUNGE_OK)
        goto done;
      memcpy(h->after + k * n, rank, n * sizeof(double));
      step.dangling_mass = dangling;
      step.uniform_base = base;
      step.l1_change = error;
      step.transfer_end = h->transfer_count;
      h->iterations[k] = step;
      h->iteration_count = k + 1;
    }
    if (error < options.tolerance) {
      r.converged = true;
      break;
    }
  }
  memcpy(scores, rank, n * sizeof(double));
  *result = r;
done:
  datamunge_free(offsets);
  datamunge_free(targets);
  datamunge_free(rank);
  datamunge_free(next);
  return st;
}

datamunge_status datamunge_algorithms_page_rank_run(size_t n, const datamunge_algorithms_PageRankEdge* edges,
                                                    size_t m, datamunge_algorithms_PageRankOptions options,
                                                    double* scores, datamunge_algorithms_PageRankRun* out) {
  return pr_run(n, edges, m, options, scores, out, NULL);
}

void datamunge_algorithms_PageRankTrace_free(pr_trace* t) {
  if (!t) return;
  datamunge_free(t->iterations);
  datamunge_free(t->before);
  datamunge_free(t->after);
  datamunge_free(t->transfers);
  memset(t, 0, sizeof *t);
}

datamunge_status datamunge_algorithms_page_rank_trace(size_t n, const datamunge_algorithms_PageRankEdge* edges,
                                                      size_t m, datamunge_algorithms_PageRankOptions options,
                                                      double* scores, datamunge_algorithms_PageRankRun* out,
                                                      pr_trace* trace) {
  memset(trace, 0, sizeof *trace);
  datamunge_status st = pr_run(n, edges, m, options, scores, out, trace);
  if (st != DATAMUNGE_OK) datamunge_algorithms_PageRankTrace_free(trace);
  return st;
}

void datamunge_algorithms_page_rank_demo_edges(datamunge_algorithms_PageRankEdge edges[3]) {
  static const datamunge_algorithms_PageRankEdge demo[3] = {{0, 2}, {1, 2}, {2, 2}};
  memcpy(edges, demo, sizeof demo);
}
