/** @file trust_rank.c
 *  @brief Seeded power iteration over a CSR adjacency in edge order. */
#include <datamunge/algorithms/trust_rank.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <string.h>

void datamunge_algorithms_TrustRankWork_free(datamunge_algorithms_TrustRankWork* w) {
  if (!w) return;
  datamunge_free(w->rank);
  datamunge_free(w->teleport);
  datamunge_free(w->iterates);
  datamunge_free(w->deltas);
  memset(w, 0, sizeof *w);
}

datamunge_status datamunge_algorithms_trust_rank_work(size_t n, const size_t* edges, size_t edge_count,
                                                      const size_t* seeds, size_t seed_count, double damping,
                                                      double tolerance, size_t max_iterations, size_t max_records,
                                                      datamunge_algorithms_TrustRankWork* out) {
  memset(out, 0, sizeof *out);
  if (!n || n > 1000000 || edge_count > 10000000 || !seed_count || !isfinite(damping) || damping < 0 ||
      damping >= 1 || !isfinite(tolerance) || tolerance <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trust_rank: parameters");
  for (size_t e = 0; e < edge_count; ++e)
    if (edges[2 * e] >= n || edges[2 * e + 1] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trust_rank: edge");
  for (size_t i = 0; i < seed_count; ++i)
    if (seeds[i] >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trust_rank: seed");
  if (max_records > 1000000 / n || max_iterations > 100000000 / (n + edge_count))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "trust_rank: budget");
  datamunge_algorithms_TrustRankWork r;
  memset(&r, 0, sizeof r);
  r.n = n;
  r.rank = (double*)datamunge_calloc(n, sizeof(double));
  r.teleport = (double*)datamunge_calloc(n, sizeof(double));
  double* next = (double*)datamunge_calloc(n, sizeof(double));
  size_t* start = (size_t*)datamunge_calloc(n + 1, sizeof(size_t));
  size_t* adj = (size_t*)datamunge_alloc((edge_count ? edge_count : 1) * sizeof(size_t));
  if (max_records) r.iterates = (double*)datamunge_alloc(max_records * n * sizeof(double));
  if (!r.rank || !r.teleport || !next || !start || !adj || (max_records && !r.iterates)) {
    datamunge_free(next);
    datamunge_free(start);
    datamunge_free(adj);
    datamunge_algorithms_TrustRankWork_free(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  for (size_t i = 0; i < seed_count; ++i) r.teleport[seeds[i]] += 1.0 / seed_count;
  memcpy(r.rank, r.teleport, n * sizeof(double));
  /* CSR adjacency keeping edge order within each source. */
  for (size_t e = 0; e < edge_count; ++e) ++start[edges[2 * e] + 1];
  for (size_t u = 0; u < n; ++u) start[u + 1] += start[u];
  size_t* cursor = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!cursor) {
    datamunge_free(next);
    datamunge_free(start);
    datamunge_free(adj);
    datamunge_algorithms_TrustRankWork_free(&r);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memcpy(cursor, start, n * sizeof(size_t));
  for (size_t e = 0; e < edge_count; ++e) adj[cursor[edges[2 * e]]++] = edges[2 * e + 1];
  datamunge_free(cursor);
  if (max_records) {
    memcpy(r.iterates, r.rank, n * sizeof(double));
    r.iterate_count = 1;
  }
  size_t deltas_cap = 0;
  for (size_t it = 0; it < max_iterations; ++it) {
    double dangling = 0;
    for (size_t u = 0; u < n; ++u)
      if (start[u] == start[u + 1]) dangling += r.rank[u];
    for (size_t v = 0; v < n; ++v) next[v] = (1 - damping) * r.teleport[v] + damping * dangling * r.teleport[v];
    for (size_t u = 0; u < n; ++u) {
      size_t deg = start[u + 1] - start[u];
      for (size_t e = start[u]; e < start[u + 1]; ++e) {
        next[adj[e]] += damping * r.rank[u] / (double)deg;
        ++r.edge_visits;
      }
    }
    double error = 0;
    for (size_t u = 0; u < n; ++u) error += fabs(next[u] - r.rank[u]);
    double* swap = r.rank;
    r.rank = next;
    next = swap;
    ++r.iterations;
    if (r.iterations > deltas_cap) {
      size_t cap = deltas_cap ? deltas_cap * 2 : 64;
      double* d = (double*)datamunge_realloc(r.deltas, cap * sizeof(double));
      if (!d) {
        datamunge_free(next);
        datamunge_free(start);
        datamunge_free(adj);
        datamunge_algorithms_TrustRankWork_free(&r);
        return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
      }
      r.deltas = d;
      deltas_cap = cap;
    }
    r.deltas[it] = error;
    if (r.iterate_count < max_records) memcpy(r.iterates + r.iterate_count++ * n, r.rank, n * sizeof(double));
    if (error < tolerance) {
      r.converged = 1;
      break;
    }
  }
  datamunge_free(next);
  datamunge_free(start);
  datamunge_free(adj);
  *out = r;
  return DATAMUNGE_OK;
}
