/** @file network_analysis.c
 *  @brief PageRank system assembly (see network_analysis.h). */
#include <datamunge/algorithms/network_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/linalg/sparse.h>

#include <stdint.h>
#include <string.h>

static void csr_free(datamunge_algorithms_PageRankCSR* m) {
  datamunge_free(m->row_ptr);
  datamunge_free(m->col_idx);
  datamunge_free(m->values);
  memset(m, 0, sizeof *m);
}

void datamunge_algorithms_PageRankSystem_free(datamunge_algorithms_PageRankSystem* s) {
  if (!s) return;
  csr_free(&s->matrix);
  csr_free(&s->transpose);
  datamunge_free(s->rhs);
  memset(s, 0, sizeof *s);
}

/** @brief Compresses COO triplets (taking ownership) into @p out. */
static datamunge_status to_csr(size_t n, size_t* r, size_t* c, double* v, size_t count, datamunge_algorithms_PageRankCSR* out) {
  size_t kept = 0;
  if (count) DATAMUNGE_TRY(datamunge_linalg_coo_compress_f64(r, c, v, count, &kept));
  out->row_ptr = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  if (!out->row_ptr) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  datamunge_linalg_csr_row_ptr_from_coo(r, kept, n, out->row_ptr);
  out->col_idx = c;
  out->values = v;
  out->nnz = kept;
  datamunge_free(r);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_page_rank_system(size_t n, const size_t* edges, size_t m, double damping,
                                                       datamunge_algorithms_PageRankSystem* out) {
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i < m; ++i)
    if (edges[2 * i] >= n || edges[2 * i + 1] >= n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "network analysis: endpoint out of range");
  if (!(damping >= 0 && damping < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "page_rank_system: damping must be in [0, 1)");
  if (n > SIZE_MAX / sizeof(double) - 1 || m > SIZE_MAX / sizeof(double) - n)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double* out_degree = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  if (!out_degree) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < n; ++i) out_degree[i] = 0.0;
  for (size_t i = 0; i < m; ++i) out_degree[edges[2 * i]] += 1.0;
  for (size_t i = 0; i < n; ++i)
    if (out_degree[i] == 0.0) {
      datamunge_free(out_degree);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "page_rank_system: every vertex needs an out-edge");
    }
  const size_t count = n + m, bytes = (count ? count : 1);
  datamunge_algorithms_PageRankSystem s;
  memset(&s, 0, sizeof s);
  s.n = n;
  size_t* ar = (size_t*)datamunge_alloc(bytes * sizeof(size_t));
  size_t* ac = (size_t*)datamunge_alloc(bytes * sizeof(size_t));
  double* av = (double*)datamunge_alloc(bytes * sizeof(double));
  size_t* tr = (size_t*)datamunge_alloc(bytes * sizeof(size_t));
  size_t* tc = (size_t*)datamunge_alloc(bytes * sizeof(size_t));
  double* tv = (double*)datamunge_alloc(bytes * sizeof(double));
  s.rhs = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (!ar || !ac || !av || !tr || !tc || !tv || !s.rhs) {
    st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    goto fail;
  }
  for (size_t i = 0; i < n; ++i) {
    ar[i] = ac[i] = tr[i] = tc[i] = i;
    av[i] = tv[i] = 1.0;
  }
  for (size_t i = 0; i < m; ++i) {
    const size_t u = edges[2 * i], v = edges[2 * i + 1];
    ar[n + i] = v;
    ac[n + i] = u;
    av[n + i] = -damping / out_degree[u];
    tr[n + i] = u;
    tc[n + i] = v;
    tv[n + i] = -damping / out_degree[u];
  }
  st = to_csr(n, ar, ac, av, count, &s.matrix);
  if (st != DATAMUNGE_OK) goto fail;
  ar = NULL;
  ac = NULL;
  av = NULL;
  st = to_csr(n, tr, tc, tv, count, &s.transpose);
  if (st != DATAMUNGE_OK) goto fail;
  tr = NULL;
  tc = NULL;
  tv = NULL;
  for (size_t i = 0; i < n; ++i) s.rhs[i] = (1 - damping) / (double)n;
  datamunge_free(out_degree);
  *out = s;
  return DATAMUNGE_OK;
fail:
  datamunge_free(out_degree);
  datamunge_free(ar);
  datamunge_free(ac);
  datamunge_free(av);
  datamunge_free(tr);
  datamunge_free(tc);
  datamunge_free(tv);
  datamunge_algorithms_PageRankSystem_free(&s);
  return st;
}
