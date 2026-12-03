/** @file embedding_quality.c
 *  @brief Trustworthiness, continuity and co-ranking behind datamunge/stats/embedding_quality.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/embedding_quality.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "embedding quality: out of memory");
}

/** @brief Scratch for ordered_neighbours(). */
typedef struct Work {
  double* dist;
  size_t* tmp;
} Work;

/** @brief Stable merge sort of indices by distance. */
static void sort_by_distance(size_t* a, size_t* tmp, size_t n, const double* d) {
  if (n < 2) return;
  const size_t h = n / 2;
  sort_by_distance(a, tmp, h, d);
  sort_by_distance(a + h, tmp, n - h, d);
  size_t i = 0, j = h, k = 0;
  while (i < h && j < n) tmp[k++] = d[a[j]] < d[a[i]] ? a[j++] : a[i++];
  while (i < h) tmp[k++] = a[i++];
  while (j < n) tmp[k++] = a[j++];
  memcpy(a, tmp, n * sizeof *a);
}

/** @brief Other rows ordered by squared distance from row @p i (ties by index) into @p idx (n - 1). */
static void ordered_neighbours(datamunge_cmat_f64 A, size_t i, Work* w, size_t* idx) {
  const size_t n = A.rows;
  for (size_t j = 0; j < n; ++j) {
    double s = 0.0;
    for (size_t c = 0; c < A.cols; ++c) {
      const double d = A.data[(ptrdiff_t)i * A.row_stride + (ptrdiff_t)c * A.col_stride] -
                       A.data[(ptrdiff_t)j * A.row_stride + (ptrdiff_t)c * A.col_stride];
      s += d * d;
    }
    w->dist[j] = s;
  }
  size_t m = 0;
  for (size_t j = 0; j < n; ++j)
    if (j != i) idx[m++] = j;
  sort_by_distance(idx, w->tmp, m, w->dist);
}

static datamunge_status alloc_work(size_t n, Work* w, size_t** a, size_t** b, size_t** rank) {
  w->dist = (double*)datamunge_alloc(n * sizeof(double));
  w->tmp = (size_t*)datamunge_alloc(n * sizeof(size_t));
  *a = (size_t*)datamunge_alloc(n * sizeof(size_t));
  *b = (size_t*)datamunge_alloc(n * sizeof(size_t));
  *rank = (size_t*)datamunge_calloc(n, sizeof(size_t));
  return w->dist && w->tmp && *a && *b && *rank ? DATAMUNGE_OK : no_memory();
}

static void free_work(Work* w, size_t* a, size_t* b, size_t* rank) {
  datamunge_free(w->dist);
  datamunge_free(w->tmp);
  datamunge_free(a);
  datamunge_free(b);
  datamunge_free(rank);
}

/** @brief Venna-Kaski penalty: k nearest in @p near ranked in @p far. */
static datamunge_status rank_penalty(datamunge_cmat_f64 far, datamunge_cmat_f64 near, size_t k, double* out) {
  const size_t n = far.rows;
  if (near.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "trustworthiness: data and embedding have different row counts");
  if (k < 1 || 2 * k >= n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "trustworthiness: k must satisfy 1 <= k < n/2");
  Work w;
  size_t *far_order = NULL, *near_order = NULL, *rank = NULL;
  datamunge_status st = alloc_work(n, &w, &far_order, &near_order, &rank);
  if (st == DATAMUNGE_OK) {
    double penalty = 0.0;
    for (size_t i = 0; i < n; ++i) {
      ordered_neighbours(far, i, &w, far_order);
      for (size_t r = 0; r + 1 < n; ++r) rank[far_order[r]] = r + 1;
      ordered_neighbours(near, i, &w, near_order);
      for (size_t a = 0; a < k; ++a) {
        const size_t j = near_order[a];
        if (rank[j] > k) penalty += (double)(rank[j] - k);
      }
    }
    const double nd = (double)n, kd = (double)k;
    *out = 1.0 - 2.0 / (nd * kd * (2.0 * nd - 3.0 * kd - 1.0)) * penalty;
  }
  free_work(&w, far_order, near_order, rank);
  return st;
}

datamunge_status datamunge_stats_trustworthiness(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding, size_t k,
                                                 double* out) {
  return rank_penalty(data, embedding, k, out);
}

datamunge_status datamunge_stats_continuity(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding, size_t k,
                                            double* out) {
  return rank_penalty(embedding, data, k, out);
}

datamunge_status datamunge_stats_co_ranking_matrix(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding,
                                                   double* q) {
  const size_t n = data.rows;
  if (embedding.rows != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "co_ranking_matrix: data and embedding have different row counts");
  if (n < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "co_ranking_matrix: need at least two rows");
  const size_t m = n - 1;
  Work w;
  size_t *data_order = NULL, *emb_order = NULL, *rank = NULL;
  datamunge_status st = alloc_work(n, &w, &data_order, &emb_order, &rank);
  if (st == DATAMUNGE_OK) {
    memset(q, 0, m * m * sizeof(double));
    for (size_t i = 0; i < n; ++i) {
      ordered_neighbours(data, i, &w, data_order);
      for (size_t r = 0; r < m; ++r) rank[data_order[r]] = r;
      ordered_neighbours(embedding, i, &w, emb_order);
      for (size_t b = 0; b < m; ++b) q[rank[emb_order[b]] * m + b] += 1.0;
    }
  }
  free_work(&w, data_order, emb_order, rank);
  return st;
}

datamunge_status datamunge_stats_neighbourhood_quality(datamunge_cmat_f64 data, datamunge_cmat_f64 embedding,
                                                       size_t max_k, double* trust, double* cont, double* q_nx) {
  const size_t n = data.rows;
  if (max_k < 1 || 2 * max_k >= n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "neighbourhood_quality: max_k must satisfy 1 <= max_k < n/2");
  const size_t m = n - 1;
  if (m > SIZE_MAX / sizeof(double) / m) return no_memory();
  double* Q = (double*)datamunge_alloc(m * m * sizeof(double));
  if (!Q) return no_memory();
  datamunge_status st = datamunge_stats_co_ranking_matrix(data, embedding, Q);
  if (st == DATAMUNGE_OK) {
    const double nd = (double)n;
    for (size_t k = 1; k <= max_k; ++k) {
      double pt = 0, pc = 0, kept = 0;
      for (size_t a = 0; a < m; ++a)
        for (size_t b = 0; b < m; ++b) {
          const double qv = Q[a * m + b];
          if (qv == 0) continue;
          if (b < k && a >= k) pt += (double)(a + 1 - k) * qv;
          if (a < k && b >= k) pc += (double)(b + 1 - k) * qv;
          if (a < k && b < k) kept += qv;
        }
      const double kd = (double)k, norm = 2.0 / (nd * kd * (2.0 * nd - 3.0 * kd - 1.0));
      trust[k - 1] = 1.0 - norm * pt;
      cont[k - 1] = 1.0 - norm * pc;
      q_nx[k - 1] = kept / (kd * nd);
    }
  }
  datamunge_free(Q);
  return st;
}
