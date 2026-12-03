/** @file permanova.c
 *  @brief Gower-matrix PERMANOVA by projections, PCoA-based dispersion, and shared
 *         permutation generation (see permanova.h).
 */
#include <datamunge/stats/permanova.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

static datamunge_status no_memory(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory"); }

static double cm(datamunge_cmat_f64 a, size_t i, size_t j) {
  return a.data[(ptrdiff_t)i * a.row_stride + (ptrdiff_t)j * a.col_stride];
}

static double* zeros(size_t count) {
  double* p = (double*)datamunge_alloc((count ? count : 1) * sizeof(double));
  if (p)
    for (size_t i = 0; i < count; ++i) p[i] = 0.0;
  return p;
}

/* ------------------------------------------------------------------ sorting */

/** @brief Strict ordering of two indices for the merge sort. */
typedef int (*Less)(const void* ctx, size_t a, size_t b);

/** @brief Stable bottom-up merge sort of @p idx (n entries) with scratch @p tmp. */
static void merge_sort(size_t* idx, size_t* tmp, size_t n, Less less, const void* ctx) {
  for (size_t width = 1; width < n; width *= 2) {
    for (size_t lo = 0; lo < n; lo += 2 * width) {
      const size_t mid = lo + width < n ? lo + width : n, hi = lo + 2 * width < n ? lo + 2 * width : n;
      size_t i = lo, j = mid, k = lo;
      while (i < mid && j < hi) tmp[k++] = less(ctx, idx[j], idx[i]) ? idx[j++] : idx[i++];
      while (i < mid) tmp[k++] = idx[i++];
      while (j < hi) tmp[k++] = idx[j++];
    }
    memcpy(idx, tmp, n * sizeof(size_t));
  }
}

/** @brief Bytewise text ordering (as std::string::compare). */
static int text_compare(datamunge_text a, datamunge_text b) {
  const size_t m = a.size < b.size ? a.size : b.size;
  const int c = m ? memcmp(a.data, b.data, m) : 0;
  if (c) return c;
  return (a.size > b.size) - (a.size < b.size);
}

static int text_less(const void* ctx, size_t a, size_t b) {
  const datamunge_text* t = (const datamunge_text*)ctx;
  return text_compare(t[a], t[b]) < 0;
}

static int size_less(const void* ctx, size_t a, size_t b) {
  const size_t* v = (const size_t*)ctx;
  return v[a] < v[b];
}

static int double_less(const void* ctx, size_t a, size_t b) {
  const double* v = (const double*)ctx;
  return v[a] < v[b];
}

/** @brief Sorted unique levels of @p labels: index[i] is the level of label i, rep[g] the first
 *         observation of level g; returns the number of levels in @p count. */
static datamunge_status levels_of(const datamunge_text* labels, size_t n, size_t* index, size_t* rep, size_t* count) {
  size_t* order = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!order || !tmp) {
    datamunge_free(order);
    datamunge_free(tmp);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) order[i] = i;
  merge_sort(order, tmp, n, text_less, labels);
  size_t g = 0;
  for (size_t k = 0; k < n; ++k) {
    if (k > 0 && text_compare(labels[order[k - 1]], labels[order[k]]) != 0) ++g;
    if (k == 0 || text_compare(labels[order[k - 1]], labels[order[k]]) != 0) rep[g] = order[k];
    index[order[k]] = g;
  }
  *count = n ? g + 1 : 0;
  datamunge_free(order);
  datamunge_free(tmp);
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ shared helpers */

/** @brief Validates a dissimilarity matrix; messages are prefixed with @p who. */
static datamunge_status check_distances(datamunge_cmat_f64 d, const char* who) {
  if (d.rows != d.cols || d.rows < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: distances must be a square matrix with n >= 2", who);
  for (size_t i = 0; i < d.rows; ++i)
    for (size_t j = 0; j < d.cols; ++j) {
      const double v = cm(d, i, j);
      if (!isfinite(v) || v < -1e-7)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: distances must be finite and nonnegative", who);
      const double a = fabs(v);
      if (fabs(v - cm(d, j, i)) > 1e-10 * (1.0 < a ? a : 1.0))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: distances must be symmetric", who);
    }
  return DATAMUNGE_OK;
}

/** @brief Gower's double-centred -D^2/2 into the n x n row-major @p g. */
static datamunge_status gower(datamunge_cmat_f64 d, double* g) {
  const size_t n = d.rows;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) g[i * n + j] = -0.5 * cm(d, i, j) * cm(d, i, j);
  double* row = zeros(n);
  if (!row) return no_memory();
  double all = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) row[i] += g[i * n + j] / (double)n;
  for (size_t i = 0; i < n; ++i) all += row[i] / (double)n;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) g[i * n + j] += all - row[i] - row[j];
  datamunge_free(row);
  return DATAMUNGE_OK;
}

/** @brief A growable set of orthonormal columns of length n. */
typedef struct Basis {
  double* q;
  size_t count, capacity, n;
} Basis;

/** @brief Modified Gram-Schmidt (two passes): appends the centred columns of @p cols that are
 *         not aliased to @p basis. */
static datamunge_status orthonormalize(datamunge_cmat_f64 cols, Basis* basis, double* v) {
  const size_t n = cols.rows;
  for (size_t c = 0; c < cols.cols; ++c) {
    double mean = 0;
    for (size_t i = 0; i < n; ++i) mean += cm(cols, i, c) / (double)n;
    double before = 0;
    for (size_t i = 0; i < n; ++i) {
      v[i] = cm(cols, i, c) - mean;
      before += v[i] * v[i];
    }
    if (!(before > 0)) continue;
    for (int pass = 0; pass < 2; ++pass)
      for (size_t b = 0; b < basis->count; ++b) {
        const double* q = basis->q + b * n;
        double dot = 0;
        for (size_t i = 0; i < n; ++i) dot += q[i] * v[i];
        for (size_t i = 0; i < n; ++i) v[i] -= dot * q[i];
      }
    double after = 0;
    for (size_t i = 0; i < n; ++i) after += v[i] * v[i];
    if (sqrt(after) <= 1e-7 * sqrt(before)) continue;
    if (basis->count == basis->capacity) {
      const size_t cap = basis->capacity ? 2 * basis->capacity : 8;
      if (n && cap > SIZE_MAX / sizeof(double) / n) return no_memory();
      double* q = (double*)datamunge_realloc(basis->q, cap * n * sizeof(double) + 1);
      if (!q) return no_memory();
      basis->q = q;
      basis->capacity = cap;
    }
    double* dst = basis->q + basis->count * n;
    for (size_t i = 0; i < n; ++i) dst[i] = v[i] / sqrt(after);
    ++basis->count;
  }
  return DATAMUNGE_OK;
}

/** @brief q^T G_pi q, computed as w^T G w with w[perm[a]] = q[a]. */
static double quadratic(const double* g, const double* q, const size_t* perm, double* w, size_t n) {
  for (size_t a = 0; a < n; ++a) w[perm[a]] = q[a];
  double s = 0;
  for (size_t i = 0; i < n; ++i) {
    double r = 0;
    for (size_t j = 0; j < n; ++j) r += g[i * n + j] * w[j];
    s += w[i] * r;
  }
  return s;
}

/** @brief Permutation source: explicit rows, or random shuffles within strata blocks. */
typedef struct Permuter {
  size_t n;
  const datamunge_stats_PermutationRows* explicit_rows;
  size_t count; /* permutations to produce */
  size_t* block_idx;   /* observations grouped by ascending stratum, ascending within */
  size_t* block_start; /* nblocks + 1 offsets */
  size_t nblocks;
  size_t* shuffled;
  datamunge_random_SplitMix64 engine;
  datamunge_random_Source rng;
} Permuter;

static void permuter_free(Permuter* p) {
  datamunge_free(p->block_idx);
  datamunge_free(p->block_start);
  datamunge_free(p->shuffled);
  memset(p, 0, sizeof *p);
}

/** @brief Validates explicit permutations or prepares random ones (as the C++ make_permutations). */
static datamunge_status permuter_init(Permuter* p, size_t n, size_t count, uint64_t seed, const size_t* strata,
                                      size_t strata_size, const datamunge_stats_PermutationRows* rows) {
  memset(p, 0, sizeof *p);
  p->n = n;
  if (rows->count > 0) {
    unsigned char* seen = (unsigned char*)datamunge_alloc(n ? n : 1);
    if (!seen) return no_memory();
    for (size_t r = 0; r < rows->count; ++r) {
      if (rows->sizes[r] != n) {
        datamunge_free(seen);
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation_matrix rows must have n entries");
      }
      memset(seen, 0, n ? n : 1);
      for (size_t k = 0; k < n; ++k) {
        const size_t v = rows->rows[r][k];
        if (v >= n || seen[v]) {
          datamunge_free(seen);
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permutation_matrix rows must be permutations of 0..n-1");
        }
        seen[v] = 1;
      }
    }
    datamunge_free(seen);
    p->explicit_rows = rows;
    p->count = rows->count;
    return DATAMUNGE_OK;
  }
  if (strata_size != 0 && strata_size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "strata must have one entry per observation");
  p->count = count;
  p->block_idx = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  p->block_start = (size_t*)datamunge_alloc((n + 1) * sizeof(size_t));
  p->shuffled = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc((n ? n : 1) * sizeof(size_t));
  if (!p->block_idx || !p->block_start || !p->shuffled || !tmp) {
    datamunge_free(tmp);
    permuter_free(p);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) p->block_idx[i] = i;
  if (strata_size) merge_sort(p->block_idx, tmp, n, size_less, strata);
  datamunge_free(tmp);
  p->nblocks = 0;
  for (size_t k = 0; k < n; ++k)
    if (k == 0 || (strata_size && strata[p->block_idx[k]] != strata[p->block_idx[k - 1]]))
      p->block_start[p->nblocks++] = k;
  p->block_start[p->nblocks] = n;
  datamunge_random_SplitMix64_seed(&p->engine, seed);
  p->rng = datamunge_random_SplitMix64_source(&p->engine);
  return DATAMUNGE_OK;
}

/** @brief Writes permutation @p r into @p perm (random ones must be requested in order). */
static datamunge_status permuter_next(Permuter* p, size_t r, size_t* perm) {
  const size_t n = p->n;
  if (p->explicit_rows) {
    memcpy(perm, p->explicit_rows->rows[r], n * sizeof(size_t));
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < n; ++i) perm[i] = i;
  for (size_t b = 0; b < p->nblocks; ++b) {
    const size_t* idx = p->block_idx + p->block_start[b];
    const size_t size = p->block_start[b + 1] - p->block_start[b];
    for (size_t k = 0; k < size; ++k) p->shuffled[k] = idx[k];
    for (size_t i = size; i > 1; --i) {
      uint64_t pick = 0;
      datamunge_status st = datamunge_random_uniform_u64(&p->rng, 0, i - 1, &pick);
      if (st != DATAMUNGE_OK) return st;
      const size_t t = p->shuffled[i - 1];
      p->shuffled[i - 1] = p->shuffled[pick];
      p->shuffled[pick] = t;
    }
    for (size_t k = 0; k < size; ++k) perm[idx[k]] = p->shuffled[k];
  }
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ public API */

void datamunge_stats_Permanova_clear(datamunge_stats_Permanova* p) {
  if (!p) return;
  datamunge_free(p->rows);
  memset(p, 0, sizeof *p);
}

void datamunge_stats_Dispersion_clear(datamunge_stats_Dispersion* d) {
  if (!d) return;
  datamunge_free(d->group_rows);
  datamunge_free(d->distances);
  datamunge_free(d->group_mean_distances);
  datamunge_free(d->eigenvalues);
  datamunge_free(d->coordinates);
  memset(d, 0, sizeof *d);
}

datamunge_status datamunge_stats_bray_curtis_distances(datamunge_cmat_f64 x, double* out) {
  const size_t n = x.rows;
  for (size_t i = 0; i < n; ++i)
    for (size_t k = 0; k < x.cols; ++k)
      if (!(cm(x, i, k) >= 0) || !isfinite(cm(x, i, k)))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                               "bray_curtis_distances: abundances must be nonnegative and finite");
  for (size_t i = 0; i < n * n; ++i) out[i] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      double num = 0, den = 0;
      for (size_t k = 0; k < x.cols; ++k) {
        num += fabs(cm(x, i, k) - cm(x, j, k));
        den += cm(x, i, k) + cm(x, j, k);
      }
      out[i * n + j] = out[j * n + i] = den > 0 ? num / den : 0.0;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_factor_term_columns(const datamunge_text* labels, size_t n, double** columns,
                                                     size_t* cols) {
  *columns = NULL;
  *cols = 0;
  if (n == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "factor_term: no labels");
  size_t* index = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* rep = (size_t*)datamunge_alloc(n * sizeof(size_t));
  datamunge_status st = DATAMUNGE_OK;
  size_t levels = 0;
  if (!index || !rep) {
    st = no_memory();
    goto done;
  }
  if ((st = levels_of(labels, n, index, rep, &levels)) != DATAMUNGE_OK) goto done;
  {
    const size_t k = levels - 1;
    double* m = zeros(n * k);
    if (!m) {
      st = no_memory();
      goto done;
    }
    for (size_t i = 0; i < n; ++i)
      if (index[i] > 0) m[i * k + index[i] - 1] = 1;
    *columns = m;
    *cols = k;
  }
done:
  datamunge_free(index);
  datamunge_free(rep);
  return st;
}

datamunge_status datamunge_stats_interaction_columns(datamunge_cmat_f64 a, datamunge_cmat_f64 b, double* out) {
  if (a.rows != b.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "interaction_term: terms must have the same rows");
  const size_t k = a.cols * b.cols;
  for (size_t i = 0; i < a.rows * k; ++i) out[i] = 0.0;
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t p = 0; p < a.cols; ++p)
      for (size_t q = 0; q < b.cols; ++q) out[i * k + q * a.cols + p] = cm(a, i, p) * cm(b, i, q);
  return DATAMUNGE_OK;
}

static const double kNaN = NAN;

/** @brief Static row labels. */
static datamunge_text label(const char* s) {
  datamunge_text t;
  t.data = s;
  t.size = strlen(s);
  return t;
}

/** @brief Working state of one PERMANOVA. */
typedef struct Pm {
  const double* g;
  size_t n, rank, nterms;
  double total;
  const Basis* basis;
  const size_t* block_begin; /* nterms */
  const size_t* block_end;
  const Basis* reduced; /* nterms (margin only) */
  datamunge_stats_PermanovaBy by;
  double* w;
  double* col_ss;
} Pm;

/** @brief Numerator sums of squares of each tested row and the residual SS for @p perm. */
static void statistics(const Pm* s, const size_t* perm, double* ss, double* res) {
  double model = 0;
  for (size_t c = 0; c < s->rank; ++c) model += (s->col_ss[c] = quadratic(s->g, s->basis->q + c * s->n, perm, s->w, s->n));
  *res = s->total - model;
  if (s->by == DATAMUNGE_STATS_PERMANOVA_BY_OVERALL) {
    ss[0] = model;
  } else if (s->by == DATAMUNGE_STATS_PERMANOVA_BY_TERMS) {
    for (size_t k = 0; k < s->nterms; ++k) {
      double a = 0.0;
      for (size_t c = s->block_begin[k]; c < s->block_end[k]; ++c) a = a + s->col_ss[c];
      ss[k] = a;
    }
  } else {
    for (size_t k = 0; k < s->nterms; ++k) {
      double t = 0;
      for (size_t b = 0; b < s->reduced[k].count; ++b) t += quadratic(s->g, s->reduced[k].q + b * s->n, perm, s->w, s->n);
      ss[k] = model - t;
    }
  }
}

datamunge_status datamunge_stats_permanova(datamunge_cmat_f64 distances, const datamunge_stats_PermanovaTerm* terms,
                                           size_t nterms, const datamunge_stats_PermanovaOptions* options,
                                           datamunge_stats_Permanova* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = check_distances(distances, "permanova");
  if (st != DATAMUNGE_OK) return st;
  const size_t n = distances.rows;
  if (nterms == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permanova: need at least one term");
  for (size_t k = 0; k < nterms; ++k)
    if (terms[k].columns.rows != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permanova: every term needs one row per observation");
  const double eps = sqrt(DBL_EPSILON);
  const datamunge_stats_PermanovaBy by = options->by;
  const size_t nrow = by == DATAMUNGE_STATS_PERMANOVA_BY_OVERALL ? 1 : nterms;
  Basis basis = {NULL, 0, 0, n};
  Basis* reduced = NULL;
  Permuter perm;
  memset(&perm, 0, sizeof perm);
  double* g = n <= SIZE_MAX / sizeof(double) / n ? zeros(n * n) : NULL;
  double* v = zeros(n);
  double* w = zeros(n);
  size_t* blocks = (size_t*)datamunge_alloc(2 * nterms * sizeof(size_t));
  size_t* dfs = (size_t*)datamunge_alloc(nrow * sizeof(size_t));
  double* ss0 = zeros(nrow);
  double* ss = zeros(nrow);
  double* f0 = zeros(nrow);
  size_t* exceed = (size_t*)datamunge_alloc(nrow * sizeof(size_t));
  size_t* p = (size_t*)datamunge_alloc(n * sizeof(size_t));
  double* col_ss = NULL;
  if (!g || !v || !w || !blocks || !dfs || !ss0 || !ss || !f0 || !exceed || !p) {
    st = no_memory();
    goto done;
  }
  if ((st = gower(distances, g)) != DATAMUNGE_OK) goto done;
  double total = 0;
  for (size_t i = 0; i < n; ++i) total += g[i * n + i];
  /* Sequential orthonormal basis, recording each term's block. */
  for (size_t k = 0; k < nterms; ++k) {
    blocks[k] = basis.count;
    if ((st = orthonormalize(terms[k].columns, &basis, v)) != DATAMUNGE_OK) goto done;
    blocks[nterms + k] = basis.count;
  }
  const size_t rank = basis.count;
  if (rank == 0 || rank + 1 >= n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "permanova: the model needs 1 <= rank <= n - 2");
    goto done;
  }
  const size_t r = n - rank - 1;
  /* Marginal (reduced-model) bases: all terms but one. */
  if (by == DATAMUNGE_STATS_PERMANOVA_BY_MARGIN) {
    reduced = (Basis*)datamunge_alloc(nterms * sizeof(Basis));
    if (!reduced) {
      st = no_memory();
      goto done;
    }
    for (size_t k = 0; k < nterms; ++k) reduced[k] = (Basis){NULL, 0, 0, n};
    for (size_t k = 0; k < nterms; ++k)
      for (size_t j = 0; j < nterms; ++j)
        if (j != k && (st = orthonormalize(terms[j].columns, &reduced[k], v)) != DATAMUNGE_OK) goto done;
  }
  col_ss = zeros(rank);
  if (!col_ss) {
    st = no_memory();
    goto done;
  }
  Pm s = {g, n, rank, nterms, total, &basis, blocks, blocks + nterms, reduced, by, w, col_ss};
  if (by == DATAMUNGE_STATS_PERMANOVA_BY_OVERALL)
    dfs[0] = rank;
  else
    for (size_t k = 0; k < nterms; ++k)
      dfs[k] = by == DATAMUNGE_STATS_PERMANOVA_BY_TERMS ? blocks[nterms + k] - blocks[k] : rank - reduced[k].count;
  for (size_t i = 0; i < n; ++i) p[i] = i;
  double res0 = 0;
  statistics(&s, p, ss0, &res0);
  for (size_t k = 0; k < nrow; ++k)
    f0[k] = dfs[k] ? (ss0[k] / (double)dfs[k]) / (res0 / (double)r) : kNaN;

  if ((st = permuter_init(&perm, n, options->permutations, options->seed, options->strata, options->strata_size,
                          &options->permutation_matrix)) != DATAMUNGE_OK)
    goto done;
  for (size_t k = 0; k < nrow; ++k) exceed[k] = 0;
  for (size_t q = 0; q < perm.count; ++q) {
    if ((st = permuter_next(&perm, q, p)) != DATAMUNGE_OK) goto done;
    double res = 0;
    statistics(&s, p, ss, &res);
    for (size_t k = 0; k < nrow; ++k)
      if (dfs[k] && (ss[k] / (double)dfs[k]) / (res / (double)r) >= f0[k] - eps) ++exceed[k];
  }
  out->rows = (datamunge_stats_PermanovaRow*)datamunge_alloc((nrow + 2) * sizeof(datamunge_stats_PermanovaRow));
  if (!out->rows) {
    st = no_memory();
    goto done;
  }
  out->row_count = nrow + 2;
  out->permutations = perm.count;
  for (size_t k = 0; k < nrow; ++k) {
    datamunge_stats_PermanovaRow* row = &out->rows[k];
    row->term = by == DATAMUNGE_STATS_PERMANOVA_BY_OVERALL ? label("Model") : terms[k].name;
    row->df = dfs[k];
    row->sum_of_squares = ss0[k];
    row->r_squared = ss0[k] / total;
    row->f = f0[k];
    row->p_value = dfs[k] && perm.count ? ((double)exceed[k] + 1) / ((double)perm.count + 1) : kNaN;
  }
  out->rows[nrow] = (datamunge_stats_PermanovaRow){label("Residual"), r, res0, res0 / total, kNaN, kNaN};
  out->rows[nrow + 1] = (datamunge_stats_PermanovaRow){label("Total"), n - 1, total, 1.0, kNaN, kNaN};
done:
  permuter_free(&perm);
  if (reduced)
    for (size_t k = 0; k < nterms; ++k) datamunge_free(reduced[k].q);
  datamunge_free(reduced);
  datamunge_free(basis.q);
  datamunge_free(g);
  datamunge_free(v);
  datamunge_free(w);
  datamunge_free(blocks);
  datamunge_free(dfs);
  datamunge_free(ss0);
  datamunge_free(ss);
  datamunge_free(f0);
  datamunge_free(exceed);
  datamunge_free(p);
  datamunge_free(col_ss);
  if (st != DATAMUNGE_OK) datamunge_stats_Permanova_clear(out);
  return st;
}

/** @brief Geometric median of @p m points of dimension @p k (row-major @p pts): Weiszfeld
 *         iteration from the coordinate-wise median; the mean for at most two points. */
static datamunge_status spatial_median(const double* pts, size_t m, size_t k, double* med) {
  double* v = zeros(m);
  size_t* idx = (size_t*)datamunge_alloc(m * sizeof(size_t));
  size_t* tmp = (size_t*)datamunge_alloc(m * sizeof(size_t));
  double* num = zeros(k);
  double* next = zeros(k);
  datamunge_status st = DATAMUNGE_OK;
  if (!v || !idx || !tmp || !num || !next) {
    st = no_memory();
    goto done;
  }
  for (size_t c = 0; c < k; ++c) {
    for (size_t a = 0; a < m; ++a) {
      v[a] = pts[a * k + c];
      idx[a] = a;
    }
    merge_sort(idx, tmp, m, double_less, v);
    med[c] = m % 2 ? v[idx[m / 2]] : (v[idx[m / 2 - 1]] + v[idx[m / 2]]) / 2;
  }
  if (m <= 2) {
    /* Any point on the segment minimizes; use the mean (the minimizer chosen by symmetry). */
    for (size_t c = 0; c < k; ++c) {
      med[c] = 0;
      for (size_t a = 0; a < m; ++a) med[c] += pts[a * k + c] / (double)m;
    }
    goto done;
  }
  for (int it = 0; it < 100000; ++it) {
    for (size_t c = 0; c < k; ++c) num[c] = 0.0;
    double den = 0;
    int at_point = 0;
    for (size_t a = 0; a < m; ++a) {
      const double* q = pts + a * k;
      double s = 0;
      for (size_t c = 0; c < k; ++c) s += (q[c] - med[c]) * (q[c] - med[c]);
      const double r = sqrt(s);
      if (r < 1e-14) {
        at_point = 1;
        continue;
      }
      for (size_t c = 0; c < k; ++c) num[c] += q[c] / r;
      den += 1 / r;
    }
    for (size_t c = 0; c < k; ++c) next[c] = num[c] / den;
    double step = 0, scale = 0;
    for (size_t c = 0; c < k; ++c) {
      const double ds = fabs(next[c] - med[c]), dm = fabs(med[c]);
      step = step < ds ? ds : step;
      scale = scale < dm ? dm : scale;
    }
    memcpy(med, next, k * sizeof(double));
    if (step <= 1e-15 * (scale < 1e-300 ? 1e-300 : scale) || (at_point && step == 0)) break;
  }
done:
  datamunge_free(v);
  datamunge_free(idx);
  datamunge_free(tmp);
  datamunge_free(num);
  datamunge_free(next);
  return st;
}

/** @brief One-way ANOVA F of @p z over the groups. */
static double anova(const double* z, const size_t* gi, const double* count, size_t n, size_t ng, double* mean,
                    double* ssb, double* ssw) {
  for (size_t g = 0; g < ng; ++g) mean[g] = 0.0;
  double grand = 0;
  for (size_t i = 0; i < n; ++i) {
    mean[gi[i]] += z[i] / count[gi[i]];
    grand += z[i] / (double)n;
  }
  *ssb = *ssw = 0;
  for (size_t i = 0; i < n; ++i) {
    *ssb += (mean[gi[i]] - grand) * (mean[gi[i]] - grand);
    *ssw += (z[i] - mean[gi[i]]) * (z[i] - mean[gi[i]]);
  }
  return (*ssb / (double)(ng - 1)) / (*ssw / (double)(n - ng));
}

datamunge_status datamunge_stats_dispersion_test(datamunge_cmat_f64 distances, const datamunge_text* groups,
                                                 size_t ngroups, const datamunge_stats_DispersionOptions* options,
                                                 datamunge_stats_Dispersion* out) {
  memset(out, 0, sizeof *out);
  datamunge_status st = check_distances(distances, "dispersion_test");
  if (st != DATAMUNGE_OK) return st;
  const size_t n = distances.rows;
  if (ngroups != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dispersion_test: one group label per observation");
  const double eps = sqrt(DBL_EPSILON);
  Permuter perm;
  memset(&perm, 0, sizeof perm);
  size_t* gi = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* rep = (size_t*)datamunge_alloc(n * sizeof(size_t));
  double* g = n <= SIZE_MAX / sizeof(double) / n ? zeros(n * n) : NULL;
  double* values = zeros(n);
  double* vectors = zeros(n * n);
  size_t* keep = (size_t*)datamunge_alloc(n * sizeof(size_t));
  unsigned char* positive = (unsigned char*)datamunge_alloc(n);
  size_t* members = (size_t*)datamunge_alloc(n * sizeof(size_t));
  size_t* axes = (size_t*)datamunge_alloc(n * sizeof(size_t));
  double* pts = zeros(n * n);
  double* center = zeros(n);
  double* dpos = zeros(n);
  double* dneg = zeros(n);
  double* count = zeros(n);
  double* mean = zeros(n);
  double* resid = zeros(n);
  double* z = zeros(n);
  size_t* p = (size_t*)datamunge_alloc(n * sizeof(size_t));
  if (!gi || !rep || !g || !values || !vectors || !keep || !positive || !members || !axes || !pts || !center ||
      !dpos || !dneg || !count || !mean || !resid || !z || !p) {
    st = no_memory();
    goto done;
  }
  size_t ng = 0;
  if ((st = levels_of(groups, n, gi, rep, &ng)) != DATAMUNGE_OK) goto done;
  if (ng < 2 || ng >= n) {
    st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dispersion_test: need 2 <= groups < n");
    goto done;
  }
  out->n = n;
  out->group_count = ng;
  out->group_rows = (size_t*)datamunge_alloc(ng * sizeof(size_t));
  out->distances = zeros(n);
  out->group_mean_distances = zeros(ng);
  if (!out->group_rows || !out->distances || !out->group_mean_distances) {
    st = no_memory();
    goto done;
  }
  memcpy(out->group_rows, rep, ng * sizeof(size_t));

  /* PCoA with positive and negative axes. */
  if ((st = gower(distances, g)) != DATAMUNGE_OK) goto done;
  if ((st = datamunge_linalg_symmetric_eigen_f64(datamunge_cmat_f64_of(g, n, n), values,
                                                 datamunge_mat_f64_of(vectors, n, n))) != DATAMUNGE_OK)
    goto done;
  {
    const double tol = sqrt(DBL_EPSILON);
    const double scaled = tol * values[0];
    const double cut = tol < scaled ? scaled : tol; /* std::max(tol, tol * front) */
    size_t nk = 0;
    for (size_t k = 0; k < n; ++k)
      if (fabs(values[k]) > cut) keep[nk++] = k;
    out->axis_count = nk;
    out->eigenvalues = zeros(nk);
    out->coordinates = zeros(n * nk);
    if (!out->eigenvalues || !out->coordinates) {
      st = no_memory();
      goto done;
    }
    for (size_t c = 0; c < nk; ++c) {
      const double lambda = values[keep[c]];
      out->eigenvalues[c] = lambda;
      positive[c] = lambda > 0;
      for (size_t i = 0; i < n; ++i) out->coordinates[i * nk + c] = vectors[i * n + keep[c]] * sqrt(fabs(lambda));
    }
    /* Group centers, separately on real (positive) and imaginary (negative) axes. */
    for (size_t gr = 0; gr < ng; ++gr) {
      size_t nm = 0;
      for (size_t i = 0; i < n; ++i)
        if (gi[i] == gr) members[nm++] = i;
      for (int pass = 0; pass < 2; ++pass) {
        const unsigned char sign = pass == 0;
        size_t na = 0;
        for (size_t c = 0; c < nk; ++c)
          if (positive[c] == sign) axes[na++] = c;
        if (na == 0) continue;
        for (size_t m = 0; m < nm; ++m)
          for (size_t c = 0; c < na; ++c) pts[m * na + c] = out->coordinates[members[m] * nk + axes[c]];
        if (options->center == DATAMUNGE_STATS_DISPERSION_CENTER_CENTROID) {
          for (size_t c = 0; c < na; ++c) center[c] = 0.0;
          for (size_t m = 0; m < nm; ++m)
            for (size_t c = 0; c < na; ++c) center[c] += pts[m * na + c] / (double)nm;
        } else if ((st = spatial_median(pts, nm, na, center)) != DATAMUNGE_OK) {
          goto done;
        }
        for (size_t m = 0; m < nm; ++m) {
          double s = 0;
          for (size_t c = 0; c < na; ++c) s += (pts[m * na + c] - center[c]) * (pts[m * na + c] - center[c]);
          (sign ? dpos : dneg)[members[m]] = s;
        }
      }
    }
  }
  for (size_t i = 0; i < n; ++i) count[gi[i]] += 1;
  for (size_t i = 0; i < n; ++i) {
    const double dd = dpos[i] - dneg[i];
    out->distances[i] = sqrt(dd < 0.0 ? 0.0 : dd); /* std::max(dd, 0.0) */
    if (options->bias_adjust) out->distances[i] *= sqrt(count[gi[i]] / (count[gi[i]] - 1));
  }
  /* One-way ANOVA of the distances. */
  out->df_groups = ng - 1;
  out->df_residual = n - ng;
  out->f = anova(out->distances, gi, count, n, ng, mean, &out->sum_sq_groups, &out->sum_sq_residual);
  {
    double cdf = 0;
    if ((st = datamunge_random_f_cdf(out->f, (double)(ng - 1), (double)(n - ng), &cdf)) != DATAMUNGE_OK) goto done;
    out->parametric_p_value = 1 - cdf;
  }
  for (size_t i = 0; i < n; ++i) out->group_mean_distances[gi[i]] += out->distances[i] / count[gi[i]];
  /* Permute residuals from the group means. */
  for (size_t i = 0; i < n; ++i) resid[i] = out->distances[i] - out->group_mean_distances[gi[i]];
  if ((st = permuter_init(&perm, n, options->permutations, options->seed, NULL, 0, &options->permutation_matrix)) !=
      DATAMUNGE_OK)
    goto done;
  {
    size_t exceed = 0;
    for (size_t q = 0; q < perm.count; ++q) {
      if ((st = permuter_next(&perm, q, p)) != DATAMUNGE_OK) goto done;
      for (size_t i = 0; i < n; ++i) z[i] = resid[p[i]];
      double a = 0, b = 0;
      if (anova(z, gi, count, n, ng, mean, &a, &b) >= out->f - eps) ++exceed;
    }
    out->permutations = perm.count;
    out->permutation_p_value = perm.count == 0 ? kNaN : ((double)exceed + 1) / ((double)perm.count + 1);
  }
done:
  permuter_free(&perm);
  datamunge_free(gi);
  datamunge_free(rep);
  datamunge_free(g);
  datamunge_free(values);
  datamunge_free(vectors);
  datamunge_free(keep);
  datamunge_free(positive);
  datamunge_free(members);
  datamunge_free(axes);
  datamunge_free(pts);
  datamunge_free(center);
  datamunge_free(dpos);
  datamunge_free(dneg);
  datamunge_free(count);
  datamunge_free(mean);
  datamunge_free(resid);
  datamunge_free(z);
  datamunge_free(p);
  if (st != DATAMUNGE_OK) datamunge_stats_Dispersion_clear(out);
  return st;
}
