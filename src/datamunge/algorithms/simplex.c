/** @file simplex.c
 *  @brief Bounded primal tableau producer with explicit unresolved status. */
#include <datamunge/algorithms/simplex.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>
#include <string.h>

#define SX_FAIL(code, msg)                 \
  do {                                     \
    st = datamunge_error(code, "%s", msg); \
    goto done;                             \
  } while (0)

static datamunge_status grow(void** data, size_t* cap, size_t need, size_t elem) {
  if (need <= *cap) return DATAMUNGE_OK;
  size_t c = *cap ? *cap : 4;
  while (c < need) c *= 2;
  if (c > SIZE_MAX / elem) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  void* p = datamunge_realloc(*data, c * elem);
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  *data = p;
  *cap = c;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_simplex_run(const double* c, size_t n, const double* A, const double* b, size_t m,
                                                  datamunge_algorithms_SimplexOptions o, int capture,
                                                  datamunge_algorithms_SimplexRun* r) {
  const size_t limit = SIZE_MAX;
  if (!isfinite(o.tolerance) || o.tolerance <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simplex: shape/tolerance");
  for (size_t j = 0; j < n; ++j)
    if (!isfinite(c[j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simplex: objective");
  for (size_t i = 0; i < m; ++i) {
    if (!isfinite(b[i]) || b[i] < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simplex: constraint shape/rhs");
    for (size_t j = 0; j < n; ++j)
      if (!isfinite(A[i * n + j])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "simplex: coefficient");
  }
  if (m == limit || n > limit - m - 1) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "simplex: dimensions");
  const size_t total = n + m, width = total + 1, height = m + 1;
  if (width > limit / height) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "simplex: cells capacity");
  const size_t cells = width * height;
  /* std::vector<double> / std::vector<std::vector<double>> max_size bounds of the original. */
  if ((o.max_cells && cells > o.max_cells) || width > (size_t)PTRDIFF_MAX / sizeof(double) ||
      height > (size_t)PTRDIFF_MAX / (3 * sizeof(void*)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "simplex: tableau policy");
  memset(r, 0, sizeof *r);
  r->rows = m;
  r->width = width;
  datamunge_status st = DATAMUNGE_OK;
  if (cells > limit / sizeof(double)) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  double* T = (double*)datamunge_alloc(cells * sizeof(double));
  size_t* basis = (size_t*)datamunge_alloc((m ? m : 1) * sizeof(size_t));
  size_t hist_cap = 0, basis_cap = 0, tab_cap = 0;
  if (!T || !basis) SX_FAIL(DATAMUNGE_NO_MEMORY, "out of memory");
  memset(T, 0, cells * sizeof(double));
  for (size_t i = 0; i < m; ++i) {
    if (n) memcpy(T + i * width, A + i * n, n * sizeof(double));
    T[i * width + n + i] = 1;
    T[i * width + total] = b[i];
    basis[i] = n + i;
  }
  double* obj = T + m * width;
  for (size_t j = 0; j < n; ++j) obj[j] = -c[j];
  size_t retained = 0;
  for (;;) {
    size_t entering = total;
    for (size_t j = 0; j < total; ++j)
      if (obj[j] < -o.tolerance) {
        entering = j;
        break;
      }
    if (entering == total) {
      r->status = DATAMUNGE_ALGORITHMS_SIMPLEX_OPTIMAL;
      break;
    }
    if (r->pivots == o.max_pivots) {
      r->status = DATAMUNGE_ALGORITHMS_SIMPLEX_ITERATION_LIMIT;
      break;
    }
    size_t leaving = m;
    double best = 0;
    for (size_t i = 0; i < m; ++i)
      if (T[i * width + entering] > o.tolerance) {
        const double ratio = T[i * width + total] / T[i * width + entering];
        if (!isfinite(ratio)) SX_FAIL(DATAMUNGE_DOMAIN_ERROR, "simplex: nonfinite arithmetic");
        if (leaving == m || ratio < best || (ratio == best && basis[i] < basis[leaving])) {
          best = ratio;
          leaving = i;
        }
      }
    if (leaving == m) {
      r->status = DATAMUNGE_ALGORITHMS_SIMPLEX_UNBOUNDED;
      r->value = 0;
      goto done;
    }
    if (cells > limit - m - 1) SX_FAIL(DATAMUNGE_LENGTH_ERROR, "simplex: capture capacity");
    const size_t copied = cells + m + 1;
    if (capture) {
      if (copied > limit - retained) SX_FAIL(DATAMUNGE_LENGTH_ERROR, "simplex: capture capacity");
      retained += copied;
      if (o.max_history_values && retained > o.max_history_values) SX_FAIL(DATAMUNGE_LENGTH_ERROR, "simplex: history");
    }
    double* lrow = T + leaving * width;
    const double pivot = lrow[entering];
    const size_t old = basis[leaving];
    for (size_t j = 0; j < width; ++j) {
      const double x = lrow[j] / pivot;
      if (!isfinite(x)) SX_FAIL(DATAMUNGE_DOMAIN_ERROR, "simplex: nonfinite arithmetic");
      lrow[j] = x;
      if (r->cell_updates == limit) SX_FAIL(DATAMUNGE_LENGTH_ERROR, "simplex: cell counter");
      ++r->cell_updates;
    }
    for (size_t i = 0; i < height; ++i)
      if (i != leaving) {
        double* row = T + i * width;
        const double factor = row[entering];
        if (factor == 0) continue;
        for (size_t j = 0; j < width; ++j) {
          const double x = row[j] - factor * lrow[j];
          if (!isfinite(x)) SX_FAIL(DATAMUNGE_DOMAIN_ERROR, "simplex: nonfinite arithmetic");
          row[j] = x;
          if (r->cell_updates == limit) SX_FAIL(DATAMUNGE_LENGTH_ERROR, "simplex: cell counter");
          ++r->cell_updates;
        }
      }
    basis[leaving] = entering;
    ++r->pivots;
    if (capture) {
      const size_t k = r->history_size;
      if ((st = grow((void**)&r->history, &hist_cap, k + 1, sizeof *r->history)) != DATAMUNGE_OK ||
          (m && (st = grow((void**)&r->history_basis, &basis_cap, (k + 1) * m, sizeof(size_t))) != DATAMUNGE_OK) ||
          (st = grow((void**)&r->history_tableaux, &tab_cap, (k + 1) * cells, sizeof(double))) != DATAMUNGE_OK)
        goto done;
      r->history[k].entering = entering;
      r->history[k].leaving = old;
      r->history[k].row = leaving;
      r->history[k].pivot = pivot;
      if (m) memcpy(r->history_basis + k * m, basis, m * sizeof(size_t));
      memcpy(r->history_tableaux + k * cells, T, cells * sizeof(double));
      r->history_size = k + 1;
    }
  }
  {
    r->x = (double*)datamunge_alloc((n ? n : 1) * sizeof(double));
    if (!r->x) SX_FAIL(DATAMUNGE_NO_MEMORY, "out of memory");
    r->x_size = n;
    for (size_t j = 0; j < n; ++j) r->x[j] = 0;
    for (size_t i = 0; i < m; ++i)
      if (basis[i] < n) r->x[basis[i]] = T[i * width + total];
    const double value = obj[total];
    if (!isfinite(value)) SX_FAIL(DATAMUNGE_DOMAIN_ERROR, "simplex: nonfinite arithmetic");
    r->value = value;
  }
done:
  datamunge_free(T);
  datamunge_free(basis);
  if (st != DATAMUNGE_OK) datamunge_algorithms_SimplexRun_free(r);
  return st;
}

void datamunge_algorithms_SimplexRun_free(datamunge_algorithms_SimplexRun* run) {
  if (!run) return;
  datamunge_free(run->x);
  datamunge_free(run->history);
  datamunge_free(run->history_basis);
  datamunge_free(run->history_tableaux);
  memset(run, 0, sizeof *run);
}
