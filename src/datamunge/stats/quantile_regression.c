/** @file quantile_regression.c
 *  @brief QuantileRegression: ADMM and exact simplex solvers, dual solution, standard errors
 *         (IID, NID, bootstrap) and bandwidths.
 *
 *  Literal port of the former C++ implementation: same loop and accumulation order and the same
 *  dense kernels (matvec/matmul, LU). Sorting uses a stable merge sort (insertion sort below 17
 *  elements, as libstdc++'s std::sort does for small ranges), so std::sort ties among more than
 *  16 elements may be ordered differently from the former code; distinct keys sort identically.
 */

#include <datamunge/stats/quantile_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/linalg/dense_matrix.h>
#include <datamunge/random/distributions.h>
#include <datamunge/random/random.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Element (i, j) of a strided read-only matrix view. */
#define CM(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])

/* ------------------------------------------------------------------ small helpers */

/** @brief The NO_MEMORY error. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "QuantileRegression: out of memory");
}

/** @brief The LENGTH_ERROR of oversized inputs. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "QuantileRegression: dimensions too large");
}

/** @brief Zeroed array of @p count elements of @p size bytes (never NULL for count 0 unless out
 *         of memory); NULL on overflow or failure. */
static void* alloc_array(size_t count, size_t size) {
  if (count > SIZE_MAX / size - 1) return NULL;
  return datamunge_calloc(count + 1, size);
}

/** @brief a * b into @p out, or 0 on overflow. */
static int mul_ok(size_t a, size_t b, size_t* out) {
  if (a != 0 && b > SIZE_MAX / a) return 0;
  *out = a * b;
  return 1;
}

/** @brief Euclidean norm. */
static double l2_norm(const double* values, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i) sum += values[i] * values[i];
  return sqrt(sum);
}

/** @brief The transposed view of @p x (no copy). */
static datamunge_cmat_f64 transposed(datamunge_cmat_f64 x) {
  datamunge_cmat_f64 t;
  t.data = x.data;
  t.rows = x.cols;
  t.cols = x.rows;
  t.row_stride = x.col_stride;
  t.col_stride = x.row_stride;
  return t;
}

/** @brief out = a v (a.rows values) with the dense matvec kernel. */
static datamunge_status matvec(datamunge_cmat_f64 a, const double* v, double* out) {
  return datamunge_linalg_dense_matvec_f64(a, datamunge_cvec_f64_of(v, a.cols), datamunge_vec_f64_of(out, a.rows));
}

/** @brief Whether @p st is a std::runtime_error (or subclass) status. */
static int is_runtime(datamunge_status st) {
  return st == DATAMUNGE_RUNTIME_ERROR || st == DATAMUNGE_OVERFLOW || st == DATAMUNGE_UNDERFLOW_ERROR;
}

/* ------------------------------------------------------------------ stable sorts */

/** @brief Defines a stable sort NAME(a, tmp, n) of T by LESS (tmp holds n elements): insertion
 *         sort of runs of 16 (the whole range when n <= 16), then bottom-up merging between a
 *         and tmp. A stable sort's output is unique, so ties keep their input order. */
#define DEFINE_STABLE_SORT(NAME, T, LESS)                                                         \
  static void NAME##_insertion(T* a, size_t n) {                                                \
    for (size_t i = 1; i < n; ++i) {                                                            \
      T v = a[i];                                                                               \
      size_t j = i;                                                                             \
      while (j > 0 && LESS(v, a[j - 1])) {                                                      \
        a[j] = a[j - 1];                                                                        \
        --j;                                                                                    \
      }                                                                                         \
      a[j] = v;                                                                                 \
    }                                                                                           \
  }                                                                                             \
  static void NAME(T* a, T* tmp, size_t n) {                                                    \
    for (size_t i = 0; i < n; i += 16) NAME##_insertion(a + i, n - i < 16 ? n - i : 16);        \
    T* src = a;                                                                                 \
    T* dst = tmp;                                                                               \
    for (size_t width = 16; width < n; width *= 2) {                                            \
      for (size_t lo = 0; lo < n; lo += 2 * width) {                                            \
        const size_t mid = n - lo < width ? n : lo + width;                                     \
        const size_t hi = n - lo < 2 * width ? n : lo + 2 * width;                              \
        size_t i = lo, j = mid, k = lo;                                                         \
        while (i < mid && j < hi) dst[k++] = LESS(src[j], src[i]) ? src[j++] : src[i++];        \
        while (i < mid) dst[k++] = src[i++];                                                    \
        while (j < hi) dst[k++] = src[j++];                                                     \
      }                                                                                         \
      T* swap = src;                                                                            \
      src = dst;                                                                                \
      dst = swap;                                                                               \
    }                                                                                           \
    if (src != a) memcpy(a, src, n * sizeof(T));                                                \
  }

/** @brief A breakpoint of the loss along a simplex edge: its step length t (where the row's
 *         residual changes sign) and its slot in the jump/row arrays. Kept to 16 bytes so the
 *         per-edge sort moves little memory. */
typedef struct Breakpoint {
  double t;    /**< Step length. */
  size_t slot; /**< Index into SimplexWork::jumps and ::rows. */
} Breakpoint;

/** @brief An index with its sort key. */
typedef struct Keyed {
  double key;   /**< Sort key. */
  size_t index; /**< Original index. */
} Keyed;

/** @brief A (value, weight) pair. */
typedef struct ValueWeight {
  double value;  /**< Value (the key). */
  double weight; /**< Weight. */
} ValueWeight;

#define BREAKPOINT_LESS(l, r) ((l).t < (r).t)
#define KEYED_LESS(l, r) ((l).key < (r).key)
#define VALUE_LESS(l, r) ((l).value < (r).value)
#define DOUBLE_LESS(l, r) ((l) < (r))

DEFINE_STABLE_SORT(merge_sort_breakpoints, Breakpoint, BREAKPOINT_LESS)

/** @brief Digits of the breakpoint radix sort: 6 passes over 11, 11, 11, 11, 11 and 9 bits. */
enum { RADIX_BITS = 11, RADIX_SIZE = 1 << RADIX_BITS, RADIX_PASSES = 6, RADIX_MIN = 1024 };

/** @brief Order-preserving unsigned key of a non-NaN double; -0.0 maps to the key of +0.0 so
 *         that the two compare equal, as with operator<. */
static uint64_t radix_key(double t) {
  const double canonical = t + 0.0; /* -0.0 + 0.0 is +0.0 */
  uint64_t u;
  memcpy(&u, &canonical, sizeof u);
  return u ^ ((uint64_t)(-(int64_t)(u >> 63)) | UINT64_C(0x8000000000000000));
}

/** @brief Stable sort of breakpoints by t (tmp holds n elements; counts RADIX_PASSES *
 *         RADIX_SIZE values). Below RADIX_MIN elements a merge sort, above an LSD radix sort;
 *         both give the unique stable order for non-NaN keys. */
static void sort_breakpoints(Breakpoint* a, Breakpoint* tmp, size_t* counts, size_t n) {
  if (n < RADIX_MIN) {
    merge_sort_breakpoints(a, tmp, n);
    return;
  }
  memset(counts, 0, sizeof(size_t) * RADIX_PASSES * RADIX_SIZE);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t key = radix_key(a[i].t);
    for (int d = 0; d < RADIX_PASSES; ++d) ++counts[d * RADIX_SIZE + ((key >> (d * RADIX_BITS)) & (RADIX_SIZE - 1))];
  }
  Breakpoint* src = a;
  Breakpoint* dst = tmp;
  for (int d = 0; d < RADIX_PASSES; ++d) {
    size_t* c = counts + d * RADIX_SIZE;
    const size_t first = (radix_key(src[0].t) >> (d * RADIX_BITS)) & (RADIX_SIZE - 1);
    if (c[first] == n) continue; /* every key shares this digit */
    size_t sum = 0;
    for (size_t b = 0; b < RADIX_SIZE; ++b) {
      const size_t v = c[b];
      c[b] = sum;
      sum += v;
    }
    for (size_t i = 0; i < n; ++i) dst[c[(radix_key(src[i].t) >> (d * RADIX_BITS)) & (RADIX_SIZE - 1)]++] = src[i];
    Breakpoint* swap = src;
    src = dst;
    dst = swap;
  }
  if (src != a) memcpy(a, src, n * sizeof(Breakpoint));
}
DEFINE_STABLE_SORT(sort_keyed, Keyed, KEYED_LESS)
DEFINE_STABLE_SORT(sort_value_weight, ValueWeight, VALUE_LESS)
DEFINE_STABLE_SORT(sort_doubles, double, DOUBLE_LESS)

/** @brief Ascending insertion sort of distinct indices. */
static void sort_indices(size_t* a, size_t n) {
  for (size_t i = 1; i < n; ++i) {
    const size_t v = a[i];
    size_t j = i;
    while (j > 0 && v < a[j - 1]) {
      a[j] = a[j - 1];
      --j;
    }
    a[j] = v;
  }
}

/* ------------------------------------------------------------------ public scalars */

double datamunge_stats_check_loss(double residual, double tau) {
  return residual >= 0.0 ? tau * residual : (tau - 1.0) * residual;
}

datamunge_status datamunge_stats_hall_sheather_bandwidth(double tau, size_t n, double alpha, double* out) {
  if (!(tau > 0.0 && tau < 1.0) || n == 0 || !(alpha > 0.0 && alpha < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "hall_sheather_bandwidth: need 0 < tau < 1, n > 0, 0 < alpha < 1");
  double x0 = 0.0, f0 = 0.0, z = 0.0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(tau, 0.0, 1.0, &x0));
  DATAMUNGE_TRY(datamunge_random_normal_pdf(x0, 0.0, 1.0, &f0));
  DATAMUNGE_TRY(datamunge_random_normal_quantile(1.0 - alpha / 2.0, 0.0, 1.0, &z));
  *out = pow((double)n, -1.0 / 3.0) * pow(z, 2.0 / 3.0) * cbrt(1.5 * f0 * f0 / (2.0 * x0 * x0 + 1.0));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_bofinger_bandwidth(double tau, size_t n, double* out) {
  if (!(tau > 0.0 && tau < 1.0) || n == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bofinger_bandwidth: need 0 < tau < 1 and n > 0");
  double x0 = 0.0, f0 = 0.0;
  DATAMUNGE_TRY(datamunge_random_normal_quantile(tau, 0.0, 1.0, &x0));
  DATAMUNGE_TRY(datamunge_random_normal_pdf(x0, 0.0, 1.0, &f0));
  *out = pow((double)n, -0.2) * pow(4.5 * pow(f0, 4.0) / pow(2.0 * x0 * x0 + 1.0, 2.0), 0.2);
  return DATAMUNGE_OK;
}

datamunge_stats_QuantileRegressionOptions datamunge_stats_QuantileRegressionOptions_default(void) {
  datamunge_stats_QuantileRegressionOptions o;
  o.quantile = 0.5;
  o.rho = 1.0;
  o.max_iterations = 10000;
  o.absolute_tolerance = 1e-6;
  o.relative_tolerance = 1e-5;
  o.adaptive_rho = 0;
  o.method = DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX;
  return o;
}

datamunge_status datamunge_stats_QuantileRegressionOptions_validate(const datamunge_stats_QuantileRegressionOptions* o) {
  if (!(o->quantile > 0.0 && o->quantile < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: quantile must be strictly between 0 and 1");
  if (!(o->rho > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: rho must be strictly positive");
  if (o->max_iterations == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: max_iterations must be positive");
  if (!(o->absolute_tolerance > 0.0) || !(o->relative_tolerance > 0.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: tolerances must be strictly positive");
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ solvers */

/** @brief What either solver returns (caller-provided arrays: beta p, dual n, basis n). */
typedef struct Solution {
  double* beta;       /**< Coefficients. */
  double* dual;       /**< Dual solution. */
  size_t* basis;      /**< Interpolated rows, ascending. */
  size_t basis_size;  /**< Their number. */
  size_t iterations;  /**< Iterations or pivots. */
  int converged;      /**< Stopping rule met. */
  double primal_norm; /**< ADMM primal residual norm. */
  double dual_norm;   /**< ADMM dual residual norm. */
} Solution;

/** @brief The rank-deficiency error shared by the solvers. */
static datamunge_status rank_deficient(void) {
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "QuantileRegression: design matrix is rank-deficient");
}

/** @brief Thin QR by modified Gram-Schmidt with one reorthogonalisation pass: q (p rows of n,
 *         the columns of Q) and r (p x p, upper). @p v is n scratch values. */
static datamunge_status thin_qr(datamunge_cmat_f64 x, double* q, double* r, double* v) {
  const size_t n = x.rows, p = x.cols;
  for (size_t i = 0; i < p * p; ++i) r[i] = 0.0;
  for (size_t j = 0; j < p; ++j) {
    for (size_t i = 0; i < n; ++i) v[i] = CM(x, i, j);
    const double size = l2_norm(v, n);
    for (int pass = 0; pass < 2; ++pass)
      for (size_t k = 0; k < j; ++k) {
        const double* qk = q + k * n;
        double dot = 0.0;
        for (size_t i = 0; i < n; ++i) dot += qk[i] * v[i];
        for (size_t i = 0; i < n; ++i) v[i] -= dot * qk[i];
        r[k * p + j] += dot;
      }
    const double rest = l2_norm(v, n);
    if (!(rest > 1e-10 * size)) return rank_deficient();
    r[j * p + j] = rest;
    double* qj = q + j * n;
    for (size_t i = 0; i < n; ++i) qj[i] = v[i] / rest;
  }
  return DATAMUNGE_OK;
}

/** @brief Least squares through the thin QR: R c = Q^T b. */
static void thin_qr_solve(const double* q, const double* r, size_t n, size_t p, const double* b, double* c) {
  for (size_t k = 0; k < p; ++k) {
    c[k] = 0.0;
    for (size_t i = 0; i < n; ++i) c[k] += q[k * n + i] * b[i];
  }
  for (size_t k = p; k-- > 0;) {
    for (size_t j = k + 1; j < p; ++j) c[k] -= r[k * p + j] * c[j];
    c[k] /= r[k * p + k];
  }
}

/** @brief Scaled ADMM for y - X beta - r = 0: a QR least-squares step, an asymmetric soft
 *         threshold, a dual step. */
static datamunge_status admm_fit(datamunge_cmat_f64 x, const double* y, const double* w, double tau,
                                 const datamunge_stats_QuantileRegressionOptions* options, Solution* out) {
  const size_t n = x.rows, p = x.cols;
  size_t np = 0;
  if (!mul_ok(n, p, &np) || np > SIZE_MAX / 2 || n > SIZE_MAX / 16) return too_large();
  double* q = (double*)alloc_array(np, sizeof(double));
  double* rmat = (double*)alloc_array(p * p, sizeof(double));
  double* work = (double*)alloc_array(8 * n + p, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (q == NULL || rmat == NULL || work == NULL) {
    st = no_memory();
    goto done;
  }
  double* r = work;
  double* previous_r = r + n;
  double* u = previous_r + n;
  double* rhs = u + n;
  double* xb = rhs + n;
  double* primal = xb + n;
  double* dual_argument = primal + n;
  double* v = dual_argument + n;
  double* xt_product = v + n;
  const datamunge_cmat_f64 xt = transposed(x);

  st = thin_qr(x, q, rmat, v);
  if (st != DATAMUNGE_OK) goto done;
  thin_qr_solve(q, rmat, n, p, y, out->beta); /* OLS is an effective warm start. */
  double rho = options->rho;
  out->iterations = 0;
  out->converged = 0;
  out->primal_norm = 0.0;
  out->dual_norm = 0.0;

  for (size_t iteration = 1; iteration <= options->max_iterations; ++iteration) {
    for (size_t i = 0; i < n; ++i) rhs[i] = y[i] - r[i] + u[i];
    thin_qr_solve(q, rmat, n, p, rhs, out->beta);
    if ((st = matvec(x, out->beta, xb)) != DATAMUNGE_OK) goto done;
    memcpy(previous_r, r, n * sizeof(double));

    for (size_t i = 0; i < n; ++i) {
      const double value = y[i] - xb[i] + u[i];
      const double upper_threshold = w[i] * tau / rho;
      const double lower_threshold = w[i] * (1.0 - tau) / rho;
      if (value > upper_threshold)
        r[i] = value - upper_threshold;
      else if (value < -lower_threshold)
        r[i] = value + lower_threshold;
      else
        r[i] = 0.0;
      primal[i] = y[i] - xb[i] - r[i];
      u[i] += primal[i];
      dual_argument[i] = r[i] - previous_r[i];
    }

    out->primal_norm = l2_norm(primal, n);
    if ((st = matvec(xt, dual_argument, xt_product)) != DATAMUNGE_OK) goto done;
    out->dual_norm = rho * l2_norm(xt_product, p);
    double primal_scale = l2_norm(y, n);
    const double xb_norm = l2_norm(xb, n), r_norm = l2_norm(r, n);
    if (primal_scale < xb_norm) primal_scale = xb_norm;
    if (primal_scale < r_norm) primal_scale = r_norm;
    const double primal_tolerance =
        sqrt((double)n) * options->absolute_tolerance + options->relative_tolerance * primal_scale;
    if ((st = matvec(xt, u, xt_product)) != DATAMUNGE_OK) goto done;
    const double dual_tolerance =
        sqrt((double)p) * options->absolute_tolerance + options->relative_tolerance * rho * l2_norm(xt_product, p);
    out->iterations = iteration;
    if (out->primal_norm <= primal_tolerance && out->dual_norm <= dual_tolerance) {
      out->converged = 1;
      break;
    }
    /* Residual balancing changes only the augmented-Lagrangian penalty, not the optimum.
     * Rescale the scaled dual variable so the unscaled multiplier rho * u is unchanged. */
    if (options->adaptive_rho && iteration % 10 == 0) {
      const double balance = 10.0;
      if (out->primal_norm > balance * out->dual_norm && rho < 1e8) {
        rho *= 2.0;
        for (size_t i = 0; i < n; ++i) u[i] *= 0.5;
      } else if (out->dual_norm > balance * out->primal_norm && rho > 1e-8) {
        rho *= 0.5;
        for (size_t i = 0; i < n; ++i) u[i] *= 2.0;
      }
    }
  }
  out->basis_size = 0;
  for (size_t i = 0; i < n; ++i) {
    out->dual[i] = rho * u[i] / w[i];
    if (r[i] == 0.0) out->basis[out->basis_size++] = i;
  }

done:
  datamunge_free(q);
  datamunge_free(rmat);
  datamunge_free(work);
  return st;
}

/** @brief Scratch of the simplex solver. */
typedef struct SimplexWork {
  double* y;              /**< n perturbed responses. */
  double* r;              /**< n residuals. */
  double* fit;            /**< n fitted values. */
  double* xh;             /**< p x p basis rows (LU in place). */
  double* yh;             /**< p. */
  double* basis_inverse;  /**< p x p. */
  double* gram;           /**< p x p. */
  double* moment;         /**< p. */
  double* g;              /**< p. */
  double* v;              /**< p. */
  double* qrows;          /**< p x p accepted orthonormal rows. */
  size_t* piv;            /**< p. */
  size_t* h;              /**< p basis rows. */
  char* in_basis;         /**< n flags. */
  Breakpoint* points;     /**< n. */
  Breakpoint* point_tmp;  /**< n. */
  double* jumps;          /**< n slope increases, by slot. */
  size_t* radix_counts;   /**< RADIX_PASSES * RADIX_SIZE digit counts. */
  size_t* rows;           /**< n rows, by slot. */
  double* before;         /**< n slopes. */
  Keyed* order;           /**< n. */
  Keyed* order_tmp;       /**< n. */
} SimplexWork;

/** @brief Picks p linearly independent rows, preferring the smallest absolute OLS residual (by
 *         the normal equations), by incremental Gram-Schmidt; writes them to ws->h. */
static datamunge_status starting_basis(datamunge_cmat_f64 x, const double* y, SimplexWork* ws) {
  const size_t n = x.rows, p = x.cols;
  double* gram = ws->gram;
  double* moment = ws->moment;
  for (size_t i = 0; i < p * p; ++i) gram[i] = 0.0;
  for (size_t a = 0; a < p; ++a) moment[a] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < p; ++a) {
      moment[a] += CM(x, i, a) * y[i];
      for (size_t b = 0; b < p; ++b) gram[a * p + b] += CM(x, i, a) * CM(x, i, b);
    }
  int singular = 0;
  DATAMUNGE_TRY(datamunge_linalg_lu_f64(datamunge_mat_f64_of(gram, p, p), ws->piv, &singular));
  if (singular) return rank_deficient();
  DATAMUNGE_TRY(datamunge_linalg_LUDecomposition_solve_f64(datamunge_cmat_f64_of(gram, p, p), ws->piv, 0,
                                                           datamunge_cvec_f64_of(moment, p),
                                                           datamunge_vec_f64_of(ws->yh, p)));
  DATAMUNGE_TRY(matvec(x, ws->yh, ws->fit));
  for (size_t i = 0; i < n; ++i) {
    ws->order[i].key = fabs(y[i] - ws->fit[i]);
    ws->order[i].index = i;
  }
  sort_keyed(ws->order, ws->order_tmp, n);
  size_t accepted = 0;
  for (size_t o = 0; o < n; ++o) {
    const size_t i = ws->order[o].index;
    double* v = ws->v;
    for (size_t k = 0; k < p; ++k) v[k] = CM(x, i, k);
    const double size = l2_norm(v, p);
    for (int pass = 0; pass < 2; ++pass)
      for (size_t e = 0; e < accepted; ++e) {
        const double* row = ws->qrows + e * p;
        double dot = 0.0;
        for (size_t k = 0; k < p; ++k) dot += v[k] * row[k];
        for (size_t k = 0; k < p; ++k) v[k] -= dot * row[k];
      }
    const double rest = l2_norm(v, p);
    if (!(rest > 1e-8 * size)) continue;
    double* row = ws->qrows + accepted * p;
    for (size_t k = 0; k < p; ++k) row[k] = v[k] / rest;
    ws->h[accepted++] = i;
    if (accepted == p) break;
  }
  if (accepted < p) return rank_deficient();
  return DATAMUNGE_OK;
}

/** @brief Allocates the simplex scratch for an n x p problem. */
static datamunge_status simplex_work_init(SimplexWork* ws, size_t n, size_t p) {
  size_t pp = 0;
  memset(ws, 0, sizeof *ws);
  if (!mul_ok(p, p, &pp) || n > SIZE_MAX / 8) return too_large();
  ws->y = (double*)alloc_array(n, sizeof(double));
  ws->r = (double*)alloc_array(n, sizeof(double));
  ws->fit = (double*)alloc_array(n, sizeof(double));
  ws->xh = (double*)alloc_array(pp, sizeof(double));
  ws->yh = (double*)alloc_array(p, sizeof(double));
  ws->basis_inverse = (double*)alloc_array(pp, sizeof(double));
  ws->gram = (double*)alloc_array(pp, sizeof(double));
  ws->moment = (double*)alloc_array(p, sizeof(double));
  ws->g = (double*)alloc_array(p, sizeof(double));
  ws->v = (double*)alloc_array(p, sizeof(double));
  ws->qrows = (double*)alloc_array(pp, sizeof(double));
  ws->piv = (size_t*)alloc_array(p, sizeof(size_t));
  ws->h = (size_t*)alloc_array(p, sizeof(size_t));
  ws->in_basis = (char*)alloc_array(n, 1);
  ws->points = (Breakpoint*)alloc_array(n, sizeof(Breakpoint));
  ws->point_tmp = (Breakpoint*)alloc_array(n, sizeof(Breakpoint));
  ws->jumps = (double*)alloc_array(n, sizeof(double));
  ws->radix_counts = (size_t*)alloc_array(n < RADIX_MIN ? 0 : (size_t)RADIX_PASSES * RADIX_SIZE, sizeof(size_t));
  ws->rows = (size_t*)alloc_array(n, sizeof(size_t));
  ws->before = (double*)alloc_array(n, sizeof(double));
  ws->order = (Keyed*)alloc_array(n, sizeof(Keyed));
  ws->order_tmp = (Keyed*)alloc_array(n, sizeof(Keyed));
  if (!ws->y || !ws->r || !ws->fit || !ws->xh || !ws->yh || !ws->basis_inverse || !ws->gram || !ws->moment ||
      !ws->g || !ws->v || !ws->qrows || !ws->piv || !ws->h || !ws->in_basis || !ws->points || !ws->point_tmp || !ws->jumps || !ws->radix_counts || !ws->rows ||
      !ws->before || !ws->order || !ws->order_tmp)
    return no_memory();
  return DATAMUNGE_OK;
}

/** @brief Releases the simplex scratch. */
static void simplex_work_free(SimplexWork* ws) {
  void* blocks[] = {ws->y,  ws->r,     ws->fit,      ws->xh,   ws->yh,     ws->basis_inverse, ws->gram,
                    ws->moment, ws->g, ws->v,        ws->qrows, ws->piv,   ws->h,             ws->in_basis,
                    ws->points, ws->point_tmp, ws->jumps, ws->radix_counts, ws->rows, ws->before, ws->order, ws->order_tmp};
  for (size_t i = 0; i < sizeof blocks / sizeof blocks[0]; ++i) datamunge_free(blocks[i]);
  memset(ws, 0, sizeof *ws);
}

/** @brief Copies the basis rows of x into ws->xh and their (given) responses into ws->yh. */
static void gather_basis(datamunge_cmat_f64 x, const double* y, SimplexWork* ws) {
  const size_t p = x.cols;
  for (size_t k = 0; k < p; ++k) {
    for (size_t c = 0; c < p; ++c) ws->xh[k * p + c] = CM(x, ws->h[k], c);
    ws->yh[k] = y[ws->h[k]];
  }
}

/** @brief Exact vertex descent on the quantile-regression linear program (see the C++ docs). */
static datamunge_status simplex_body(datamunge_cmat_f64 x, const double* original_y, const double* w, double tau,
                                     size_t max_iterations, SimplexWork* ws, Solution* out) {
  const size_t n = x.rows, p = x.cols;
  const datamunge_cmat_f64 xh_view = datamunge_cmat_f64_of(ws->xh, p, p);
  const datamunge_cmat_f64 binv_view = datamunge_cmat_f64_of(ws->basis_inverse, p, p);
  out->iterations = 0;
  out->converged = 0;
  out->primal_norm = 0.0;
  out->dual_norm = 0.0;
  /* Ties make vertices degenerate; a tiny fixed perturbation of y removes them, and the optimal
   * basis of the perturbed problem is checked against the original data below. */
  double scale = 1.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = fabs(original_y[i]);
    if (scale < a) scale = a;
  }
  double* y = ws->y;
  {
    datamunge_random_SplitMix64 jitter;
    datamunge_random_SplitMix64_seed(&jitter, 0x9e3779b97f4a7c15ULL);
    for (size_t i = 0; i < n; ++i)
      y[i] = original_y[i] +
             1e-9 * scale * ((double)(datamunge_random_SplitMix64_next(&jitter) >> 11) * 0x1.0p-53 - 0.5);
  }
  DATAMUNGE_TRY(starting_basis(x, y, ws));
  size_t* h = ws->h;
  double* r = ws->r;
  int stalled = 0;
  for (;;) {
    gather_basis(x, y, ws);
    int singular = 0;
    DATAMUNGE_TRY(datamunge_linalg_lu_f64(datamunge_mat_f64_of(ws->xh, p, p), ws->piv, &singular));
    if (singular) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "QuantileRegression: singular simplex basis");
    DATAMUNGE_TRY(datamunge_linalg_LUDecomposition_solve_f64(xh_view, ws->piv, 0, datamunge_cvec_f64_of(ws->yh, p),
                                                             datamunge_vec_f64_of(out->beta, p)));
    DATAMUNGE_TRY(datamunge_linalg_LUDecomposition_inverse_f64(xh_view, ws->piv, 0,
                                                               datamunge_mat_f64_of(ws->basis_inverse, p, p)));
    memset(ws->in_basis, 0, n);
    for (size_t k = 0; k < p; ++k) ws->in_basis[h[k]] = 1;
    DATAMUNGE_TRY(matvec(x, out->beta, ws->fit));
    double f0 = 0.0;
    for (size_t i = 0; i < n; ++i) {
      r[i] = ws->in_basis[i] ? 0.0 : y[i] - ws->fit[i];
      f0 += w[i] * datamunge_stats_check_loss(r[i], tau);
    }
    if (stalled || out->iterations >= max_iterations) break;

    double best_decrease = 0.0;
    size_t best_j = p, best_row = n;
    for (size_t j = 0; j < p; ++j) {
      double norm_d = 0.0;
      for (size_t c = 0; c < p; ++c) norm_d += CM(binv_view, c, j) * CM(binv_view, c, j);
      norm_d = sqrt(norm_d);
      size_t count = 0;
      double slope = 0.0;
      for (size_t i = 0; i < n; ++i) {
        if (ws->in_basis[i] && i != h[j]) continue;
        double value = 0.0, size = 0.0;
        for (size_t c = 0; c < p; ++c) {
          value += CM(x, i, c) * CM(binv_view, c, j);
          size += CM(x, i, c) * CM(x, i, c);
        }
        if (i == h[j]) value = 1.0;
        if (fabs(value) <= 1e-13 * sqrt(size) * norm_d) value = 0.0;
        if (value == 0.0) continue;
        const double jump = w[i] * fabs(value);
        slope -= jump * (value > 0.0 ? tau : 1.0 - tau);
        ws->points[count].t = r[i] / value;
        ws->points[count].slot = count;
        ws->jumps[count] = jump;
        ws->rows[count] = i;
        ++count;
      }
      const Breakpoint* points = ws->points;
      const double* jumps = ws->jumps;
      sort_breakpoints(ws->points, ws->point_tmp, ws->radix_counts, count);
      /* Walk the slope up from its value at -infinity; the minimiser is the breakpoint where it
       * turns non-negative. The loss change is the integral of the slope from 0 to there. */
      double* before = ws->before;
      size_t k = 0;
      for (; k < count; ++k) {
        before[k] = slope;
        slope += jumps[points[k].slot];
        if (slope >= 0.0) break;
      }
      if (k == count) k = count - 1;
      const Breakpoint stop = points[k];
      const size_t stop_row = ws->rows[stop.slot];
      if (stop_row == h[j] || stop.t == 0.0) continue;
      double change = 0.0;
      if (stop.t > 0.0) {
        for (size_t m = 0; m <= k; ++m)
          if (points[m].t > 0.0) {
            double lo = 0.0;
            if (m > 0) lo = points[m - 1].t < 0.0 ? 0.0 : points[m - 1].t;
            change += before[m] * (points[m].t - lo);
          }
      } else {
        /* Slopes after breakpoints k, k+1, ... up to 0: recompute forward from before[k]. */
        double after = before[k] + jumps[points[k].slot];
        for (size_t m = k; m < count && points[m].t < 0.0; ++m) {
          if (m > k) after += jumps[points[m].slot];
          double hi = 0.0;
          if (m + 1 < count) hi = 0.0 < points[m + 1].t ? 0.0 : points[m + 1].t;
          change -= after * (hi - points[m].t);
        }
      }
      const double decrease = -change;
      if (decrease > best_decrease) {
        best_decrease = decrease;
        best_j = j;
        best_row = stop_row;
      }
    }
    if (best_j == p || !(best_decrease > 1e-15 * (1.0 < f0 ? f0 : 1.0))) {
      stalled = 1;
      continue; /* exits at the top of the loop */
    }
    h[best_j] = best_row;
    ++out->iterations;
  }

  /* Dual: a_i = tau above the (perturbed) fit and tau - 1 below; the basis values solve
   * X_h^T (w_h a_h) = g := -sum_{i not in h} w_i a_i x_i. */
  double* g = ws->g;
  for (size_t c = 0; c < p; ++c) g[c] = 0.0;
  for (size_t i = 0; i < n; ++i) {
    out->dual[i] = 0.0;
    if (ws->in_basis[i]) continue;
    out->dual[i] = r[i] > 0.0 ? tau : tau - 1.0;
    for (size_t c = 0; c < p; ++c) g[c] -= w[i] * out->dual[i] * CM(x, i, c);
  }
  /* (X_h^T)^{-1} = (X_h^{-1})^T. */
  int in_box = 1;
  for (size_t k = 0; k < p; ++k) {
    double value = 0.0;
    for (size_t c = 0; c < p; ++c) value += CM(binv_view, c, k) * g[c];
    value /= w[h[k]];
    out->dual[h[k]] = value;
    in_box = in_box && value >= tau - 1.0 - 1e-9 && value <= tau + 1e-9;
  }
  gather_basis(x, original_y, ws);
  int singular = 0;
  DATAMUNGE_TRY(datamunge_linalg_lu_f64(datamunge_mat_f64_of(ws->xh, p, p), ws->piv, &singular));
  DATAMUNGE_TRY(datamunge_linalg_LUDecomposition_solve_f64(xh_view, ws->piv, singular,
                                                           datamunge_cvec_f64_of(ws->yh, p),
                                                           datamunge_vec_f64_of(out->beta, p)));
  DATAMUNGE_TRY(matvec(x, out->beta, ws->fit));
  for (size_t i = 0; i < n && in_box; ++i) {
    if (ws->in_basis[i]) continue;
    const double residual = original_y[i] - ws->fit[i];
    if (fabs(residual) <= 1e-8 * scale) continue;
    in_box = (residual > 0.0) == (out->dual[i] == tau);
  }
  out->converged = stalled && in_box;
  memcpy(out->basis, h, p * sizeof(size_t));
  out->basis_size = p;
  sort_indices(out->basis, p);
  return DATAMUNGE_OK;
}

/** @brief The simplex solver with its own scratch. */
static datamunge_status simplex_fit(datamunge_cmat_f64 x, const double* y, const double* w, double tau,
                                   size_t max_iterations, Solution* out) {
  SimplexWork ws;
  datamunge_status st = simplex_work_init(&ws, x.rows, x.cols);
  if (st == DATAMUNGE_OK) st = simplex_body(x, y, w, tau, max_iterations, &ws, out);
  simplex_work_free(&ws);
  return st;
}

/** @brief Runs the solver the options name. */
static datamunge_status solve(datamunge_cmat_f64 x, const double* y, const double* w, double tau,
                              const datamunge_stats_QuantileRegressionOptions* options, Solution* out) {
  return options->method == DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX
             ? simplex_fit(x, y, w, tau, options->max_iterations, out)
             : admm_fit(x, y, w, tau, options, out);
}

/** @brief Allocates a Solution for an n x p problem. */
static datamunge_status solution_init(Solution* s, size_t n, size_t p) {
  memset(s, 0, sizeof *s);
  s->beta = (double*)alloc_array(p, sizeof(double));
  s->dual = (double*)alloc_array(n, sizeof(double));
  s->basis = (size_t*)alloc_array(n, sizeof(size_t));
  if (s->beta == NULL || s->dual == NULL || s->basis == NULL) return no_memory();
  return DATAMUNGE_OK;
}

/** @brief Releases a Solution. */
static void solution_free(Solution* s) {
  datamunge_free(s->beta);
  datamunge_free(s->dual);
  datamunge_free(s->basis);
  memset(s, 0, sizeof *s);
}

/** @brief The smallest value whose cumulative weight reaches tau times the total. */
static double weighted_quantile(ValueWeight* values, ValueWeight* tmp, size_t n, double tau) {
  sort_value_weight(values, tmp, n);
  double total_weight = 0.0;
  for (size_t i = 0; i < n; ++i) total_weight += values[i].weight;
  const double target = tau * total_weight;
  double cumulative = 0.0;
  for (size_t i = 0; i < n; ++i) {
    cumulative += values[i].weight;
    if (cumulative >= target) return values[i].value;
  }
  return values[n - 1].value;
}

/* ------------------------------------------------------------------ fit */

void datamunge_stats_QuantileRegressionFit_free(datamunge_stats_QuantileRegressionFit* fit) {
  if (fit == NULL) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->basis);
  memset(fit, 0, sizeof *fit);
}

/** @brief Weights or all ones into @p w (n values); validates given weights. */
static datamunge_status load_weights(const double* weights, size_t n, double* w) {
  for (size_t i = 0; i < n; ++i) {
    if (weights == NULL) {
      w[i] = 1.0;
      continue;
    }
    if (!(weights[i] > 0.0) || !isfinite(weights[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: weights must be finite and strictly positive");
    w[i] = weights[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_quantile_regression_fit(const datamunge_stats_QuantileRegressionOptions* options,
                                                         datamunge_cmat_f64 x, const double* y, const double* weights,
                                                         datamunge_stats_QuantileRegressionFit* out) {
  DATAMUNGE_TRY(datamunge_stats_QuantileRegressionOptions_validate(options));
  const size_t n = x.rows, p = x.cols;
  if (n == 0 || p == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression: the resolved design matrix is empty");
  if (n < p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "QuantileRegression: require at least as many observations as coefficients");
  if (n > SIZE_MAX / 8 - p) return too_large();
  const double tau = options->quantile;

  datamunge_stats_QuantileRegressionFit fit;
  memset(&fit, 0, sizeof fit);
  Solution sol;
  datamunge_status st = solution_init(&sol, n, p);
  double* block = (double*)alloc_array(p + 3 * n, sizeof(double));
  double* w = (double*)alloc_array(n, sizeof(double));
  ValueWeight* pairs = (ValueWeight*)alloc_array(n, sizeof(ValueWeight));
  ValueWeight* pair_tmp = (ValueWeight*)alloc_array(n, sizeof(ValueWeight));
  if (st == DATAMUNGE_OK && (block == NULL || w == NULL || pairs == NULL || pair_tmp == NULL)) st = no_memory();
  if (st == DATAMUNGE_OK) st = load_weights(weights, n, w);
  if (st == DATAMUNGE_OK) st = solve(x, y, w, tau, options, &sol);
  if (st == DATAMUNGE_OK) {
    fit.n = n;
    fit.p = p;
    fit.coefficients = block;
    fit.fitted = block + p;
    fit.residuals = fit.fitted + n;
    fit.dual = fit.residuals + n;
    memcpy(fit.coefficients, sol.beta, p * sizeof(double));
    memcpy(fit.dual, sol.dual, n * sizeof(double));
    fit.basis = sol.basis; /* ownership moves to the fit */
    sol.basis = NULL;
    fit.basis_size = sol.basis_size;
    fit.iterations = sol.iterations;
    fit.converged = sol.converged;
    fit.primal_residual_norm = sol.primal_norm;
    fit.dual_residual_norm = sol.dual_norm;
    st = matvec(x, fit.coefficients, fit.fitted);
  }
  if (st == DATAMUNGE_OK) {
    fit.objective = 0.0;
    for (size_t i = 0; i < n; ++i) {
      fit.residuals[i] = y[i] - fit.fitted[i];
      fit.objective += w[i] * datamunge_stats_check_loss(fit.residuals[i], tau);
    }
    if (options->method == DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX)
      for (size_t k = 0; k < fit.basis_size; ++k) {
        const size_t i = fit.basis[k];
        fit.residuals[i] = 0.0;
        fit.fitted[i] = y[i];
      }
    for (size_t i = 0; i < n; ++i) {
      pairs[i].value = y[i];
      pairs[i].weight = w[i];
    }
    const double null_quantile = weighted_quantile(pairs, pair_tmp, n, tau);
    double null_objective = 0.0;
    for (size_t i = 0; i < n; ++i) null_objective += w[i] * datamunge_stats_check_loss(y[i] - null_quantile, tau);
    fit.pseudo_r_squared =
        null_objective > 0.0 ? 1.0 - fit.objective / null_objective : (fit.objective == 0.0 ? 1.0 : 0.0);
  }
  solution_free(&sol);
  datamunge_free(w);
  datamunge_free(pairs);
  datamunge_free(pair_tmp);
  if (st != DATAMUNGE_OK) {
    datamunge_free(block);
    datamunge_free(fit.basis);
    return st;
  }
  *out = fit;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ inference */

void datamunge_stats_QuantileCoefficientTable_free(datamunge_stats_QuantileCoefficientTable* table) {
  if (table == NULL) return;
  datamunge_free(table->std_error);
  memset(table, 0, sizeof *table);
}

/** @brief (X^T D X)^{-1} into @p out (p x p); @p m is p x p scratch, @p piv p. */
static datamunge_status weighted_cross_inverse(datamunge_cmat_f64 x, const double* d, double* m, size_t* piv,
                                               double* out) {
  const size_t n = x.rows, p = x.cols;
  for (size_t i = 0; i < p * p; ++i) m[i] = 0.0;
  for (size_t i = 0; i < n; ++i)
    for (size_t a = 0; a < p; ++a)
      for (size_t b = 0; b < p; ++b) m[a * p + b] += d[i] * CM(x, i, a) * CM(x, i, b);
  int singular = 0;
  DATAMUNGE_TRY(datamunge_linalg_lu_f64(datamunge_mat_f64_of(m, p, p), piv, &singular));
  if (singular) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "QuantileRegression: singular information matrix");
  return datamunge_linalg_LUDecomposition_inverse_f64(datamunge_cmat_f64_of(m, p, p), piv, 0,
                                                      datamunge_mat_f64_of(out, p, p));
}

/** @brief Pairs-bootstrap variances. */
static datamunge_status bootstrap_variance(const datamunge_stats_QuantileRegressionOptions* options,
                                           datamunge_cmat_f64 x, const double* y, const double* w, size_t replications,
                                           uint64_t seed, double* variance) {
  const size_t n = x.rows, p = x.cols;
  const double tau = options->quantile;
  size_t np = 0, rp = 0;
  if (!mul_ok(n, p, &np) || !mul_ok(replications, p, &rp) || replications > SIZE_MAX / 20) return too_large();
  double* xb = (double*)alloc_array(np, sizeof(double));
  double* yb = (double*)alloc_array(n, sizeof(double));
  double* wb = (double*)alloc_array(n, sizeof(double));
  double* draws = (double*)alloc_array(rp, sizeof(double));
  Solution sol;
  datamunge_status st = solution_init(&sol, n, p);
  if (st == DATAMUNGE_OK && (xb == NULL || yb == NULL || wb == NULL || draws == NULL)) st = no_memory();
  datamunge_random_SplitMix64 rng;
  datamunge_random_SplitMix64_seed(&rng, seed);
  size_t count = 0, attempts = 0;
  const datamunge_cmat_f64 xbv = datamunge_cmat_f64_of(xb, n, p);
  while (st == DATAMUNGE_OK && count < replications) {
    if (++attempts > 20 * replications) {
      st = datamunge_error(DATAMUNGE_RUNTIME_ERROR,
                           "QuantileRegression::coefficient_table: too many rank-deficient resamples");
      break;
    }
    for (size_t i = 0; i < n; ++i) {
      const size_t row = (size_t)(datamunge_random_SplitMix64_next(&rng) % n);
      for (size_t c = 0; c < p; ++c) xb[i * p + c] = CM(x, row, c);
      yb[i] = y[row];
      wb[i] = w[row];
    }
    const datamunge_status fit_status = solve(xbv, yb, wb, tau, options, &sol);
    if (fit_status == DATAMUNGE_OK) {
      memcpy(draws + count * p, sol.beta, p * sizeof(double));
      ++count;
    } else if (!is_runtime(fit_status)) {
      st = fit_status;
    } /* else: a rank-deficient resample */
  }
  if (st == DATAMUNGE_OK)
    for (size_t j = 0; j < p; ++j) {
      double mean = 0.0;
      for (size_t d = 0; d < count; ++d) mean += draws[d * p + j] / (double)count;
      for (size_t d = 0; d < count; ++d) variance[j] += (draws[d * p + j] - mean) * (draws[d * p + j] - mean);
      variance[j] /= (double)(count - 1);
    }
  solution_free(&sol);
  datamunge_free(xb);
  datamunge_free(yb);
  datamunge_free(wb);
  datamunge_free(draws);
  return st;
}

/** @brief IID sparsity variances (quantreg's recipe). */
static datamunge_status iid_variance(datamunge_cmat_f64 x, const double* y, const double* w, const double* residuals,
                                     double tau, double h, double* variance) {
  const size_t n = x.rows, p = x.cols;
  /* The ceil(n h) residuals nearest zero (skipping exact zeros), sorted, regressed by median
   * regression on rank / (n - p); the slope is the sparsity. */
  double scale = 1.0;
  for (size_t i = 0; i < n; ++i) {
    const double a = 1.0 + fabs(y[i]);
    if (scale < a) scale = a;
  }
  size_t zeros = 0;
  for (size_t i = 0; i < n; ++i) zeros += fabs(residuals[i]) <= 1e-8 * scale;
  const size_t ceiling = (size_t)ceil((double)n * h);
  const size_t m = p + 1 < ceiling ? ceiling : p + 1;
  if (zeros + m + 1 > n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "QuantileRegression::coefficient_table: too few rows for the IID sparsity");
  const size_t count = m + 1;
  Keyed* order = (Keyed*)alloc_array(n, sizeof(Keyed));
  Keyed* order_tmp = (Keyed*)alloc_array(n, sizeof(Keyed));
  double* ordered = (double*)alloc_array(count, sizeof(double));
  double* ordered_tmp = (double*)alloc_array(count, sizeof(double));
  double* xs = (double*)alloc_array(2 * count, sizeof(double));
  double* ones = (double*)alloc_array(count, sizeof(double));
  double* m_scratch = (double*)alloc_array(p * p, sizeof(double));
  double* inverse = (double*)alloc_array(p * p, sizeof(double));
  size_t* piv = (size_t*)alloc_array(p, sizeof(size_t));
  Solution sol;
  datamunge_status st = solution_init(&sol, count, 2);
  if (st == DATAMUNGE_OK && (!order || !order_tmp || !ordered || !ordered_tmp || !xs || !ones || !m_scratch ||
                             !inverse || !piv))
    st = no_memory();
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i) {
      order[i].key = fabs(residuals[i]);
      order[i].index = i;
    }
    sort_keyed(order, order_tmp, n);
    for (size_t k = zeros; k <= zeros + m; ++k) ordered[k - zeros] = residuals[order[k].index];
    sort_doubles(ordered, ordered_tmp, count);
    for (size_t k = 0; k < count; ++k) {
      xs[2 * k] = 1.0;
      xs[2 * k + 1] = (double)(zeros + k + 1) / (double)(n - p);
      ones[k] = 1.0;
    }
    st = simplex_fit(datamunge_cmat_f64_of(xs, count, 2), ordered, ones, 0.5, 10000, &sol);
  }
  if (st == DATAMUNGE_OK) {
    const double sparsity = sol.beta[1];
    st = weighted_cross_inverse(x, w, m_scratch, piv, inverse);
    if (st == DATAMUNGE_OK)
      for (size_t j = 0; j < p; ++j) variance[j] = tau * (1.0 - tau) * sparsity * sparsity * inverse[j * p + j];
  }
  solution_free(&sol);
  void* blocks[] = {order, order_tmp, ordered, ordered_tmp, xs, ones, m_scratch, inverse, piv};
  for (size_t i = 0; i < sizeof blocks / sizeof blocks[0]; ++i) datamunge_free(blocks[i]);
  return st;
}

/** @brief Hendricks-Koenker (NID) sandwich variances. */
static datamunge_status nid_variance(const datamunge_stats_QuantileRegressionOptions* options, datamunge_cmat_f64 x,
                                     const double* y, const double* w, double h, double* variance) {
  const size_t n = x.rows, p = x.cols;
  const double tau = options->quantile;
  datamunge_stats_QuantileRegressionOptions low = *options, high = *options;
  low.quantile = tau - h;
  high.quantile = tau + h;
  Solution lo_sol, hi_sol;
  datamunge_status st = solution_init(&lo_sol, n, p);
  if (st == DATAMUNGE_OK) st = solution_init(&hi_sol, n, p);
  else memset(&hi_sol, 0, sizeof hi_sol);
  double* diff = (double*)alloc_array(p, sizeof(double));
  double* dyhat = (double*)alloc_array(n, sizeof(double));
  double* fw = (double*)alloc_array(n, sizeof(double));
  double* m_scratch = (double*)alloc_array(p * p, sizeof(double));
  double* hinv = (double*)alloc_array(p * p, sizeof(double));
  double* j_matrix = (double*)alloc_array(p * p, sizeof(double));
  double* product = (double*)alloc_array(p * p, sizeof(double));
  double* cov = (double*)alloc_array(p * p, sizeof(double));
  size_t* piv = (size_t*)alloc_array(p, sizeof(size_t));
  if (st == DATAMUNGE_OK &&
      (!diff || !dyhat || !fw || !m_scratch || !hinv || !j_matrix || !product || !cov || !piv))
    st = no_memory();
  if (st == DATAMUNGE_OK) st = solve(x, y, w, low.quantile, &low, &lo_sol);
  if (st == DATAMUNGE_OK) st = solve(x, y, w, high.quantile, &high, &hi_sol);
  if (st == DATAMUNGE_OK) {
    for (size_t j = 0; j < p; ++j) diff[j] = hi_sol.beta[j] - lo_sol.beta[j];
    st = matvec(x, diff, dyhat);
  }
  if (st == DATAMUNGE_OK) {
    const double eps = sqrt(DBL_EPSILON);
    for (size_t i = 0; i < n; ++i) {
      const double density = 2.0 * h / (dyhat[i] - eps);
      fw[i] = (0.0 < density ? density : 0.0) * w[i];
    }
    st = weighted_cross_inverse(x, fw, m_scratch, piv, hinv);
  }
  if (st == DATAMUNGE_OK) {
    for (size_t i = 0; i < n; ++i)
      for (size_t a = 0; a < p; ++a)
        for (size_t b = 0; b < p; ++b) j_matrix[a * p + b] += w[i] * CM(x, i, a) * CM(x, i, b);
    const datamunge_cmat_f64 hv = datamunge_cmat_f64_of(hinv, p, p);
    st = datamunge_linalg_dense_matmul_f64(hv, datamunge_cmat_f64_of(j_matrix, p, p), datamunge_mat_f64_of(product, p, p));
    if (st == DATAMUNGE_OK)
      st = datamunge_linalg_dense_matmul_f64(datamunge_cmat_f64_of(product, p, p), hv, datamunge_mat_f64_of(cov, p, p));
  }
  if (st == DATAMUNGE_OK)
    for (size_t j = 0; j < p; ++j) variance[j] = tau * (1.0 - tau) * cov[j * p + j];
  solution_free(&lo_sol);
  solution_free(&hi_sol);
  void* blocks[] = {diff, dyhat, fw, m_scratch, hinv, j_matrix, product, cov, piv};
  for (size_t i = 0; i < sizeof blocks / sizeof blocks[0]; ++i) datamunge_free(blocks[i]);
  return st;
}

datamunge_status datamunge_stats_quantile_regression_coefficient_table(
    const datamunge_stats_QuantileRegressionOptions* options, datamunge_cmat_f64 x, const double* y,
    const double* weights, const double* coefficients, const double* residuals, int method, double level,
    size_t replications, uint64_t seed, datamunge_stats_QuantileCoefficientTable* out) {
  if (!(level > 0.0 && level < 1.0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "QuantileRegression::coefficient_table: level must be in (0, 1)");
  const size_t n = x.rows, p = x.cols;
  if (n <= p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "QuantileRegression::coefficient_table: need more rows than coefficients");
  if (p > SIZE_MAX / 64 || n > SIZE_MAX / 64) return too_large();
  const double tau = options->quantile;

  datamunge_stats_QuantileCoefficientTable table;
  memset(&table, 0, sizeof table);
  table.p = p;
  table.method = method;
  table.level = level;
  table.degrees_of_freedom = n - p;
  double* variance = (double*)alloc_array(p, sizeof(double));
  double* w = (double*)alloc_array(n, sizeof(double));
  double* block = (double*)alloc_array(5 * p, sizeof(double));
  datamunge_status st = DATAMUNGE_OK;
  if (variance == NULL || w == NULL || block == NULL) st = no_memory();
  if (st == DATAMUNGE_OK) st = load_weights(weights, n, w);

  if (st == DATAMUNGE_OK) {
    if (method == DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP) {
      if (replications < 2)
        st = datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                             "QuantileRegression::coefficient_table: need at least 2 replications");
      else {
        table.replications = replications;
        st = bootstrap_variance(options, x, y, w, replications, seed, variance);
      }
    } else {
      double h = 0.0;
      st = datamunge_stats_hall_sheather_bandwidth(tau, n, 0.05, &h);
      if (st == DATAMUNGE_OK) {
        const double side = (1.0 - tau) < tau ? (1.0 - tau) : tau;
        const double cap = 0.99 * side;
        h = cap < h ? cap : h;
        table.bandwidth = h;
        st = method == DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_IID ? iid_variance(x, y, w, residuals, tau, h, variance)
                                                                     : nid_variance(options, x, y, w, h, variance);
      }
    }
  }

  if (st == DATAMUNGE_OK) {
    const double df = (double)(n - p);
    double t = 0.0;
    st = datamunge_random_student_t_quantile(0.5 + level / 2.0, df, &t);
    table.std_error = block;
    table.t_value = block + p;
    table.p_value = block + 2 * p;
    table.lower = block + 3 * p;
    table.upper = block + 4 * p;
    for (size_t j = 0; j < p && st == DATAMUNGE_OK; ++j) {
      const double se = sqrt(variance[j]);
      table.std_error[j] = se;
      table.t_value[j] = coefficients[j] / se;
      double cdf = 0.0;
      st = datamunge_random_student_t_cdf(fabs(coefficients[j] / se), df, &cdf);
      table.p_value[j] = 2.0 * (1.0 - cdf);
      table.lower[j] = coefficients[j] - t * se;
      table.upper[j] = coefficients[j] + t * se;
    }
  }
  datamunge_free(variance);
  datamunge_free(w);
  if (st != DATAMUNGE_OK) {
    datamunge_free(block);
    return st;
  }
  *out = table;
  return DATAMUNGE_OK;
}
