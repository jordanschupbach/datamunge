/** @file kernel_ridge_regression.c
 *  @brief Native spectral kernel ridge fit, deletion diagnostics and fold-local validation.
 */
#include <datamunge/stats/kernel_ridge_regression.h>

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/decompositions.h>
#include <datamunge/stats/regression_plots.h>

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Propagates errors through local resource cleanup. */
#define TRY(expr) do { status = (expr); if (status != DATAMUNGE_OK) goto done; } while (0)
/** @brief Borrows packed double storage. */
#define CV(x, n) datamunge_cvec_f64_of(x, n)
/** @brief Borrows writable packed double storage. */
#define MV(x, n) datamunge_vec_f64_of(x, n)
/** @brief Borrows a packed row-major matrix. */
#define CM(x, n, p) datamunge_cmat_f64_of(x, n, p)
/** @brief Borrows a writable packed row-major matrix. */
#define MM(x, n, p) datamunge_mat_f64_of(x, n, p)
/** @brief Reads one element of a strided double view. */
#define GET(x, i) datamunge_cvec_f64_get(x, i)
/** @brief Views a literal as text. */
#define TEXT(x) datamunge_text_of(x)

/** @brief Resolved kernel family, parsed once from public text controls. */
typedef enum Kernel {
  RBF,        /**< Gaussian radial basis. */
  LINEAR,     /**< Linear inner product. */
  POLYNOMIAL, /**< Shifted and powered inner product. */
  INVALID     /**< Unrecognized kernel name. */
} Kernel;

/** @brief Workspace and reusable result of centering and diagonalizing one Gram matrix. */
typedef struct Basis {
  size_t n;          /**< Fitting rows. */
  bool intercept;    /**< Free intercept; enables centering. */
  double grand;      /**< Raw Gram grand mean. */
  double offset;     /**< Response offset, or zero without centering. */
  double tolerance;  /**< Numerical spectral cutoff. */
  size_t rank;       /**< Positive spectral rank. */
  double* gram;      /**< Owning block beginning with the raw kernel matrix. */
  double* centered;  /**< Optionally centered raw Gram. */
  double* vectors;   /**< Eigenvectors after optional projection off the constant mode. */
  double* values;    /**< Thresholded eigenvalues. */
  double* projection;/**< Projections of the target on the eigenvectors. */
  double* means;     /**< Raw Gram column means, zero without centering. */
} Basis;

/** @brief Views into a packed spectral solution block. */
typedef struct Solution {
  double* alpha;     /**< First column, dual coefficients. */
  double* fitted;    /**< Full-fit training predictions. */
  double* leverage;  /**< Smoother diagonal. */
  double* loo;       /**< Conditional deletion predictions, when computed. */
  double df;         /**< Smoother trace. */
  double mse;        /**< Conditional deletion loss, when computed. */
} Solution;

/** @brief Owned fit and lightweight borrowed public views. */
struct datamunge_stats_KernelRidgeRegression {
  datamunge_stats_KernelRidgeRegressionView view; /**< Fitting and search results. */
  Kernel kernel;      /**< Evaluated family. */
  double degree;      /**< Polynomial exponent. */
  double coef0;       /**< Polynomial offset. */
  double* x;          /**< Packed standardized training design. */
  double* y;          /**< Original training response. */
  double* features;   /**< Means, scales, raw minima and raw maxima. */
  double* grids;      /**< Penalty grid, scale grid and selected penalty losses. */
  double* solution;   /**< Selected solution and training diagnostics. */
  Basis basis;       /**< Selected centered/raw eigensystem. */
  datamunge_stats_KernelRidgeCandidate* candidates; /**< Internal selection records. */
};

/** @brief A quiet missing value with the C++ API's positive sign. */
static double missing(void) { return copysign(NAN, 1.0); }

/** @brief Reports an undeliverable allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "KRR: out of memory");
}

/** @brief Reports an unaddressable allocation. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "KRR: workspace exceeds storage capacity");
}

/** @brief Checks all storage extents of a three-matrix basis. */
static bool fits_basis(size_t n) {
  const size_t max = (size_t)PTRDIFF_MAX / sizeof(double) / 3;
  return n && n <= max && n <= (max - n) / n;
}

/** @brief Validates one writable vector extent. */
static bool has_slots(datamunge_vec_f64 out, size_t n) {
  return out.size == n && (!n || out.data);
}

/** @brief Mean in the historical extended-precision summation order. */
static double mean(datamunge_cvec_f64 x) {
  long double s = 0;
  for (size_t i = 0; i < x.size; ++i) s += GET(x, i);
  return (double)(s / x.size);
}

/** @brief Parses a case-sensitive kernel name with an exact byte length. */
static Kernel parse_kernel(datamunge_text t) {
  if (!t.data) return INVALID;
  if (t.size == 3 && memcmp(t.data, "rbf", 3) == 0) return RBF;
  if (t.size == 6 && memcmp(t.data, "linear", 6) == 0) return LINEAR;
  if (t.size == 10 && memcmp(t.data, "polynomial", 10) == 0) return POLYNOMIAL;
  return INVALID;
}

datamunge_stats_KernelRidgeRegressionOptions datamunge_stats_KernelRidgeRegressionOptions_default(void) {
  return (datamunge_stats_KernelRidgeRegressionOptions){.kernel = TEXT("rbf"), .lambda = -1, .gamma = -1, .degree = 3,
      .coef0 = 1, .n_lambda_grid = 40, .n_gamma_grid = 12, .standardize = true, .fit_intercept = true};
}

datamunge_status datamunge_stats_KernelRidgeRegressionOptions_check(const datamunge_stats_KernelRidgeRegressionOptions* o) {
  if (!o) return DATAMUNGE_OK;
  const Kernel kernel = parse_kernel(o->kernel);
  if (kernel == INVALID) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: kernel must be rbf, linear or polynomial");
  if (!isfinite(o->lambda) || !isfinite(o->gamma) || !isfinite(o->degree) || !isfinite(o->coef0) ||
      !o->n_lambda_grid || !o->n_gamma_grid)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: finite controls and nonempty grids required");
  if (kernel != LINEAR && o->gamma == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: gamma must be positive or negative for selection");
  if (kernel == POLYNOMIAL && (o->degree < 1 || o->degree != trunc(o->degree) || o->coef0 < 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: polynomial needs positive integer degree and nonnegative offset");
  if (o->lambda < 0)
    for (size_t i = 0; i < o->lambda_candidates.size; ++i) {
      const double v = o->lambda_candidates.data ? GET(o->lambda_candidates, i) : missing();
      if (!isfinite(v) || v < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: invalid lambda candidate");
    }
  if (kernel != LINEAR && o->gamma < 0)
    for (size_t i = 0; i < o->gamma_candidates.size; ++i) {
      const double v = o->gamma_candidates.data ? GET(o->gamma_candidates, i) : missing();
      if (!isfinite(v) || v <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: invalid gamma candidate");
    }
  return DATAMUNGE_OK;
}

/** @brief Allocates packed storage for one basis and its Gram matrix. */
static datamunge_status basis_alloc(size_t n, bool intercept, Basis* out) {
  double* work = datamunge_alloc(3 * (n * n + n) * sizeof(double));
  if (!work) return no_memory();
  const size_t square = n * n;
  *out = (Basis){.n = n, .intercept = intercept, .gram = work, .centered = work + square,
      .vectors = work + 2 * square, .values = work + 3 * square,
      .projection = work + 3 * square + n, .means = work + 3 * square + 2 * n};
  return DATAMUNGE_OK;
}

/** @brief Centers and diagonalizes the prepared raw Gram matrix. */
static datamunge_status decompose(Basis* b, const double* y) {
  const size_t n = b->n;
  double scale = 0;
  for (size_t i = 0; i < n * n; ++i) {
    if (!isfinite(b->gram[i])) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: nonfinite kernel");
    if (fabs(b->gram[i]) > scale) scale = fabs(b->gram[i]);
  }
  b->rank = 0;
  b->tolerance = 64 * DBL_EPSILON * n * scale;
  if (b->intercept) {
    b->offset = mean(CV(y, n));
    for (size_t j = 0; j < n; ++j) b->means[j] = mean((datamunge_cvec_f64){b->gram + j, n, (ptrdiff_t)n});
    b->grand = mean(CV(b->means, n));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i; j < n; ++j) {
        const double v = (double)((long double)b->gram[i * n + j] - b->means[i] - b->means[j] + b->grand);
        b->centered[i * n + j] = b->centered[j * n + i] = v;
      }
  } else {
    b->offset = b->grand = 0;
    for (size_t i = 0; i < n; ++i) b->means[i] = 0;
    memcpy(b->centered, b->gram, n * n * sizeof(double));
  }
  DATAMUNGE_TRY(datamunge_linalg_symmetric_eigen_f64(CM(b->centered, n, n), b->values, MM(b->vectors, n, n)));
  for (size_t k = 0; k < n; ++k) {
    const double d = b->values[k];
    if (!isfinite(d) || d < -b->tolerance)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: kernel is not numerically positive semidefinite");
    if (d <= b->tolerance) b->values[k] = 0;
    else ++b->rank;
    if (b->intercept) {
      const double a = mean((datamunge_cvec_f64){b->vectors + k, n, (ptrdiff_t)n});
      for (size_t i = 0; i < n; ++i) b->vectors[i * n + k] -= a;
    }
    long double projection = 0;
    for (size_t i = 0; i < n; ++i)
      projection += b->vectors[i * n + k] * ((long double)y[i] - b->offset);
    b->projection[k] = (double)projection;
  }
  return DATAMUNGE_OK;
}

/** @brief Divides a four-column solution allocation into its work views. */
static Solution solution_view(double* storage, size_t n) {
  return (Solution){storage, storage + n, storage + 2 * n, storage + 3 * n, 0, 0};
}

/** @brief Solves the spectral system in one reusable extended-precision workspace. */
static datamunge_status solve(const Basis* b, double lambda, long double* work, Solution* s) {
  const size_t n = b->n;
  long double *alpha = work, *fitted = work + n, *leverage = work + 2 * n;
  const long double initial = b->intercept ? 1.L / n : 0;
  for (size_t i = 0; i < n; ++i) {
    alpha[i] = 0;
    fitted[i] = b->offset;
    leverage[i] = initial;
  }
  for (size_t k = 0; k < n; ++k) {
    const double d = b->values[k], denom = d + lambda;
    const double inv = lambda == 0 && d == 0 ? 0 : 1 / denom;
    if (!isfinite(inv)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: unrepresentable penalty reciprocal");
    const double shrink = d * inv, coefficient = b->projection[k] * inv;
    for (size_t i = 0; i < n; ++i) {
      const double u = b->vectors[i * n + k];
      alpha[i] += u * (long double)coefficient;
      fitted[i] += u * shrink * (long double)b->projection[k];
      leverage[i] += u * u * (long double)shrink;
    }
  }
  s->df = 0;
  for (size_t i = 0; i < n; ++i) {
    s->alpha[i] = (double)alpha[i];
    s->fitted[i] = (double)fitted[i];
    s->leverage[i] = (double)leverage[i];
    s->df += s->leverage[i];
    if (!isfinite(s->alpha[i]) || !isfinite(s->fitted[i]))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: unrepresentable spectral fit");
  }
  if (b->intercept) {
    const double a = mean(CV(s->alpha, n));
    for (size_t i = 0; i < n; ++i) s->alpha[i] -= a;
  }
  return DATAMUNGE_OK;
}

/** @brief Predicts from a raw kernel row with extended-precision centering and accumulation. */
static double evaluate(const Basis* b, const Solution* s, const double* k) {
  const double offset = b->intercept ? mean(CV(k, b->n)) : 0;
  long double value = b->offset;
  for (size_t j = 0; j < b->n; ++j) value += ((long double)k[j] - b->means[j] - offset + b->grand) * s->alpha[j];
  return (double)value;
}

/** @brief Storage for explicit refits on a deleted submatrix when lambda is zero. */
typedef struct Deletion {
  Basis b;        /**< Reused deleted Gram/eigenbasis. */
  double* work;   /**< Deleted responses, query kernel and solution, in that order. */
} Deletion;

/** @brief Computes fixed-metric deletion predictions and their original-scale loss. */
static datamunge_status with_loo(const Basis* b, const double* y, double lambda, long double* work, Solution* s,
    Deletion* deleted) {
  DATAMUNGE_TRY(solve(b, lambda, work, s));
  const size_t n = b->n;
  long double error = 0;
  for (size_t i = 0; i < n; ++i) {
    if (lambda > 0) {
      long double diagonal = 0;
      for (size_t k = 0; k < n; ++k)
        diagonal += (long double)b->vectors[i * n + k] * b->vectors[i * n + k] / (b->values[k] + lambda);
      if (!(diagonal > 0) || !isfinite((double)diagonal))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: invalid deletion diagonal");
      s->loo[i] = y[i] - (double)(s->alpha[i] / diagonal);
    } else {
      const size_t keep = n - 1;
      double* held_y = deleted->work;
      double* query = held_y + keep;
      Solution sub = solution_view(query + keep, keep);
      for (size_t j = 0; j < keep; ++j) {
        const size_t row = j + (j >= i);
        held_y[j] = y[row];
        query[j] = b->gram[i * n + row];
        for (size_t k = 0; k < keep; ++k)
          deleted->b.gram[j * keep + k] = b->gram[row * n + k + (k >= i)];
      }
      DATAMUNGE_TRY(decompose(&deleted->b, held_y));
      DATAMUNGE_TRY(solve(&deleted->b, 0, work, &sub));
      s->loo[i] = evaluate(&deleted->b, &sub, query);
    }
    const long double residual = (long double)y[i] - s->loo[i];
    error += residual * residual;
    if (!isfinite(s->loo[i])) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: nonfinite deletion prediction");
  }
  s->mse = (double)(error / n);
  if (!isfinite(s->mse)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: nonfinite deletion loss");
  return DATAMUNGE_OK;
}

/** @brief Evaluates the kernel with wide intermediate sums, returning a finite double. */
static datamunge_status kernel_scalar(const datamunge_stats_KernelRidgeRegression* m, const double* a,
    const double* b, size_t p, double gamma, double* result) {
  long double dot = 0, distance = 0;
  for (size_t j = 0; j < p; ++j) {
    dot += (long double)a[j] * b[j];
    const long double d = (long double)a[j] - b[j];
    distance += d * d;
  }
  long double value;
  if (m->kernel == LINEAR) {
    value = dot;
  } else if (m->kernel == POLYNOMIAL) {
    /* Keep both operands materialized for TinyCC's long-double argument handling. */
    const long double base = (long double)gamma * dot + m->coef0;
    const long double degree = m->degree;
    value = powl(base, degree);
  } else {
    value = expl(-gamma * distance);
  }
  if (!isfinite((double)value)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: kernel arithmetic overflow");
  *result = (double)value;
  return DATAMUNGE_OK;
}

/** @brief Packs finite training data and freezes its predictor scaling and response baseline. */
static datamunge_status preprocess(datamunge_stats_KernelRidgeRegression* m, datamunge_cmat_f64 x,
    datamunge_cvec_f64 y, bool standardize) {
  const size_t n = x.rows, p = x.cols;
  m->view.response_mean = mean(y);
  for (size_t i = 0; i < n; ++i) {
    m->y[i] = GET(y, i);
    if (!isfinite(m->y[i])) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: nonfinite response");
  }
  double *means = m->features, *scales = means + p, *lo = scales + p, *hi = lo + p;
  for (size_t j = 0; j < p; ++j) {
    means[j] = 0;
    scales[j] = 1;
    lo[j] = INFINITY;
    hi[j] = -INFINITY;
    const datamunge_cvec_f64 column = {
        x.data + (ptrdiff_t)j * x.col_stride, n, x.row_stride};
    for (size_t i = 0; i < n; ++i) {
      const double v = GET(column, i);
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: nonfinite design");
      if (v < lo[j]) lo[j] = v;
      if (v > hi[j]) hi[j] = v;
    }
    if (standardize) {
      means[j] = mean(column);
      double scale = 0;
      for (size_t i = 0; i < n; ++i) {
        const double d = fabs(GET(column, i) - means[j]);
        if (d > scale) scale = d;
      }
      if (scale > 0) {
        long double ss = 0;
        for (size_t i = 0; i < n; ++i) {
          const long double d = ((long double)GET(column, i) - means[j]) / scale;
          ss += d * d;
        }
        scales[j] = scale * sqrt((double)(ss / n));
      }
    }
    if (!isfinite(means[j]) || !isfinite(scales[j]) || scales[j] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: unrepresentable predictor scaling");
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < p; ++j) {
      const double v = (datamunge_cmat_f64_get(x, i, j) - means[j]) / scales[j];
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: nonfinite standardized design");
      m->x[i * p + j] = v;
    }
  return DATAMUNGE_OK;
}

/** @brief Ascending order of strictly positive finite distances. */
static int ascending(const void* a, const void* b) {
  const double x = *(const double*)a, y = *(const double*)b;
  return (x > y) - (x < y);
}

/** @brief Computes the reciprocal of the upper median nonzero squared distance. */
static datamunge_status gamma_base(const datamunge_stats_KernelRidgeRegression* m, double* out) {
  const size_t n = m->view.observations, p = m->view.predictors;
  double* distances = datamunge_alloc((n * (n - 1) / 2) * sizeof(double));
  if (!distances) return no_memory();
  size_t count = 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = i + 1; j < n; ++j) {
      long double d = 0;
      for (size_t c = 0; c < p; ++c) {
        const long double value = (long double)m->x[i * p + c] - m->x[j * p + c];
        d += value * value;
      }
      if (d > 0 && isfinite((double)d)) distances[count++] = (double)d;
    }
  qsort(distances, count, sizeof(double), ascending);
  *out = count ? 1 / distances[count / 2] : 1;
  datamunge_free(distances);
  return DATAMUNGE_OK;
}

/** @brief Fills search grids without changing explicit candidate order. */
static datamunge_status grids(const datamunge_stats_KernelRidgeRegression* m,
    const datamunge_stats_KernelRidgeRegressionOptions* o, size_t nl, size_t ng) {
  double *lambdas = m->grids, *gammas = lambdas + nl;
  if (m->kernel == LINEAR) gammas[0] = 1;
  else if (!m->view.gamma_selected) gammas[0] = o->gamma;
  else if (o->gamma_candidates.size)
    for (size_t i = 0; i < ng; ++i) gammas[i] = GET(o->gamma_candidates, i);
  else {
    double base = 1;
    DATAMUNGE_TRY(gamma_base(m, &base));
    for (size_t i = 0; i < ng; ++i) {
      const double t = ng == 1 ? 0 : (double)i / (ng - 1);
      gammas[i] = ng == 1 ? base : base * exp(log(.03) + t * log(1000.));
    }
  }
  if (!m->view.lambda_selected) lambdas[0] = o->lambda;
  else if (o->lambda_candidates.size)
    for (size_t i = 0; i < nl; ++i) lambdas[i] = GET(o->lambda_candidates, i);
  else
    for (size_t i = 0; i < nl; ++i) {
      const double t = nl == 1 ? 0 : (double)i / (nl - 1);
      lambdas[i] = exp(log(1e-4) + t * log(1e7));
    }
  for (size_t i = 0; i < ng; ++i)
    if (!isfinite(gammas[i]) || gammas[i] <= 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: unrepresentable automatic gamma grid");
  return DATAMUNGE_OK;
}

void datamunge_stats_KernelRidgeRegression_free(datamunge_stats_KernelRidgeRegression* m) {
  if (!m) return;
  datamunge_free(m->basis.gram);
  datamunge_free(m->candidates);
  datamunge_free(m->solution);
  datamunge_free(m->grids);
  datamunge_free(m->features);
  datamunge_free(m->y);
  datamunge_free(m->x);
  datamunge_free(m);
}

/** @brief Fits each scale/penalty pair with shared workspaces and keeps the first strict minimum. */
static datamunge_status fit_grid(datamunge_stats_KernelRidgeRegression* m,
    const datamunge_stats_KernelRidgeRegressionOptions* o, size_t nl, size_t ng) {
  const size_t n = m->view.observations, p = m->view.predictors;
  const double *lambdas = m->grids, *gammas = lambdas + nl;
  double* chosen_curve = m->grids + nl + ng;
  Basis trial = {0};
  Deletion deleted = {0};
  long double* work = datamunge_alloc(3 * n * sizeof(*work));
  double* solution = datamunge_alloc(4 * n * sizeof(double));
  datamunge_status status;
  if (!work || !solution) { status = no_memory(); goto done; }
  TRY(basis_alloc(n, o->fit_intercept, &trial));
  for (size_t i = 0; i < nl; ++i) if (lambdas[i] == 0) {
    TRY(basis_alloc(n - 1, o->fit_intercept, &deleted.b));
    deleted.work = datamunge_alloc(6 * (n - 1) * sizeof(double));
    if (!deleted.work) { status = no_memory(); goto done; }
    break;
  }
  Solution fit = solution_view(solution, n);
  double best = INFINITY;
  for (size_t g = 0; g < ng; ++g) {
    for (size_t i = 0; i < n; ++i)
      for (size_t j = i; j < n; ++j) {
        double value = 0.0;
        TRY(kernel_scalar(m, m->x + i * p, m->x + j * p, p, gammas[g], &value));
        trial.gram[i * n + j] = trial.gram[j * n + i] = value;
      }
    TRY(decompose(&trial, m->y));
    bool updated = false;
    for (size_t l = 0; l < nl; ++l) {
      TRY(with_loo(&trial, m->y, lambdas[l], work, &fit, &deleted));
      const size_t id = g * nl + l;
      m->candidates[id] = (datamunge_stats_KernelRidgeCandidate){gammas[g], lambdas[l], fit.mse, fit.df};
      if (fit.mse < best) {
        best = fit.mse;
        m->view.best_candidate = id;
        m->view.lambda = lambdas[l];
        m->view.gamma = gammas[g];
        m->view.df = fit.df;
        memcpy(m->solution, solution, 4 * n * sizeof(double));
        updated = true;
      }
    }
    if (updated) {
      const Basis old = m->basis;
      m->basis = trial;
      trial = old;
      for (size_t i = 0; i < nl; ++i) chosen_curve[i] = m->candidates[g * nl + i].loo_mse;
    }
  }
  if (!isfinite(best)) status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: no usable candidate");
done:
  datamunge_free(deleted.work);
  datamunge_free(deleted.b.gram);
  datamunge_free(trial.gram);
  datamunge_free(solution);
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_stats_KernelRidgeRegression_create(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_KernelRidgeRegressionOptions* options, datamunge_stats_KernelRidgeRegression** out) {
  DATAMUNGE_TRY(datamunge_stats_KernelRidgeRegressionOptions_check(options));
  const datamunge_stats_KernelRidgeRegressionOptions o =
      options ? *options : datamunge_stats_KernelRidgeRegressionOptions_default();
  const size_t n = x.rows, p = x.cols, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (n < 2 || !p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: at least two complete rows and one predictor required");
  if (!out || !x.data || !y.data || y.size != n)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: mismatched training data or missing output");
  const Kernel kernel = parse_kernel(o.kernel);
  const bool choose_lambda = o.lambda < 0, choose_gamma = kernel != LINEAR && o.gamma < 0;
  const size_t nl = choose_lambda ? (o.lambda_candidates.size ? o.lambda_candidates.size : o.n_lambda_grid) : 1;
  const size_t ng = choose_gamma ? (o.gamma_candidates.size ? o.gamma_candidates.size : o.n_gamma_grid) : 1;
  if (!fits_basis(n) || p > max / n || p > max / 4 || n > max / 6 ||
      n > (size_t)PTRDIFF_MAX / sizeof(long double) / 3 || ng > max || nl > (max - ng) / 2 ||
      nl > (size_t)PTRDIFF_MAX / sizeof(datamunge_stats_KernelRidgeCandidate) / ng) return too_large();
  datamunge_stats_KernelRidgeRegression* m = datamunge_calloc(1, sizeof(*m));
  if (!m) return no_memory();
  m->kernel = kernel;
  m->degree = o.degree;
  m->coef0 = o.coef0;
  m->view.observations = n;
  m->view.predictors = p;
  m->view.lambda_selected = choose_lambda;
  m->view.gamma_selected = choose_gamma;
  m->x = datamunge_alloc(n * p * sizeof(double));
  m->y = datamunge_alloc(n * sizeof(double));
  m->features = datamunge_alloc(4 * p * sizeof(double));
  m->grids = datamunge_alloc((2 * nl + ng) * sizeof(double));
  m->solution = datamunge_alloc(4 * n * sizeof(double));
  m->candidates = datamunge_alloc(nl * ng * sizeof(*m->candidates));
  datamunge_status status;
  if (!m->x || !m->y || !m->features || !m->grids || !m->solution || !m->candidates) {
    status = no_memory();
    goto done;
  }
  TRY(preprocess(m, x, y, o.standardize));
  TRY(grids(m, &o, nl, ng));
  TRY(basis_alloc(n, o.fit_intercept, &m->basis));
  TRY(fit_grid(m, &o, nl, ng));

  const Solution fit = solution_view(m->solution, n);
  datamunge_stats_KernelRidgeRegressionView* v = &m->view;
  if (o.fit_intercept) {
    long double intercept = v->response_mean;
    for (size_t i = 0; i < n; ++i) intercept -= (long double)m->basis.means[i] * fit.alpha[i];
    v->intercept = (double)intercept;
  }
  v->rank = m->basis.rank;
  v->feature_mean = CV(m->features, p);
  v->feature_scale = CV(m->features + p, p);
  v->design = CM(m->x, n, p);
  v->gram = CM(m->basis.gram, n, n);
  v->centered_gram = CM(m->basis.centered, n, n);
  v->response = CV(m->y, n);
  v->alpha = CV(fit.alpha, n);
  v->fitted = CV(fit.loo, n);
  v->training = CV(fit.fitted, n);
  v->leverage = CV(fit.leverage, n);
  v->eigenvalue = CV(m->basis.values, n);
  v->projection = CV(m->basis.projection, n);
  if (choose_lambda) {
    v->lambda_grid = CV(m->grids, nl);
    v->cv_mse = CV(m->grids + nl + ng, nl);
  }
  v->candidates = m->candidates;
  v->candidate_count = nl * ng;
  *out = m;
done:
  if (status != DATAMUNGE_OK) datamunge_stats_KernelRidgeRegression_free(m);
  return status;
}

datamunge_stats_KernelRidgeRegressionView datamunge_stats_KernelRidgeRegression_view(
    const datamunge_stats_KernelRidgeRegression* m) { return m->view; }

/** @brief Evaluates and optionally centers one query's kernel against the training design. */
static datamunge_status kernel_row(const datamunge_stats_KernelRidgeRegression* m, const double* x, double* k) {
  const size_t n = m->view.observations, p = m->view.predictors;
  for (size_t j = 0; j < n; ++j) DATAMUNGE_TRY(kernel_scalar(m, x, m->x + j * p, p, m->view.gamma, k + j));
  const double offset = m->basis.intercept ? mean(CV(k, n)) : 0;
  for (size_t j = 0; j < n; ++j) k[j] = (double)((long double)k[j] - m->basis.means[j] - offset + m->basis.grand);
  return DATAMUNGE_OK;
}

/** @brief Computes the response-linear weight vector from one centered query kernel. */
static void prediction_weights(const datamunge_stats_KernelRidgeRegression* m, const double* k, long double* values,
    datamunge_mat_f64 weights, size_t i) {
  const size_t n = m->view.observations;
  const long double intercept = m->basis.intercept ? 1.L / n : 0;
  for (size_t j = 0; j < n; ++j) values[j] = intercept;
  for (size_t a = 0; a < n; ++a) {
    const double d = m->basis.values[a];
    if (m->view.lambda == 0 && d == 0) continue;
    long double projection = 0;
    for (size_t j = 0; j < n; ++j) projection += (long double)k[j] * m->basis.vectors[j * n + a];
    const long double coefficient = projection / (d + m->view.lambda);
    for (size_t j = 0; j < n; ++j) values[j] += coefficient * m->basis.vectors[j * n + a];
  }
  for (size_t j = 0; j < n; ++j) *datamunge_mat_f64_at(weights, i, j) = (double)values[j];
}

datamunge_status datamunge_stats_KernelRidgeRegression_predict(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_cmat_f64 x, datamunge_vec_f64 out, datamunge_mat_f64 weights) {
  if (!m) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: missing model");
  const size_t n = m->view.observations, p = m->view.predictors;
  if ((x.cols != p && (x.rows || x.cols)) || (x.rows && !x.data) ||
      ((out.data || out.size) && !has_slots(out, x.rows)) ||
      ((weights.data || weights.rows || weights.cols) &&
       (weights.rows != x.rows || weights.cols != n || (x.rows && !weights.data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: prediction shape mismatch");
  if (!x.rows) return DATAMUNGE_OK;
  double* row = datamunge_alloc((p + n) * sizeof(double));
  long double* weight_work = weights.data ? datamunge_alloc(n * sizeof(long double)) : NULL;
  datamunge_status status = DATAMUNGE_OK;
  if (!row || (weights.data && !weight_work)) { status = no_memory(); goto done; }
  double* k = row + p;
  for (size_t i = 0; i < x.rows; ++i) {
    bool valid = true;
    for (size_t j = 0; j < p; ++j) {
      const double v = datamunge_cmat_f64_get(x, i, j);
      if (!isfinite(v)) { valid = false; break; }
      row[j] = (v - m->features[j]) / m->features[p + j];
      if (!isfinite(row[j])) { valid = false; break; }
    }
    if (!valid) {
      const double nan = missing();
      if (out.data) *datamunge_vec_f64_at(out, i) = nan;
      if (weights.data) for (size_t j = 0; j < n; ++j) *datamunge_mat_f64_at(weights, i, j) = nan;
      continue;
    }
    TRY(kernel_row(m, row, k));
    if (out.data) {
      long double value = m->basis.offset;
      for (size_t j = 0; j < n; ++j) value += (long double)k[j] * m->solution[j];
      if (!isfinite((double)value)) {
        status = datamunge_error(DATAMUNGE_RUNTIME_ERROR, "KRR: nonfinite prediction");
        goto done;
      }
      *datamunge_vec_f64_at(out, i) = (double)value;
    }
    if (weights.data) prediction_weights(m, k, weight_work, weights, i);
  }
done:
  datamunge_free(weight_work);
  datamunge_free(row);
  return status;
}

/** @brief Computes one spectral shrinkage factor. */
static double shrinkage(const datamunge_stats_KernelRidgeRegression* m, size_t k) {
  const double d = m->basis.values[k];
  return d == 0 ? 0 : d / (d + m->view.lambda);
}

datamunge_status datamunge_stats_KernelRidgeRegression_smoothing_matrix(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_mat_f64 out) {
  if (!m || out.rows != m->view.observations || out.cols != out.rows || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: smoothing matrix output shape mismatch");
  const size_t n = out.rows;
  const double intercept = m->basis.intercept ? 1. / n : 0;
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) *datamunge_mat_f64_at(out, i, j) = intercept;
  const double* vectors = m->basis.vectors;
  for (size_t a = 0; a < n; ++a) {
    const double shrink = shrinkage(m, a);
    for (size_t i = 0; i < n; ++i) {
      double* row = datamunge_mat_f64_at(out, i, 0);
      const double scaled = vectors[i * n + a] * shrink;
      for (size_t j = 0; j < n; ++j) row[(ptrdiff_t)j * out.col_stride] += scaled * vectors[j * n + a];
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_stats_KernelRidgeRegression_loo_metrics(const datamunge_stats_KernelRidgeRegression* m,
    double* rmse, double* r_squared) {
  const size_t n = m->view.observations;
  long double total = 0, error = 0;
  for (size_t i = 0; i < n; ++i) {
    const long double r = (long double)m->y[i] - GET(m->view.fitted, i);
    error += r * r;
    if (r_squared) {
      const long double d = (long double)m->y[i] - m->view.response_mean;
      total += d * d;
    }
  }
  if (rmse) *rmse = sqrt((double)(error / n));
  if (r_squared) *r_squared = total > 0 ? 1 - (double)(error / total) : 0;
}

datamunge_stats_KernelRidgeDiagnostics datamunge_stats_KernelRidgeRegression_diagnostics(
    const datamunge_stats_KernelRidgeRegression* m) {
  const size_t n = m->view.observations;
  const double lambda = m->view.lambda;
  long double ss = 0, norm = 0, residual = 0, alpha_sum = 0;
  for (size_t k = 0; k < n; ++k) {
    const double d = m->basis.values[k];
    if (d > 0) {
      const long double a = m->basis.projection[k] / (d + lambda);
      norm += d * a * a;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const long double r = (long double)m->y[i] - GET(m->view.training, i);
    ss += r * r;
    alpha_sum += m->solution[i];
    long double v = lambda * (long double)m->solution[i] - (m->y[i] - m->basis.offset);
    for (size_t j = 0; j < n; ++j) v += (long double)m->basis.centered[i * n + j] * m->solution[j];
    if (fabsl(v) > residual) residual = fabsl(v);
  }
  datamunge_stats_KernelRidgeDiagnostics out = {.training_rmse = sqrt((double)(ss / n)),
      .rkhs_norm_squared = (double)norm, .objective = (double)(ss + lambda * norm),
      .system_residual = (double)residual, .alpha_sum = (double)alpha_sum};
  datamunge_stats_KernelRidgeRegression_loo_metrics(m, &out.loo_rmse, &out.loo_r_squared);
  return out;
}

datamunge_status datamunge_stats_KernelRidgeRegression_residuals(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_vec_f64 training, datamunge_vec_f64 loo) {
  if (!m || !has_slots(training, m->view.observations) || !has_slots(loo, m->view.observations))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: residual output shape mismatch");
  for (size_t i = 0; i < training.size; ++i) {
    *datamunge_vec_f64_at(training, i) = m->y[i] - GET(m->view.training, i);
    *datamunge_vec_f64_at(loo, i) = m->y[i] - GET(m->view.fitted, i);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRidgeRegression_shrinkage(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_vec_f64 out) {
  if (!m || !has_slots(out, m->view.observations))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR: shrinkage output shape mismatch");
  for (size_t i = 0; i < out.size; ++i) *datamunge_vec_f64_at(out, i) = shrinkage(m, i);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRidgeRegression_score(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_cvec_f64 actual, datamunge_cvec_f64 predicted, datamunge_stats_KernelRidgeScore* out) {
  if (!m || !out || !actual.size || actual.size != predicted.size || !actual.data || !predicted.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR score: labelled nonempty frame required");
  long double error = 0, base = 0, total = 0;
  for (size_t i = 0; i < actual.size; ++i) {
    const double v = GET(actual, i), f = GET(predicted, i);
    if (!isfinite(v) || !isfinite(f))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR score: nonfinite response/prediction");
    error += powl((long double)v - f, 2);
    base += powl((long double)v - m->view.response_mean, 2);
  }
  const double center = mean(actual);
  for (size_t i = 0; i < actual.size; ++i) total += powl((long double)GET(actual, i) - center, 2);
  *out = (datamunge_stats_KernelRidgeScore){sqrt((double)(error / actual.size)),
      total > 0 ? 1 - (double)(error / total) : 0, sqrt((double)(base / actual.size))};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_KernelRidgeRegression_fit_grid(const datamunge_stats_KernelRidgeRegression* m,
    datamunge_vec_f64 grid) {
  if (!m || m->view.predictors != 1 || grid.size < 2 || !grid.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR plot_fit: plain numeric predictor and at least two locations required");
  const double min = m->features[2], max = m->features[3];
  const double pad = fmax(1e-6, (max - min) * .05);
  for (size_t i = 0; i < grid.size; ++i)
    *datamunge_vec_f64_at(grid, i) = min - pad + (max - min + 2 * pad) * i / (grid.size - 1);
  return DATAMUNGE_OK;
}

/** @brief Sets the plot's title and both axis labels. */
static datamunge_status labels(datamunge_plot_PlotBuilder* plot, const char* title, datamunge_text x, datamunge_text y) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, TEXT(title)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, x));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, y);
}

datamunge_status datamunge_stats_KernelRidgeRegression_plot_fit(datamunge_plot_PlotBuilder* plot, const double* x,
    const double* y, size_t count, const double* grid, const double* fit, size_t grid_count,
    datamunge_text x_name, datamunge_text y_name) {
  if ((count && (!x || !y)) || (grid_count && (!grid || !fit)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR plot_fit: missing plot data");
  DATAMUNGE_TRY(datamunge_plot_points(plot, x, count, y, count, TEXT("observed"), (datamunge_plot_RGB){145, 150, 160, 1}, 4));
  DATAMUNGE_TRY(datamunge_plot_line(plot, grid, grid_count, fit, grid_count, TEXT("KRR"), (datamunge_plot_RGB){40, 100, 190, 1}, 2));
  return labels(plot, "Kernel ridge fit", x_name, y_name);
}

datamunge_status datamunge_stats_KernelRidgeRegression_plot_predicted_vs_actual(
    const datamunge_stats_KernelRidgeRegression* m, datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions opts = {
      TEXT("Fixed-metric LOO predictions"), TEXT("response"), TEXT("LOO prediction"), TEXT("LOO"), true, true};
  return datamunge_stats_plot_predicted_vs_actual(plot, m->view.response, m->view.fitted, &opts);
}

datamunge_status datamunge_stats_KernelRidgeRegression_plot_residuals_vs_fitted(
    const datamunge_stats_KernelRidgeRegression* m, datamunge_plot_PlotBuilder* plot) {
  const datamunge_stats_RegressionPlotOptions opts = {
      TEXT("Fixed-metric LOO residuals"), TEXT("LOO prediction"), TEXT("LOO residual"), TEXT("LOO"), true, true};
  return datamunge_stats_plot_residuals_vs_fitted(plot, m->view.response, m->view.fitted, &opts);
}

datamunge_status datamunge_stats_KernelRidgeRegression_plot_cv_curve(
    const datamunge_stats_KernelRidgeRegression* m, datamunge_plot_PlotBuilder* plot) {
  if (!m->view.lambda_selected) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR plot_cv_curve: lambda was fixed");
  const size_t n = m->view.lambda_grid.size;
  const double* penalty = m->view.lambda_grid.data;
  const double* mse = m->view.cv_mse.data;
  double* axis = datamunge_alloc(n * sizeof(double));
  if (!axis) return no_memory();
  double low = INFINITY;
  for (size_t i = 0; i < n; ++i) if (penalty[i] > 0) low = fmin(low, log10(penalty[i]));
  if (!isfinite(low)) low = -4;
  size_t best = 0;
  for (size_t i = 0; i < n; ++i) {
    axis[i] = penalty[i] > 0 ? log10(penalty[i]) : low - 1;
    if (mse[i] < mse[best]) best = i;
  }
  datamunge_status status;
  TRY(datamunge_plot_line(plot, axis, n, mse, n, TEXT("conditional LOO"), (datamunge_plot_RGB){40, 100, 190, 1}, 2));
  TRY(datamunge_plot_points(plot, axis + best, 1, mse + best, 1, TEXT("selected"), (datamunge_plot_RGB){190, 80, 40, 1}, 7));
  TRY(labels(plot, "Fixed-metric LOO penalty search", TEXT("log10 lambda (zero placed at left)"), TEXT("mean squared error")));
done:
  datamunge_free(axis);
  return status;
}

void datamunge_stats_KernelRidgeCVResult_clear(datamunge_stats_KernelRidgeCVResult* r) {
  if (!r) return;
  datamunge_free(r->mse);
  datamunge_free(r->folds);
  datamunge_free(r->predictions);
  datamunge_free(r->feature_mean);
  datamunge_free(r->feature_scale);
  *r = (datamunge_stats_KernelRidgeCVResult){0};
}

/** @brief Refits one numeric-design fold and supplies the predictions and fitted moments. */
static datamunge_status fit_numeric_fold(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    const datamunge_stats_KernelRidgeRegressionOptions* options, const size_t* train, size_t nt,
    const size_t* valid, size_t nv, double* prediction, double* means, double* scales) {
  const size_t p = x.cols;
  double* work = datamunge_alloc((x.rows * p + nt) * sizeof(double));
  if (!work) return no_memory();
  double *query = work + nt * p, *response = query + nv * p;
  datamunge_stats_KernelRidgeRegression* model = NULL;
  datamunge_status status;
  for (size_t i = 0; i < nt; ++i) {
    response[i] = GET(y, train[i]);
    for (size_t j = 0; j < p; ++j) work[i * p + j] = datamunge_cmat_f64_get(x, train[i], j);
  }
  for (size_t i = 0; i < nv; ++i)
    for (size_t j = 0; j < p; ++j) query[i * p + j] = datamunge_cmat_f64_get(x, valid[i], j);
  TRY(datamunge_stats_KernelRidgeRegression_create(CM(work, nt, p), CV(response, nt), options, &model));
  TRY(datamunge_stats_KernelRidgeRegression_predict(model, CM(query, nv, p), MV(prediction, nv), (datamunge_mat_f64){0}));
  memcpy(means, model->features, p * sizeof(double));
  memcpy(scales, model->features + p, p * sizeof(double));
done:
  datamunge_stats_KernelRidgeRegression_free(model);
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_stats_kernel_ridge_cross_validate(datamunge_cmat_f64 x, datamunge_cvec_f64 y,
    datamunge_cvec_sz folds, datamunge_cvec_sz original_rows, const datamunge_stats_KernelRidgeRegressionOptions* candidates,
    size_t count, datamunge_stats_KernelRidgeFitFold fit_fold, void* context, datamunge_stats_KernelRidgeCVResult* out) {
  const size_t n = x.rows, p = x.cols, max = (size_t)PTRDIFF_MAX / sizeof(double);
  if (!count || !candidates || y.size != n || folds.size != n || (n && (!y.data || !folds.data)) ||
      (!fit_fold && n && (!x.data || !p)) || (original_rows.size && (!original_rows.data || original_rows.size != n)) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: candidates and original-row fold IDs required");
  if (n < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: contiguous retained fold IDs required");
  if (n > (size_t)PTRDIFF_MAX / sizeof(size_t) / 3 || n > max || (!fit_fold && p > (max - n) / n)) return too_large();

  size_t* slots = datamunge_calloc(3 * n, sizeof(size_t));
  if (!slots) return no_memory();
  size_t *train = slots + n, *valid = train + n;
  size_t nf = 0, distinct = 0;
  datamunge_stats_KernelRidgeCVResult result = {0};
  double* predicted = NULL;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < n; ++i) {
    const size_t fold = datamunge_cvec_sz_get(folds, i);
    if (fold >= n) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: contiguous retained fold IDs required");
      goto done;
    }
    if (!slots[fold]++) ++distinct;
    if (fold >= nf) nf = fold + 1;
  }
  if (distinct != nf || nf < 2) {
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: contiguous retained fold IDs required");
    goto done;
  }
  if (count > (size_t)PTRDIFF_MAX / sizeof(datamunge_stats_KernelRidgeCVFold) / nf ||
      count > (size_t)PTRDIFF_MAX / sizeof(datamunge_stats_KernelRidgeCVPrediction) / n || p > max / (count * nf)) {
    status = too_large();
    goto done;
  }
  result.candidate_count = count;
  result.fold_count = count * nf;
  result.prediction_count = count * n;
  result.predictors = p;
  result.mse = datamunge_alloc(count * sizeof(double));
  result.folds = datamunge_alloc(result.fold_count * sizeof(*result.folds));
  result.predictions = datamunge_alloc(result.prediction_count * sizeof(*result.predictions));
  result.feature_mean = datamunge_alloc(result.fold_count * p * sizeof(double));
  result.feature_scale = datamunge_alloc(result.fold_count * p * sizeof(double));
  predicted = datamunge_alloc(n * sizeof(double));
  if (!result.mse || !result.folds || !result.predictions || !result.feature_mean || !result.feature_scale || !predicted) {
    status = no_memory();
    goto done;
  }
  size_t next = 0;
  double best = INFINITY;
  for (size_t c = 0; c < count; ++c) {
    const datamunge_stats_KernelRidgeRegressionOptions* o = &candidates[c];
    TRY(datamunge_stats_KernelRidgeRegressionOptions_check(o));
    if (o->lambda < 0 || (parse_kernel(o->kernel) != LINEAR && o->gamma <= 0)) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: every candidate must have fixed lambda and gamma");
      goto done;
    }
    long double total = 0;
    for (size_t f = 0; f < nf; ++f) {
      size_t nt = 0, nv = 0;
      for (size_t i = 0; i < n; ++i) {
        if (datamunge_cvec_sz_get(folds, i) == f) valid[nv++] = i;
        else train[nt++] = i;
      }
      if (nt < 2 || !nv) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: insufficient rows in a fold");
        goto done;
      }
      const size_t row = c * nf + f;
      double *means = result.feature_mean + row * p, *scales = result.feature_scale + row * p;
      bool matching = true;
      size_t retained = nt;
      if (fit_fold) {
        TRY(fit_fold(context, c, datamunge_cvec_sz_of(train, nt), datamunge_cvec_sz_of(valid, nv),
            MV(predicted, nv), MV(means, p), MV(scales, p), &retained, &matching));
      } else {
        TRY(fit_numeric_fold(x, y, o, train, nt, valid, nv, predicted, means, scales));
      }
      long double error = 0;
      for (size_t i = 0; i < nv; ++i) {
        const double value = GET(y, valid[i]), pred = predicted[i];
        if (!isfinite(value) || !isfinite(pred)) {
          status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR score: nonfinite response/prediction");
          goto done;
        }
        const size_t label = original_rows.size ? datamunge_cvec_sz_get(original_rows, valid[i]) : valid[i];
        result.predictions[next++] = (datamunge_stats_KernelRidgeCVPrediction){c, f, label, value, pred};
        error += powl((long double)value - pred, 2);
      }
      const double rmse = sqrt((double)(error / nv));
      const double loss = rmse * rmse;
      total += loss * nv;
      result.folds[row] = (datamunge_stats_KernelRidgeCVFold){c, f, retained, nv, loss};
      if (!matching) {
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR CV: fold design schema differs from complete design");
        goto done;
      }
    }
    const double loss = (double)(total / n);
    result.mse[c] = loss;
    if (loss < best) {
      best = loss;
      result.best_candidate = c;
    }
  }
  *out = result;
done:
  if (status != DATAMUNGE_OK) datamunge_stats_KernelRidgeCVResult_clear(&result);
  datamunge_free(predicted);
  datamunge_free(slots);
  return status;
}

datamunge_status datamunge_stats_kernel_ridge_wave(datamunge_random_Source* source, double noise_sd,
    datamunge_vec_f64 x, datamunge_vec_f64 y, datamunge_vec_f64 truth,
    datamunge_stats_KernelRidgeWaveDraw draw, void* context) {
  if (x.size < 2 || !isfinite(noise_sd) || noise_sd <= 0 || !has_slots(x, x.size) ||
      !has_slots(y, x.size) || !has_slots(truth, x.size) || (!draw && !source))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "KRR wave: at least two rows and finite positive noise SD required");
  for (size_t i = 0; i < x.size; ++i) {
    double value, noise;
    if (draw) {
      DATAMUNGE_TRY(draw(context, &value, &noise));
    } else {
      DATAMUNGE_TRY(datamunge_random_uniform01(source, &value));
      DATAMUNGE_TRY(datamunge_random_normal_scaled(source, 0, noise_sd, &noise));
    }
    const double signal = sin(2 * acos(-1.) * value);
    *datamunge_vec_f64_at(x, i) = value;
    *datamunge_vec_f64_at(y, i) = signal + noise;
    *datamunge_vec_f64_at(truth, i) = signal;
  }
  return DATAMUNGE_OK;
}

#undef TEXT
#undef GET
#undef MM
#undef CM
#undef MV
#undef CV
#undef TRY
