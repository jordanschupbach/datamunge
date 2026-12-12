/** @file gam.c
 *  @brief Centered additive designs, penalized fitting, and prediction.
 */
#include <datamunge/stats/gam.h>
#include <datamunge/base/alloc.h>
#include <datamunge/fda/pspline.h>
#include <datamunge/linalg/decompositions.h>

#include "../optim/neighborhood_internal.h"

#include <float.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

/** @brief Allocates the centers and, for a spline, its full cubic knot vector. */
static datamunge_status prepare_term(datamunge_stats_GAMTerm* term, size_t basis_size,
    double lower, double upper, size_t offset) {
  term->width = basis_size ? basis_size - 1 : 1;
  term->lower = lower;
  term->upper = upper;
  term->offset = offset;
  term->centers = datamunge_calloc(term->width, sizeof(double));
  if (!term->centers) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: term allocation failed");
  if (!basis_size) return DATAMUNGE_OK;
  DATAMUNGE_TRY(datamunge_fda_bspline_open_uniform_knots(3, basis_size, lower, upper, &term->knots, &term->knot_count));
  size_t checked;
  return datamunge_fda_bspline_basis_check(3, term->knots, term->knot_count, &checked);
}

/** @brief Fills a single clamped spline row or a linearly extrapolated row. */
static datamunge_status design_term_row(const datamunge_stats_GAMTerm* term, double x, double* out) {
  if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: predictors must be finite");
  if (!term->knots) {
    out[0] = x - term->centers[0];
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < term->width; ++i) out[i] = -term->centers[i];
  const datamunge_fda_BSplineBasisView basis = {3, term->knots, term->knot_count, term->width + 1};
  size_t indices[4], count;
  double values[4];
  const double clipped = x < term->lower ? term->lower : (x > term->upper ? term->upper : x);
  DATAMUNGE_TRY(datamunge_fda_bspline_basis_evaluate_point(&basis, clipped, indices, values, &count));
  for (size_t i = 0; i < count; ++i)
    if (indices[i] < term->width) out[indices[i]] += values[i];
  return DATAMUNGE_OK;
}

/** @brief Accumulates basis column means and optionally stores the centered training rows. */
static datamunge_status center_term(datamunge_stats_GAMTerm* term, datamunge_cvec_f64 predictor,
    double* design, size_t columns, double* scratch, long double* sums) {
  memset(sums, 0, term->width * sizeof(*sums));
  for (size_t i = 0; i < predictor.size; ++i) {
    double* row = design ? design + i * columns + term->offset : scratch;
    DATAMUNGE_TRY(design_term_row(term, datamunge_cvec_f64_get(predictor, i), row));
    for (size_t j = 0; j < term->width; ++j) sums[j] += row[j];
  }
  const long double observations = (long double)predictor.size;
  for (size_t j = 0; j < term->width; ++j) {
    term->centers[j] = (double)(sums[j] / observations);
    if (design)
      for (size_t i = 0; i < predictor.size; ++i)
        design[i * columns + term->offset + j] -= term->centers[j];
  }
  return DATAMUNGE_OK;
}

/** @brief Initializes a validated univariate specification and advances the coefficient offset. */
static datamunge_status prepare_main_term(datamunge_stats_GAMTerm* term, datamunge_stats_GAMSmooth smooth,
    datamunge_cvec_f64 predictor, size_t capacity, size_t* offset) {
  if (!isfinite(smooth.lambda) || smooth.lambda < 0 || (smooth.basis_size && smooth.basis_size < 4))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: require a finite nonnegative penalty and cubic basis size >= 4 or 0");
  double lower = datamunge_cvec_f64_get(predictor, 0), upper = lower;
  for (size_t i = 0; i < predictor.size; ++i) {
    const double x = datamunge_cvec_f64_get(predictor, i);
    if (!isfinite(x)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: nonfinite predictor");
    if (x < lower) lower = x;
    if (x >= upper) upper = x;
  }
  if (lower == upper || !isfinite(upper - lower))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: predictor range must be finite and positive");
  const size_t width = smooth.basis_size ? smooth.basis_size - 1 : 1;
  if (width > SIZE_MAX - *offset)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: design width overflows");
  const size_t next = *offset + width;
  if (next > capacity / next || predictor.size > capacity / next)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: design or penalty exceeds storage capacity");
  DATAMUNGE_TRY(prepare_term(term, smooth.basis_size, lower, upper, *offset));
  *offset = next;
  return DATAMUNGE_OK;
}

/** @brief Checks whether two interactions use the same set of distinct predictors. */
static int duplicate_tensor(const datamunge_stats_GAMTensorTerm* current,
    const datamunge_stats_GAMTensorTerm* other) {
  if (current->count != other->count) return 0;
  for (size_t j = 0; j < current->count; ++j) {
    size_t k = 0;
    while (k < other->count && other->predictors[k] != current->predictors[j]) ++k;
    if (k == other->count) return 0;
  }
  return 1;
}

/** @brief Initializes the marginal bases, row-major tensor strides and product center storage. */
static datamunge_status prepare_tensor(datamunge_stats_GAMDesign* design, size_t index,
    const datamunge_stats_GAMTensorSmooth* spec, size_t capacity, size_t* offset) {
  if (!spec->margins || spec->count < 2 || spec->count > design->term_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: a tensor requires at least two distinct predictors");
  datamunge_stats_GAMTensorTerm* term = &design->tensors[index];
  term->count = spec->count;
  term->offset = *offset;
  term->margins = datamunge_calloc(term->count, sizeof(*term->margins));
  term->predictors = datamunge_calloc(term->count, sizeof(*term->predictors));
  term->strides = datamunge_calloc(term->count, sizeof(*term->strides));
  if (!term->margins || !term->predictors || !term->strides)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: tensor margin allocation failed");

  size_t width = 1;
  for (size_t j = 0; j < term->count; ++j) {
    const datamunge_stats_GAMTensorMargin margin = spec->margins[j];
    size_t k = 0;
    while (k < j && term->predictors[k] != margin.predictor) ++k;
    if (margin.predictor >= design->term_count || margin.basis_size < 4 ||
        !isfinite(margin.lambda) || margin.lambda < 0 || k != j)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid tensor predictor, cubic basis size or penalty");
    const size_t reduced = margin.basis_size - 1;
    if (reduced > (capacity - *offset) / width)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: tensor design width exceeds storage capacity");
    width *= reduced;
    const size_t next = *offset + width;
    if (next > capacity / next || design->observations > capacity / next)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: tensor design or penalty exceeds storage capacity");
    const datamunge_stats_GAMTerm* axis = &design->terms[margin.predictor];
    term->predictors[j] = margin.predictor;
    DATAMUNGE_TRY(prepare_term(&term->margins[j], margin.basis_size, axis->lower, axis->upper, 0));
  }
  for (size_t j = 0; j < index; ++j)
    if (duplicate_tensor(term, &design->tensors[j]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: duplicate tensor interaction");
  term->strides[term->count - 1] = 1;
  for (size_t j = term->count - 1; j > 0; --j)
    term->strides[j - 1] = term->strides[j] * term->margins[j].width;
  term->width = width;
  term->centers = datamunge_calloc(width, sizeof(*term->centers));
  if (!term->centers) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: tensor centers allocation failed");
  *offset += width;
  return DATAMUNGE_OK;
}

/** @brief Writes the centered products of the marginal bases at one training observation. */
static datamunge_status design_tensor_row(const datamunge_stats_GAMTensorTerm* term,
    const datamunge_cvec_f64* predictors, const size_t* axes, size_t index, double* scratch, double* out) {
  for (size_t k = 0; k < term->width; ++k) out[k] = 1;
  for (size_t j = 0; j < term->count; ++j) {
    const datamunge_stats_GAMTerm* margin = &term->margins[j];
    DATAMUNGE_TRY(design_term_row(margin, datamunge_cvec_f64_get(predictors[axes ? axes[j] : j], index), scratch));
    for (size_t k = 0; k < term->width; ++k)
      out[k] *= scratch[(k / term->strides[j]) % margin->width];
  }
  for (size_t k = 0; k < term->width; ++k) out[k] -= term->centers[k];
  return DATAMUNGE_OK;
}

/** @brief Writes the reduced second-difference penalty for a univariate spline. */
static datamunge_status univariate_penalty(const datamunge_stats_GAMTerm* term, double lambda,
    double* penalty, size_t columns, double* full) {
  const size_t size = term->width + 1;
  DATAMUNGE_TRY(datamunge_fda_pspline_penalty_matrix(size, 2, full));
  /* The last coefficient is fixed at zero because the intercept absorbs a constant spline. */
  for (size_t j = 0; j < term->width; ++j)
    for (size_t k = 0; k < term->width; ++k)
      penalty[(term->offset + j) * columns + term->offset + k] = lambda * full[j * size + k];
  return DATAMUNGE_OK;
}

/** @brief Difference penalty and Gram of the centering transformation of a tensor margin. */
typedef struct MarginPenalty {
  double* difference; /**< Full second-difference penalty. */
  double* metric;     /**< Centering metric of the retained basis. */
} MarginPenalty;

/** @brief Computes each marginal factor and writes their sum of Kronecker products. */
static datamunge_status tensor_penalty(const datamunge_stats_GAMTensorTerm* term,
    const datamunge_stats_GAMTensorSmooth* spec, double* out, size_t columns) {
  MarginPenalty* factors = datamunge_calloc(term->count, sizeof(*factors));
  if (!factors) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: tensor penalty factors allocation failed");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t axis = 0; axis < term->count; ++axis) {
    const datamunge_stats_GAMTerm* margin = &term->margins[axis];
    const size_t reduced = margin->width, size = reduced + 1;
    factors[axis].difference = datamunge_calloc(size * size, sizeof(double));
    factors[axis].metric = datamunge_calloc(reduced * reduced, sizeof(double));
    if (!factors[axis].difference || !factors[axis].metric) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: tensor penalty matrix allocation failed");
      break;
    }
    status = datamunge_fda_pspline_penalty_matrix(size, 2, factors[axis].difference);
    if (status != DATAMUNGE_OK) break;
    /* Centering applies T = [I;0] - 1*m'. The second differences kill constants. */
    for (size_t j = 0; j < reduced; ++j)
      for (size_t k = 0; k < reduced; ++k) {
        const double mj = margin->centers[j], mk = margin->centers[k];
        factors[axis].metric[j * reduced + k] = (j == k ? 1. : 0.) - mj - mk + size * mj * mk;
      }
  }
  if (status == DATAMUNGE_OK) {
    for (size_t j = 0; j < term->width; ++j) {
      for (size_t k = 0; k <= j; ++k) {
        long double entry = 0, metric_product = 1;
        for (size_t axis = 0; axis < term->count; ++axis) {
          const size_t reduced = term->margins[axis].width;
          const size_t a = (j / term->strides[axis]) % reduced, b = (k / term->strides[axis]) % reduced;
          const double metric = factors[axis].metric[a * reduced + b];
          const long double lambda = spec->margins[axis].lambda;
          entry = entry * metric + metric_product * lambda * factors[axis].difference[a * (reduced + 1) + b];
          metric_product *= metric;
        }
        const size_t r = term->offset + j, c = term->offset + k;
        out[r * columns + c] = out[c * columns + r] = (double)entry;
      }
    }
  }
  for (size_t axis = 0; axis < term->count; ++axis) {
    datamunge_free(factors[axis].metric);
    datamunge_free(factors[axis].difference);
  }
  datamunge_free(factors);
  return status;
}

/** @brief Fills the centered basis columns and penalty using reusable design scratch. */
static datamunge_status fill_design(datamunge_stats_GAMDesign* design, const datamunge_cvec_f64* predictors,
    const datamunge_stats_GAMSmooth* smooths, const datamunge_stats_GAMTensorSmooth* tensors,
    double* scratch, long double* sums) {
  const size_t n = design->observations, p = design->columns;
  for (size_t j = 0; j < design->term_count; ++j) {
    datamunge_stats_GAMTerm* term = &design->terms[j];
    DATAMUNGE_TRY(center_term(term, predictors[j], design->matrix, p, scratch, sums));
    if (term->knots)
      DATAMUNGE_TRY(univariate_penalty(term, smooths ? smooths[j].lambda : 1., design->penalty, p, scratch));
  }
  for (size_t j = 0; j < design->tensor_count; ++j) {
    datamunge_stats_GAMTensorTerm* tensor = &design->tensors[j];
    for (size_t k = 0; k < tensor->count; ++k)
      DATAMUNGE_TRY(center_term(&tensor->margins[k], predictors[tensor->predictors[k]], NULL, p, scratch, sums));
    memset(sums, 0, tensor->width * sizeof(*sums));
    for (size_t i = 0; i < n; ++i) {
      double* row = design->matrix + i * p + tensor->offset;
      DATAMUNGE_TRY(design_tensor_row(tensor, predictors, tensor->predictors, i, scratch, row));
      for (size_t k = 0; k < tensor->width; ++k) sums[k] += row[k];
    }
    const long double observations = (long double)n;
    for (size_t k = 0; k < tensor->width; ++k) {
      tensor->centers[k] = (double)(sums[k] / observations);
      for (size_t i = 0; i < n; ++i)
        design->matrix[i * p + tensor->offset + k] -= tensor->centers[k];
    }
    DATAMUNGE_TRY(tensor_penalty(tensor, &tensors[j], design->penalty, p));
  }
  return DATAMUNGE_OK;
}

/** @brief Creates the numeric arrays and configures the intercept and optional group columns. */
static datamunge_status build_design(datamunge_stats_GAMDesign* design, const datamunge_cvec_f64* predictors,
    const datamunge_stats_GAMSmooth* smooths, const datamunge_stats_GAMTensorSmooth* tensors,
    datamunge_cvec_sz groups, size_t group_count, double group_penalty) {
  const size_t capacity = PTRDIFF_MAX / sizeof(double), n = design->observations;
  size_t fixed = 1, scratch_size = 1, sum_size = 1;
  for (size_t j = 0; j < design->term_count; ++j) {
    const datamunge_stats_GAMSmooth spec = smooths ? smooths[j] : (datamunge_stats_GAMSmooth){8, 1};
    DATAMUNGE_TRY(prepare_main_term(&design->terms[j], spec, predictors[j], capacity, &fixed));
    const size_t width = design->terms[j].width;
    if (width > sum_size) sum_size = width;
    if (spec.basis_size * spec.basis_size > scratch_size) scratch_size = spec.basis_size * spec.basis_size;
  }
  for (size_t j = 0; j < design->tensor_count; ++j) {
    DATAMUNGE_TRY(prepare_tensor(design, j, &tensors[j], capacity, &fixed));
    const size_t width = design->tensors[j].width;
    if (width > sum_size) sum_size = width;
    if (width > scratch_size) scratch_size = width;
  }
  if (group_count > SIZE_MAX - fixed)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: design width overflows");
  const size_t p = fixed + group_count;
  if (p > capacity / p || n > capacity / p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: design or penalty exceeds storage capacity");
  design->columns = p;
  design->matrix = datamunge_calloc(n * p, sizeof(double));
  design->penalty = datamunge_calloc(p * p, sizeof(double));
  double* scratch = datamunge_calloc(scratch_size, sizeof(*scratch));
  long double* sums = datamunge_calloc(sum_size, sizeof(*sums));
  datamunge_status status;
  if (!design->matrix || !design->penalty || !scratch || !sums) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: design workspace allocation failed");
  } else {
    for (size_t i = 0; i < n; ++i) {
      design->matrix[i * p] = 1;
      if (group_count) design->matrix[i * p + fixed + datamunge_cvec_sz_get(groups, i)] = 1;
    }
    for (size_t j = fixed; j < p; ++j) design->penalty[j * p + j] = group_penalty;
    status = fill_design(design, predictors, smooths, tensors, scratch, sums);
  }
  datamunge_free(sums);
  datamunge_free(scratch);
  return status;
}

/** @brief Releases the allocations shared by main and marginal term metadata. */
static void clear_term(datamunge_stats_GAMTerm* term) {
  datamunge_free(term->centers);
  datamunge_free(term->knots);
}

void datamunge_stats_GAMDesign_clear(datamunge_stats_GAMDesign* design) {
  if (!design) return;
  if (design->terms)
    for (size_t j = 0; j < design->term_count; ++j) clear_term(&design->terms[j]);
  if (design->tensors)
    for (size_t j = 0; j < design->tensor_count; ++j) {
      datamunge_stats_GAMTensorTerm* tensor = &design->tensors[j];
      if (tensor->margins)
        for (size_t k = 0; k < tensor->count; ++k) clear_term(&tensor->margins[k]);
      datamunge_free(tensor->margins);
      datamunge_free(tensor->predictors);
      datamunge_free(tensor->strides);
      datamunge_free(tensor->centers);
    }
  datamunge_free(design->terms);
  datamunge_free(design->tensors);
  datamunge_free(design->matrix);
  datamunge_free(design->penalty);
  *design = (datamunge_stats_GAMDesign){0};
}

datamunge_status datamunge_stats_gam_prepare_design(const datamunge_cvec_f64* predictors,
    size_t count, const datamunge_stats_GAMSmooth* smooths, const datamunge_stats_GAMTensorSmooth* tensors,
    size_t tensor_count, datamunge_cvec_sz groups, size_t group_count, double group_penalty,
    datamunge_stats_GAMDesign* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: missing design output");
  *out = (datamunge_stats_GAMDesign){0};
  if (!predictors || !count || !predictors[0].size || (tensor_count && !tensors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid data shape, smooth configuration or solver controls");
  const size_t n = predictors[0].size;
  for (size_t j = 0; j < count; ++j)
    if (!predictors[j].data || predictors[j].size != n)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: predictor columns must be rectangular");
  if ((group_count && (!groups.data || groups.size != n || !isfinite(group_penalty) || group_penalty <= 0)) ||
      (!group_count && groups.size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: invalid design group assignment or penalty");
  for (size_t i = 0; i < groups.size; ++i)
    if (datamunge_cvec_sz_get(groups, i) >= group_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: invalid design group assignment or penalty");

  datamunge_stats_GAMDesign design = {.observations = n, .term_count = count, .tensor_count = tensor_count,
      .terms = datamunge_calloc(count, sizeof(*design.terms)),
      .tensors = tensor_count ? datamunge_calloc(tensor_count, sizeof(*design.tensors)) : NULL};
  datamunge_status status;
  if (!design.terms || (tensor_count && !design.tensors))
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: design metadata allocation failed");
  else
    status = build_design(&design, predictors, smooths, tensors, groups, group_count, group_penalty);
  if (status == DATAMUNGE_OK) *out = design;
  else datamunge_stats_GAMDesign_clear(&design);
  return status;
}

/** @brief One candidate iterate and its two objective values. */
typedef struct Iterate {
  double* eta;            /**< Link-scale fitted values. */
  double* mu;             /**< Response-scale fitted values. */
  double deviance;        /**< Unpenalized deviance. */
  long double objective; /**< Deviance plus the quadratic penalty. */
} Iterate;

/** @brief Borrowed model inputs and reusable working least-squares buffers. */
typedef struct Work {
  datamunge_cmat_f64 design;         /**< Prepared predictor rows. */
  datamunge_cmat_f64 penalty;        /**< Symmetric coefficient penalty. */
  datamunge_cvec_f64 response;       /**< Training outcomes. */
  datamunge_stats_GLMFamily family; /**< Validated family. */
  long double* gram;                /**< Lower triangle of the weighted cross-product. */
  long double* scaled;              /**< Equilibrated penalized cross-product. */
  long double* factor;              /**< Cholesky factor of the equilibrated system. */
  long double* scales;              /**< Positive diagonal scales. */
  long double* rhs;                 /**< Working response product or inverse-column RHS. */
  long double* solved;              /**< Equilibrated coefficient or inverse-column solution. */
} Work;

datamunge_status datamunge_stats_gam_initial_intercept(datamunge_cvec_f64 response, int family, double* out) {
  if ((unsigned)family > DATAMUNGE_STATS_GLM_GAMMA)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: unknown family");
  if (!response.size || !response.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid data shape, smooth configuration or solver controls");
  long double total = 0;
  for (size_t i = 0; i < response.size; ++i) {
    const double value = datamunge_cvec_f64_get(response, i);
    DATAMUNGE_TRY(datamunge_stats_glm_validate_response((datamunge_stats_GLMFamily)family, value));
    total += value;
  }
  const long double rows = (long double)response.size;
  const double mean = (double)(total / rows);
  if ((family != DATAMUNGE_STATS_GLM_GAUSSIAN && mean <= 0) ||
      (family == DATAMUNGE_STATS_GLM_BINOMIAL && mean >= 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: response mean lies on the family boundary");
  DATAMUNGE_TRY(datamunge_stats_glm_link((datamunge_stats_GLMFamily)family, mean, DATAMUNGE_STATS_GLM_LOGIT, out));
  if (!isfinite(*out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: nonfinite initial intercept");
  return DATAMUNGE_OK;
}

/** @brief Checks that the linear predictor and mean belong to the response family. */
static int valid_mean(datamunge_stats_GLMFamily family, double eta, double mu) {
  return isfinite(eta) && isfinite(mu) && (family == DATAMUNGE_STATS_GLM_GAUSSIAN || mu > 0) &&
      (family != DATAMUNGE_STATS_GLM_GAMMA || eta > 0);
}

/** @brief Evaluates a fitted state without changing the preceding accepted iterate. */
static void evaluate(const Work* w, const double* beta, Iterate* state) {
  const size_t p = w->design.cols;
  state->deviance = 0;
  for (size_t i = 0; i < w->design.rows; ++i) {
    long double eta = 0;
    for (size_t j = 0; j < p; ++j)
      eta += (long double)datamunge_cmat_f64_get(w->design, i, j) * beta[j];
    state->eta[i] = (double)eta;
    const double mu = datamunge_stats_glm_inverse_link(w->family, state->eta[i], DATAMUNGE_STATS_GLM_LOGIT);
    state->mu[i] = mu;
    if (!valid_mean(w->family, state->eta[i], mu)) {
      state->objective = INFINITY;
      return;
    }
    state->deviance += datamunge_stats_glm_unit_deviance(w->family, datamunge_cvec_f64_get(w->response, i), mu);
  }
  state->objective = state->deviance;
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k < p; ++k)
      state->objective += (long double)beta[j] * datamunge_cmat_f64_get(w->penalty, j, k) * beta[k];
}

/** @brief Forms the weighted Gram, and optionally the link-scale working response product. */
static datamunge_status cross_products(const Work* w, const Iterate* state, int fit) {
  const size_t p = w->design.cols;
  memset(w->gram, 0, p * p * sizeof(long double));
  if (fit) memset(w->rhs, 0, p * sizeof(long double));
  for (size_t i = 0; i < w->design.rows; ++i) {
    const double mu = state->mu[i];
    const long double derivative = datamunge_stats_glm_link_derivative(w->family, mu);
    const long double variance = datamunge_stats_glm_variance(w->family, mu);
    const long double inverse = 1.L / derivative;
    const long double slope_weight = inverse / derivative;
    const long double weight = slope_weight / variance;
    long double z = 0;
    if (fit) {
      z = state->eta[i] + ((long double)datamunge_cvec_f64_get(w->response, i) - mu) * derivative;
      if (!(weight > 0) || !isfinite(weight) || !isfinite(z))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: invalid IRLS working response or weight");
    }
    for (size_t j = 0; j < p; ++j) {
      const long double weighted = weight * datamunge_cmat_f64_get(w->design, i, j);
      if (weighted == 0) continue;
      if (fit) w->rhs[j] += weighted * z;
      for (size_t k = 0; k <= j; ++k)
        w->gram[j * p + k] += weighted * datamunge_cmat_f64_get(w->design, i, k);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Factors the equilibrated penalized Gram without losing its unscaled entries. */
static datamunge_status equilibrate(const Work* w, int fit) {
  const size_t p = w->design.cols;
  for (size_t j = 0; j < p; ++j) {
    const long double diagonal = w->gram[j * p + j] + datamunge_cmat_f64_get(w->penalty, j, j);
    if (fit && (!(diagonal > 0) || !isfinite(diagonal)))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: unidentifiable or nonfinite design");
    w->scales[j] = sqrtl(diagonal);
  }
  for (size_t j = 0; j < p; ++j)
    for (size_t k = 0; k <= j; ++k) {
      const long double entry = w->gram[j * p + k] + datamunge_cmat_f64_get(w->penalty, j, k);
      const long double scaled = entry / w->scales[j];
      w->scaled[j * p + k] = scaled / w->scales[k];
    }
  int ok;
  DATAMUNGE_TRY(datamunge_linalg_cholesky_ld(datamunge_cmat_ld_of(w->scaled, p, p),
      datamunge_mat_ld_of(w->factor, p, p), &ok));
  if (!ok)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, fit ? "GAM: penalized design is rank deficient"
        : "GAM: penalized information is not positive definite");
  if (fit)
    for (size_t j = 0; j < p; ++j)
      if (!(w->factor[j * p + j] > sqrtl(LDBL_EPSILON)))
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: penalized design is numerically rank deficient");
  return DATAMUNGE_OK;
}

/** @brief Solves the equilibrated system for its current right hand side. */
static datamunge_status solve(const Work* w) {
  const size_t p = w->design.cols;
  return datamunge_linalg_CholeskyDecomposition_solve_ld(datamunge_cmat_ld_of(w->factor, p, p), 1,
      datamunge_cvec_ld_of(w->rhs, p), datamunge_vec_ld_of(w->solved, p));
}

/** @brief Fits one unconstrained penalized working model. */
static datamunge_status propose(const Work* w, const Iterate* state, double* beta) {
  DATAMUNGE_TRY(cross_products(w, state, 1));
  DATAMUNGE_TRY(equilibrate(w, 1));
  for (size_t j = 0; j < w->design.cols; ++j) w->rhs[j] /= w->scales[j];
  DATAMUNGE_TRY(solve(w));
  for (size_t j = 0; j < w->design.cols; ++j) {
    beta[j] = (double)(w->solved[j] / w->scales[j]);
    if (!isfinite(beta[j]))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: nonfinite coefficient");
  }
  return DATAMUNGE_OK;
}

/** @brief Updates the coefficients and keeps the last accepted unpenalized deviance. */
static datamunge_status irls(const Work* w, size_t max_iter, double tolerance, Iterate* state,
    Iterate* trial, double* proposed, double* candidate, datamunge_stats_GAMFit* result) {
  const size_t p = w->design.cols;
  evaluate(w, result->coefficients, state);
  if (!isfinite(state->objective))
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: invalid starting objective");
  for (size_t iter = 0; iter < max_iter; ++iter) {
    DATAMUNGE_TRY(propose(w, state, proposed));
    double change = 0;
    for (size_t j = 0; j < p; ++j) {
      const double relative = fabs(proposed[j] - result->coefficients[j]) / (1 + fabs(proposed[j]));
      if (relative > change) change = relative;
      candidate[j] = proposed[j];
    }
    evaluate(w, candidate, trial);
    const long double objective_limit = state->objective + 1e-12L * (1 + fabsl(state->objective));
    for (double step = .5; !(trial->objective <= objective_limit); step *= .5) {
      if (step < 1e-12)
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: could not find a decreasing IRLS update");
      for (size_t j = 0; j < p; ++j)
        candidate[j] = nb_lerp(result->coefficients[j], proposed[j], step);
      evaluate(w, candidate, trial);
    }
    memcpy(result->coefficients, candidate, p * sizeof(double));
    const Iterate previous = *state;
    *state = *trial;
    *trial = previous;
    ++result->iterations;
    if (change < tolerance) {
      result->converged = 1;
      break;
    }
  }
  result->deviance = state->deviance;
  return DATAMUNGE_OK;
}

/** @brief Computes unscaled inverse information, effective degrees of freedom and covariance. */
static datamunge_status infer(const Work* w, const Iterate* state, datamunge_stats_GAMFit* result) {
  const size_t p = w->design.cols, n = w->design.rows;
  DATAMUNGE_TRY(cross_products(w, state, 0));
  DATAMUNGE_TRY(equilibrate(w, 0));
  for (size_t c = 0; c < p; ++c) {
    memset(w->rhs, 0, p * sizeof(long double));
    w->rhs[c] = 1;
    DATAMUNGE_TRY(solve(w));
    for (size_t r = 0; r < p; ++r) {
      const long double inverse = w->solved[r] / w->scales[r];
      result->covariance[r * p + c] = (double)(inverse / w->scales[c]);
    }
  }
  double total_edf = 0;
  for (size_t j = 0; j < p; ++j) {
    for (size_t k = 0; k < p; ++k) {
      const double gram = (double)w->gram[k < j ? j * p + k : k * p + j];
      result->edf[j] += result->covariance[j * p + k] * gram;
    }
    total_edf += result->edf[j];
  }
  result->dispersion = 1;
  if (w->family == DATAMUNGE_STATS_GLM_GAUSSIAN || w->family == DATAMUNGE_STATS_GLM_GAMMA) {
    double pearson = 0;
    for (size_t i = 0; i < n; ++i) {
      const double residual = datamunge_cvec_f64_get(w->response, i) - state->mu[i];
      pearson += residual * residual / datamunge_stats_glm_variance(w->family, state->mu[i]);
    }
    const double residual_df = (double)n - total_edf;
    result->dispersion = residual_df > 0 ? pearson / residual_df : fabs(NAN);
  }
  for (size_t j = 0; j < p * p; ++j) result->covariance[j] = result->dispersion * result->covariance[j];
  memcpy(result->eta, state->eta, n * sizeof(double));
  memcpy(result->fitted, state->mu, n * sizeof(double));
  return DATAMUNGE_OK;
}

void datamunge_stats_GAMFit_clear(datamunge_stats_GAMFit* fit) {
  if (!fit) return;
  datamunge_free(fit->coefficients);
  datamunge_free(fit->eta);
  datamunge_free(fit->covariance);
  *fit = (datamunge_stats_GAMFit){0};
}

datamunge_status datamunge_stats_gam_fit_design(datamunge_cmat_f64 design, datamunge_cmat_f64 penalty,
    datamunge_cvec_f64 response, int family, size_t max_iter, double tolerance, datamunge_stats_GAMFit* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: missing fit output");
  *out = (datamunge_stats_GAMFit){0};
  const size_t n = design.rows, p = design.cols;
  if (!n || !p || !design.data || !penalty.data || penalty.rows != p || penalty.cols != p ||
      response.size != n || !max_iter || !(tolerance > 0) || !isfinite(tolerance))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid data shape, smooth configuration or solver controls");
  if (p > SIZE_MAX / p)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: design or penalty exceeds storage capacity");
  double start;
  DATAMUNGE_TRY(datamunge_stats_gam_initial_intercept(response, family, &start));
  const size_t pp = p * p;
  double* updates = datamunge_calloc(p, 2 * sizeof(double));
  double* states = datamunge_calloc(n, 4 * sizeof(double));
  long double* matrices = datamunge_calloc(pp, 3 * sizeof(long double));
  long double* vectors = datamunge_calloc(p, 3 * sizeof(long double));
  datamunge_stats_GAMFit fit = {.observations = n, .columns = p,
      .coefficients = datamunge_calloc(p, 2 * sizeof(double)), .eta = datamunge_calloc(n, 2 * sizeof(double)),
      .covariance = datamunge_calloc(pp, sizeof(double))};
  datamunge_status status;
  if (!updates || !states || !matrices || !vectors || !fit.coefficients || !fit.eta || !fit.covariance) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: fit workspace allocation failed");
  } else {
    fit.edf = fit.coefficients + p;
    fit.fitted = fit.eta + n;
    fit.coefficients[0] = start;
    const Work work = {design, penalty, response, (datamunge_stats_GLMFamily)family,
        matrices, matrices + pp, matrices + 2 * pp, vectors, vectors + p, vectors + 2 * p};
    Iterate state = {.eta = states, .mu = states + n};
    Iterate trial = {.eta = states + 2 * n, .mu = states + 3 * n};
    status = irls(&work, max_iter, tolerance, &state, &trial, updates, updates + p, &fit);
    if (status == DATAMUNGE_OK) status = infer(&work, &state, &fit);
  }
  datamunge_free(vectors);
  datamunge_free(matrices);
  datamunge_free(states);
  datamunge_free(updates);
  if (status == DATAMUNGE_OK) *out = fit;
  else datamunge_stats_GAMFit_clear(&fit);
  return status;
}

datamunge_status datamunge_stats_gam_residuals(int family, datamunge_cvec_f64 response,
    datamunge_cvec_f64 fitted, datamunge_vec_f64* working, datamunge_vec_f64* deviance) {
  if ((unsigned)family > DATAMUNGE_STATS_GLM_GAMMA)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: unknown family");
  const size_t n = response.size;
  if (fitted.size != n || (n && (!response.data || !fitted.data)) ||
      (working && (working->size != n || (n && !working->data))) ||
      (deviance && (deviance->size != n || (n && !deviance->data))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid residual dimensions");
  const datamunge_stats_GLMFamily f = (datamunge_stats_GLMFamily)family;
  for (size_t i = 0; i < n; ++i) {
    const double y = datamunge_cvec_f64_get(response, i), mu = datamunge_cvec_f64_get(fitted, i);
    if (working) *datamunge_vec_f64_at(*working, i) = (y - mu) * datamunge_stats_glm_link_derivative(f, mu);
    if (deviance) {
      const double d = datamunge_stats_glm_unit_deviance(f, y, mu);
      *datamunge_vec_f64_at(*deviance, i) = (y >= mu ? 1. : -1.) * sqrt(d > 0 ? d : 0.);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Compares possibly non-terminated labels by byte value. */
static int compare_label(const void* first, const void* second) {
  const datamunge_text a = *(const datamunge_text*)first, b = *(const datamunge_text*)second;
  const size_t shared = a.size < b.size ? a.size : b.size;
  const int order = shared ? memcmp(a.data, b.data, shared) : 0;
  return order ? order : (a.size > b.size) - (a.size < b.size);
}

/** @brief Finds the first training level at or after the query label. */
static size_t find_level(const datamunge_text* levels, size_t count, datamunge_text query) {
  size_t low = 0, high = count;
  while (low < high) {
    const size_t middle = low + (high - low) / 2;
    if (compare_label(&levels[middle], &query) < 0) low = middle + 1;
    else high = middle;
  }
  return low;
}

void datamunge_stats_GAMGroups_clear(datamunge_stats_GAMGroups* groups) {
  if (!groups) return;
  datamunge_free(groups->levels);
  datamunge_free(groups->ids);
  *groups = (datamunge_stats_GAMGroups){0};
}

datamunge_status datamunge_stats_gam_encode_groups(const datamunge_text* labels, size_t count,
    datamunge_stats_GAMGroups* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: missing group index output");
  *out = (datamunge_stats_GAMGroups){0};
  if (!count) return DATAMUNGE_OK;
  if (!labels) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: invalid group labels");
  for (size_t i = 0; i < count; ++i)
    if (!labels[i].data || !labels[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: need at least two distinct nonempty group labels");
  datamunge_stats_GAMGroups groups = {
      .levels = datamunge_calloc(count, sizeof(*groups.levels)), .ids = datamunge_calloc(count, sizeof(*groups.ids))};
  if (!groups.levels || !groups.ids) {
    datamunge_stats_GAMGroups_clear(&groups);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "GAMM: group index allocation failed");
  }
  memcpy(groups.levels, labels, count * sizeof(*labels));
  qsort(groups.levels, count, sizeof(*groups.levels), compare_label);
  groups.count = 1;
  for (size_t i = 1; i < count; ++i)
    if (compare_label(&groups.levels[i], &groups.levels[groups.count - 1]) != 0)
      groups.levels[groups.count++] = groups.levels[i];
  if (groups.count < 2) {
    datamunge_stats_GAMGroups_clear(&groups);
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: need at least two distinct nonempty group labels");
  }
  for (size_t i = 0; i < count; ++i) groups.ids[i] = find_level(groups.levels, groups.count, labels[i]);
  *out = groups;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gam_group_penalty(size_t label_count, size_t observations,
    int family, double sd, double dispersion, double* out) {
  if (!out || !label_count || label_count != observations || !(sd > 0) || !isfinite(sd) ||
      !(dispersion > 0) || !isfinite(dispersion) ||
      ((family == DATAMUNGE_STATS_GLM_BINOMIAL || family == DATAMUNGE_STATS_GLM_POISSON) && dispersion != 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: invalid group labels, random-intercept SD or dispersion");
  const long double spread = sd;
  const long double scale = dispersion;
  const long double scaled = scale / spread;
  const double penalty = (double)(scaled / spread);
  if (!(penalty > 0) || !isfinite(penalty))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: random-intercept penalty outside finite range");
  *out = penalty;
  return DATAMUNGE_OK;
}

/** @brief Checks query dimensions and returns the common number of rows. */
static datamunge_status query_size(const datamunge_cvec_f64* columns, size_t count, size_t expected, size_t* rows) {
  if (!columns || !count || count != expected)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: predictor column count does not match the model");
  *rows = columns[0].size;
  for (size_t j = 0; j < count; ++j)
    if (columns[j].size != *rows || (*rows && !columns[j].data))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: predictor columns must be rectangular");
  return DATAMUNGE_OK;
}

/** @brief Forms a link-scale contribution with the original long-double accumulation order. */
static double component_value(const double* row, size_t width, size_t offset, datamunge_cvec_f64 coefficients) {
  long double value = 0;
  for (size_t j = 0; j < width; ++j)
    value += (long double)row[j] * datamunge_cvec_f64_get(coefficients, offset + j);
  return (double)value;
}

/** @brief Fills an output with the link-scale contribution from one term. */
static datamunge_status smooth_values(const datamunge_stats_GAMTerm* term, datamunge_cvec_f64 coefficients,
    datamunge_cvec_f64 x, datamunge_vec_f64 out, double* row) {
  for (size_t i = 0; i < x.size; ++i) {
    DATAMUNGE_TRY(design_term_row(term, datamunge_cvec_f64_get(x, i), row));
    const double value = component_value(row, term->width, term->offset, coefficients);
    if (!isfinite(value)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: term contribution overflows");
    *datamunge_vec_f64_at(out, i) = value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gam_smooth(const datamunge_stats_GAMDesign* design, size_t term,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 x, datamunge_vec_f64 out) {
  if (!design || term >= design->term_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid term index");
  if (!coefficients.data || coefficients.size != design->columns || x.size != out.size ||
      (x.size && (!x.data || !out.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid smooth dimensions");
  if (!x.size) return DATAMUNGE_OK;
  double* row = datamunge_calloc(design->terms[term].width, sizeof(*row));
  if (!row) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: smooth workspace allocation failed");
  const datamunge_status status = smooth_values(&design->terms[term], coefficients, x, out, row);
  datamunge_free(row);
  return status;
}

datamunge_status datamunge_stats_gam_smooth_se(const datamunge_stats_GAMDesign* design, size_t term,
    datamunge_cmat_f64 covariance, datamunge_cvec_f64 x, datamunge_vec_f64 out) {
  if (!design || term >= design->term_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid term index");
  if (!covariance.data || covariance.rows != design->columns || covariance.cols != design->columns ||
      x.size != out.size || (x.size && (!x.data || !out.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid smooth dimensions");
  if (!x.size) return DATAMUNGE_OK;
  const datamunge_stats_GAMTerm* stored = &design->terms[term];
  double* row = datamunge_calloc(stored->width, sizeof(*row));
  if (!row) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: smooth workspace allocation failed");
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < x.size; ++i) {
    status = design_term_row(stored, datamunge_cvec_f64_get(x, i), row);
    if (status != DATAMUNGE_OK) break;
    long double variance = 0;
    for (size_t j = 0; j < stored->width; ++j)
      for (size_t k = 0; k < stored->width; ++k)
        variance += (long double)row[j] * datamunge_cmat_f64_get(covariance, stored->offset + j, stored->offset + k) * row[k];
    *datamunge_vec_f64_at(out, i) = sqrt((double)(variance < 0 ? 0.L : variance));
  }
  datamunge_free(row);
  return status;
}

/** @brief Fills an output with one interaction's link-scale contributions. */
static datamunge_status tensor_values(const datamunge_stats_GAMTensorTerm* term, datamunge_cvec_f64 coefficients,
    const datamunge_cvec_f64* columns, const size_t* axes, datamunge_vec_f64 out, double* scratch) {
  double* row = scratch + term->width;
  for (size_t i = 0; i < out.size; ++i) {
    DATAMUNGE_TRY(design_tensor_row(term, columns, axes, i, scratch, row));
    const double value = component_value(row, term->width, term->offset, coefficients);
    if (!isfinite(value)) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: tensor contribution overflows");
    *datamunge_vec_f64_at(out, i) = value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gam_tensor_smooth(const datamunge_stats_GAMDesign* design,
    size_t tensor, datamunge_cvec_f64 coefficients, const datamunge_cvec_f64* coordinates, size_t count,
    datamunge_vec_f64 out) {
  if (!design || tensor >= design->tensor_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid tensor index");
  const datamunge_stats_GAMTensorTerm* term = &design->tensors[tensor];
  size_t n = 0;
  DATAMUNGE_TRY(query_size(coordinates, count, term->count, &n));
  if (!coefficients.data || coefficients.size != design->columns || out.size != n || (n && !out.data))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid tensor dimensions");
  if (!n) return DATAMUNGE_OK;
  double* scratch = datamunge_calloc(term->width, 2 * sizeof(*scratch));
  if (!scratch) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: tensor workspace allocation failed");
  const datamunge_status status = tensor_values(term, coefficients, coordinates, NULL, out, scratch);
  datamunge_free(scratch);
  return status;
}

/** @brief Accumulates components in term order before applying group modes. */
static datamunge_status accumulate_prediction(const datamunge_stats_GAMDesign* design, datamunge_cvec_f64 coefficients,
    const datamunge_cvec_f64* predictors, datamunge_vec_f64 component, double* scratch, long double* eta) {
  for (size_t i = 0; i < component.size; ++i) eta[i] = datamunge_cvec_f64_get(coefficients, 0);
  for (size_t j = 0; j < design->term_count; ++j) {
    DATAMUNGE_TRY(smooth_values(&design->terms[j], coefficients, predictors[j], component, scratch));
    for (size_t i = 0; i < component.size; ++i) eta[i] += component.data[i];
  }
  for (size_t j = 0; j < design->tensor_count; ++j) {
    const datamunge_stats_GAMTensorTerm* term = &design->tensors[j];
    DATAMUNGE_TRY(tensor_values(term, coefficients, predictors, term->predictors, component, scratch));
    for (size_t i = 0; i < component.size; ++i) eta[i] += component.data[i];
  }
  return DATAMUNGE_OK;
}

/** @brief Applies known group modes, then the inverse family link. */
static datamunge_status prediction_means(datamunge_stats_GLMFamily family, datamunge_cvec_f64 coefficients,
    const datamunge_text* labels, const datamunge_text* levels, size_t level_count, datamunge_vec_f64 out,
    const long double* eta) {
  for (size_t i = 0; i < out.size; ++i) {
    long double value = eta[i];
    if (labels) {
      if (!labels[i].data || !labels[i].size)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAMM: empty prediction label");
      const size_t index = find_level(levels, level_count, labels[i]);
      if (index != level_count && compare_label(&levels[index], &labels[i]) == 0)
        value += datamunge_cvec_f64_get(coefficients, coefficients.size - level_count + index);
    }
    const double linear = (double)value;
    const double mean = datamunge_stats_glm_inverse_link(family, linear, DATAMUNGE_STATS_GLM_LOGIT);
    if (!valid_mean(family, linear, mean))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "GAM: prediction outside family domain");
    *datamunge_vec_f64_at(out, i) = mean;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gam_predict(const datamunge_stats_GAMDesign* design, int family,
    datamunge_cvec_f64 coefficients, const datamunge_cvec_f64* predictors, size_t count,
    const datamunge_text* labels, size_t label_count, const datamunge_text* levels, size_t level_count,
    datamunge_vec_f64 out) {
  size_t n = 0;
  DATAMUNGE_TRY(query_size(predictors, count, design ? design->term_count : 0, &n));
  if (label_count && (!labels || label_count != n || !level_count))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid prediction group labels");
  const datamunge_stats_GAMTerm* last_term = &design->terms[count - 1];
  size_t fixed = last_term->offset + last_term->width;
  if (design->tensor_count) {
    const datamunge_stats_GAMTensorTerm* last_tensor = &design->tensors[design->tensor_count - 1];
    fixed = last_tensor->offset + last_tensor->width;
  }
  if ((unsigned)family > DATAMUNGE_STATS_GLM_GAMMA || !coefficients.data || coefficients.size != design->columns ||
      out.size != n || (n && !out.data) || (label_count && (!levels || level_count != design->columns - fixed)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid prediction dimensions, levels or family");
  if (label_count)
    for (size_t j = 0; j < level_count; ++j)
      if (!levels[j].data || !levels[j].size)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid prediction dimensions, levels or family");
  if (!n) return DATAMUNGE_OK;
  size_t width = 1;
  for (size_t j = 0; j < count; ++j)
    if (design->terms[j].width > width) width = design->terms[j].width;
  for (size_t j = 0; j < design->tensor_count; ++j)
    if (2 * design->tensors[j].width > width) width = 2 * design->tensors[j].width;
  double* scratch = datamunge_calloc(width, sizeof(*scratch));
  double* work = datamunge_calloc(n, sizeof(*work));
  long double* eta = datamunge_calloc(n, sizeof(*eta));
  datamunge_status status;
  if (!scratch || !work || !eta) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: prediction workspace allocation failed");
  } else {
    status = accumulate_prediction(design, coefficients, predictors, datamunge_vec_f64_of(work, n), scratch, eta);
    if (status == DATAMUNGE_OK)
      status = prediction_means((datamunge_stats_GLMFamily)family, coefficients, label_count ? labels : NULL,
          levels, level_count, out, eta);
  }
  datamunge_free(eta);
  datamunge_free(work);
  datamunge_free(scratch);
  return status;
}

double datamunge_stats_gam_edf(datamunge_cvec_f64 edf) {
  double total = 0;
  for (size_t j = 0; j < edf.size; ++j) total += datamunge_cvec_f64_get(edf, j);
  return total;
}

/** @brief Writes the curve and its labels into an editable plot. */
static datamunge_status smooth_plot_layers(datamunge_plot_PlotBuilder* plot, size_t term,
    size_t points, const double* x, const double* y) {
  char label[64];
  datamunge_text_snprintf(label, sizeof(label), "Predictor %zu", term + 1);
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, points, y, points, datamunge_text_of("Fitted component"),
      (datamunge_plot_RGB){36, 105, 172, 1}, 2));
  DATAMUNGE_TRY(datamunge_plot_abline(plot, 0, 0, (datamunge_plot_RGB){0, 0, 0, 1}, 1));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of(label)));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("Centered link-scale contribution"));
}

datamunge_status datamunge_stats_gam_plot_smooth(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GAMDesign* design, size_t term, datamunge_cvec_f64 coefficients, size_t points) {
  if (!plot || !design || term >= design->term_count || points < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "GAM: invalid term or plot grid");
  double* x = datamunge_calloc(points, 2 * sizeof(*x));
  if (!x) return datamunge_error(DATAMUNGE_NO_MEMORY, "GAM: plot workspace allocation failed");
  double* y = x + points;
  const datamunge_stats_GAMTerm* stored = &design->terms[term];
  for (size_t i = 0; i < points; ++i) x[i] = nb_lerp(stored->lower, stored->upper, (double)i / (double)(points - 1));
  datamunge_status status = datamunge_stats_gam_smooth(design, term, coefficients,
      datamunge_cvec_f64_of(x, points), datamunge_vec_f64_of(y, points));
  if (status == DATAMUNGE_OK) status = smooth_plot_layers(plot, term, points, x, y);
  datamunge_free(x);
  return status;
}
