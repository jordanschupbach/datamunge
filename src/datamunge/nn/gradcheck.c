/** @file gradcheck.c
 *  @brief Central differences, Jacobian comparisons, and second-order scheduling. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/gradcheck.h>
#include <math.h>
#include <string.h>

/** @brief Validate the mandatory callbacks for one Jacobian. */
static bool valid_backend(const datamunge_nn_GradcheckBackend* b) {
  return b && b->begin && b->sample && b->row && b->end;
}

/** @brief Displace one coordinate and write a column without retaining any borrowed output. */
static datamunge_status numerical(
    const datamunge_nn_GradcheckBackend* b,
    datamunge_nn_GradcheckProblem        p,
    double                               eps,
    double*                              data) {
  for (size_t col = 0; col < p.cols; ++col) {
    const double                 original = p.input[col];
    datamunge_nn_GradcheckValues sample   = {0};
    p.input[col]                          = original + eps;
    datamunge_status status               = b->sample(b->user, &sample);
    if (status == DATAMUNGE_OK && p.rows && (!sample.data || sample.count < p.rows))
      status = datamunge_error(
          DATAMUNGE_LENGTH_ERROR, "gradcheck: perturbed output is shorter than the original");
    if (status == DATAMUNGE_OK) {
      for (size_t row = 0; row < p.rows; ++row)
        data[row * p.cols + col] = sample.data[row];
      p.input[col] = original - eps;
      sample       = (datamunge_nn_GradcheckValues){0};
      status       = b->sample(b->user, &sample);
      if (status == DATAMUNGE_OK && p.rows && (!sample.data || sample.count < p.rows))
        status = datamunge_error(
            DATAMUNGE_LENGTH_ERROR, "gradcheck: perturbed output is shorter than the original");
    }
    p.input[col] = original;
    if (status != DATAMUNGE_OK)
      return status;
    for (size_t row = 0; row < p.rows; ++row) {
      double* entry = &data[row * p.cols + col];
      *entry        = (*entry - sample.data[row]) / (2 * eps);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Seed each output coordinate and write rows with defined gradients. */
static datamunge_status
analytical(const datamunge_nn_GradcheckBackend* b, datamunge_nn_GradcheckProblem p, double* data) {
  if (!p.tracked)
    return DATAMUNGE_OK;
  for (size_t row = 0; row < p.rows; ++row) {
    datamunge_nn_GradcheckValues gradient = {0};
    DATAMUNGE_TRY(b->row(b->user, row, &gradient));
    if (p.cols && gradient.data) {
      if (gradient.count < p.cols)
        return datamunge_error(
            DATAMUNGE_LENGTH_ERROR, "gradcheck: input gradient is shorter than the input");
      memcpy(data + row * p.cols, gradient.data, p.cols * sizeof(*data));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Allocate, initialize and fill the requested Jacobian inside its backend scope. */
static datamunge_status fill(
    const datamunge_nn_GradcheckBackend* b,
    datamunge_nn_JacobianKind            kind,
    datamunge_nn_GradcheckProblem        p,
    double                               eps,
    datamunge_nn_GradcheckReserve        reserve,
    void*                                user) {
  if (p.rows > INT64_MAX || p.cols > INT64_MAX ||
      (p.cols && (p.rows > INT64_MAX / p.cols || p.rows > SIZE_MAX / sizeof(double) / p.cols)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow");
  if (kind == DATAMUNGE_NN_JACOBIAN_NUMERICAL && p.cols && !p.input)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradcheck: missing input values");
  double* data = NULL;
  DATAMUNGE_TRY(reserve(user, p.rows, p.cols, &data));
  const size_t count = p.rows * p.cols;
  if (count) {
    if (!data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradcheck: missing matrix storage");
    if (kind == DATAMUNGE_NN_JACOBIAN_ANALYTICAL)
      memset(data, 0, count * sizeof(*data));
  }
  return kind == DATAMUNGE_NN_JACOBIAN_NUMERICAL ? numerical(b, p, eps, data)
                                                 : analytical(b, p, data);
}

datamunge_status datamunge_nn_gradcheck_jacobian(
    const datamunge_nn_GradcheckBackend* b,
    datamunge_nn_JacobianKind            kind,
    size_t                               input,
    double                               eps,
    datamunge_nn_GradcheckReserve        reserve,
    void*                                user) {
  if (!valid_backend(b) || !reserve ||
      (kind != DATAMUNGE_NN_JACOBIAN_NUMERICAL && kind != DATAMUNGE_NN_JACOBIAN_ANALYTICAL))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "gradcheck: invalid Jacobian backend, kind or destination");
  datamunge_nn_GradcheckProblem p      = {0};
  datamunge_status              status = b->begin(b->user, kind, input, &p);
  if (status == DATAMUNGE_OK)
    status = fill(b, kind, p, eps, reserve, user);
  b->end(b->user);
  return status;
}

/** @brief Storage for a Jacobian used solely for comparison. */
typedef struct ComparisonMatrix {
  double* data; /**< Owned row-major derivative values. */
  size_t  size; /**< Number of entries. */
} ComparisonMatrix;

/** @brief Reserve native temporary storage for one comparison matrix. */
static datamunge_status reserve_comparison(void* user, size_t rows, size_t cols, double** out) {
  ComparisonMatrix* matrix = user;
  matrix->size             = rows * cols;
  if (matrix->size) {
    matrix->data = datamunge_alloc(matrix->size * sizeof(*matrix->data));
    if (!matrix->data)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "gradcheck: allocating Jacobian");
  }
  *out = matrix->data;
  return DATAMUNGE_OK;
}

/** @brief Update the largest difference and first failure in flat row-major order. */
static void compare(
    const ComparisonMatrix*       num,
    const ComparisonMatrix*       ad,
    size_t                        input,
    datamunge_nn_GradcheckOptions options,
    datamunge_nn_GradcheckResult* out) {
  for (size_t i = 0; i < num->size; ++i) {
    const double error = fabs(ad->data[i] - num->data[i]);
    if (error > out->max_abs_error)
      out->max_abs_error = error;
    if (out->ok && !(error <= options.atol + options.rtol * fabs(num->data[i]))) {
      out->ok         = false;
      out->input      = input;
      out->entry      = i;
      out->analytical = ad->data[i];
      out->numerical  = num->data[i];
    }
  }
}

/** @brief Compute both Jacobians for one input and release their storage before proceeding. */
static datamunge_status check_input(
    const datamunge_nn_GradcheckBackend* b,
    size_t                               input,
    datamunge_nn_GradcheckOptions        options,
    datamunge_nn_GradcheckResult*        result) {
  ComparisonMatrix num = {0}, ad = {0};
  datamunge_status status = datamunge_nn_gradcheck_jacobian(
      b, DATAMUNGE_NN_JACOBIAN_NUMERICAL, input, options.eps, reserve_comparison, &num);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_gradcheck_jacobian(
        b, DATAMUNGE_NN_JACOBIAN_ANALYTICAL, input, 0, reserve_comparison, &ad);
  if (status == DATAMUNGE_OK) {
    if (ad.size < num.size)
      status = datamunge_error(
          DATAMUNGE_LENGTH_ERROR,
          "gradcheck: analytical Jacobian is shorter than the numerical one");
    else
      compare(&num, &ad, input, options, result);
  }
  datamunge_free(ad.data);
  datamunge_free(num.data);
  return status;
}

datamunge_status datamunge_nn_gradcheck(
    const datamunge_nn_GradcheckBackend* b,
    size_t                               count,
    datamunge_nn_GradcheckOptions        options,
    datamunge_nn_GradcheckResult*        out) {
  if (!valid_backend(b) || !b->tracked || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradcheck: missing backend or result");
  datamunge_nn_GradcheckResult result = {.ok = true};
  for (size_t i = 0; i < count; ++i) {
    bool tracked;
    DATAMUNGE_TRY(b->tracked(b->user, i, &tracked));
    if (tracked)
      DATAMUNGE_TRY(check_input(b, i, options, &result));
  }
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_gradcheck_project(
    const datamunge_nn_GradcheckProjection* p,
    size_t                                  parts) {
  if (!p || !p->output || !p->differentiate || !p->defined || !p->append || !p->join)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradcheck: missing projection backend");
  bool tracked;
  DATAMUNGE_TRY(p->output(p->user, &tracked));
  if (tracked)
    DATAMUNGE_TRY(p->differentiate(p->user));
  for (size_t i = 0; i < parts; ++i) {
    const datamunge_nn_GradcheckPart kind = !tracked ? DATAMUNGE_NN_GRADCHECK_ZERO
                                            : p->defined(p->user, i)
                                                ? DATAMUNGE_NN_GRADCHECK_GRADIENT
                                                : DATAMUNGE_NN_GRADCHECK_MISSING;
    DATAMUNGE_TRY(p->append(p->user, i, kind));
  }
  return p->join(p->user);
}

/** @brief Find the inputs for the fixed cotangent projection in their original order. */
static datamunge_status select_inputs(
    const datamunge_nn_GradcheckBackend* b,
    size_t                               count,
    size_t*                              indices,
    size_t*                              selected) {
  for (size_t i = 0; i < count; ++i) {
    bool tracked;
    DATAMUNGE_TRY(b->tracked(b->user, i, &tracked));
    if (tracked)
      indices[(*selected)++] = i;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_gradgradcheck(
    const datamunge_nn_GradgradcheckBackend* b,
    size_t                                   count,
    datamunge_nn_GradcheckOptions            options,
    datamunge_nn_GradcheckResult*            out) {
  if (!b || !valid_backend(b->jacobians) || !b->jacobians->tracked || !b->probe || !b->select ||
      !b->clear || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gradgradcheck: missing backend or result");
  if (count > SIZE_MAX / sizeof(size_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "gradgradcheck: input count overflow");
  const datamunge_nn_GradcheckBackend* jac     = b->jacobians;
  datamunge_status                     status  = b->probe(jac->user, UINT64_C(1234));
  size_t*                              indices = NULL;
  if (status == DATAMUNGE_OK && count) {
    indices = datamunge_alloc(count * sizeof(*indices));
    if (!indices)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "gradgradcheck: allocating selected indices");
  }
  size_t selected = 0;
  if (status == DATAMUNGE_OK)
    status = select_inputs(jac, count, indices, &selected);
  if (status == DATAMUNGE_OK)
    status = b->select(jac->user, indices, selected);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_gradcheck(jac, count, options, out);
  b->clear(jac->user);
  datamunge_free(indices);
  return status;
}
