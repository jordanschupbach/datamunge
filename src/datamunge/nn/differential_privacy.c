/** @file differential_privacy.c
 *  @brief CPU per-example gradient norms, clipping and the integer-order Rényi accountant. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/differential_privacy.h>
#include <datamunge/nn/matmul.h>
#include <datamunge/nn/parallel.h>
#include <datamunge/nn/reduce.h>
#include <datamunge/nn/shape.h>
#include <math.h>

#include "dtype_impl.h"
#include "vector_math.h"

/** @brief Validate packed double dimensions and return their element count. */
static datamunge_status extent(const int64_t* shape, size_t rank, int64_t* count) {
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, rank, count));
  if ((uint64_t)*count > SIZE_MAX / sizeof(double))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "dense_per_example_grad_norms: buffer extent overflow");
  return DATAMUNGE_OK;
}

/** @brief Select a squared-norm path without overflowing the matrix-size comparison. */
static datamunge_nn_DenseGradNormRoute norm_route(int64_t t, int64_t inputs, int64_t outputs) {
  if (t == 1)
    return DATAMUNGE_NN_DENSE_GRAD_OUTER;
  if (!t)
    return DATAMUNGE_NN_DENSE_GRAD_GRAM;
  if (outputs && inputs > INT64_MAX / outputs)
    return DATAMUNGE_NN_DENSE_GRAD_GRAM;
  return t <= inputs * outputs / t ? DATAMUNGE_NN_DENSE_GRAD_GRAM : DATAMUNGE_NN_DENSE_GRAD_DIRECT;
}

datamunge_status datamunge_nn_dense_grad_norm_plan(
    const int64_t*                  x_shape,
    size_t                          x_rank,
    const int64_t*                  dy_shape,
    size_t                          dy_rank,
    datamunge_nn_DenseGradNormPlan* plan) {
  if (x_rank < 2 || dy_rank < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: inputs need rank >= 2");
  if (x_rank != dy_rank)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: x and dy ranks differ");
  if (!x_shape || !dy_shape || !plan)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: missing shapes or destination");
  for (size_t i = 0; i < x_rank - 1; ++i)
    if (x_shape[i] != dy_shape[i])
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: leading axes differ");
  int64_t ignored = 0, positions = 0;
  DATAMUNGE_TRY(extent(x_shape, x_rank, &ignored));
  DATAMUNGE_TRY(extent(dy_shape, dy_rank, &ignored));
  if (x_shape[0])
    DATAMUNGE_TRY(datamunge_nn_shape_numel(x_shape + 1, x_rank - 2, &positions));
  const int64_t inputs = x_shape[x_rank - 1], outputs = dy_shape[dy_rank - 1];
  *plan = (datamunge_nn_DenseGradNormPlan){
      x_shape[0], positions, inputs, outputs, norm_route(positions, inputs, outputs)};
  return DATAMUNGE_OK;
}

/** @brief Sum rows in the same order as the tensor reduction. */
static datamunge_status sum_rows(const double* values, double* out, int64_t rows, int64_t width) {
  return datamunge_nn_reduce_packed(
      values, out, DATAMUNGE_NN_FLOAT64, rows, width, false, DATAMUNGE_NN_SUM);
}

/** @brief Workspace for the factorized case's independently computed squared rows. */
typedef struct OuterJob {
  const double* x;          /**< Packed one-position inputs. */
  const double* dy;         /**< Packed output derivatives. */
  double*       x_squared;  /**< Squared inputs reused for the standard reduction. */
  double*       dy_squared; /**< Squared output derivatives reused for the standard reduction. */
  double*       result;     /**< One result per example. */
  bool          bias;       /**< Add the derivative's squared norm as the bias contribution. */
  int64_t       inputs;     /**< Input width. */
  int64_t       outputs;    /**< Derivative width. */
} OuterJob;

/** @brief Square a packed range into scratch storage and perform the native row fold. */
static double sum_squares(const double* source, double* squares, int64_t length) {
  for (int64_t i = 0; i < length; ++i)
    squares[i] = source[i] * source[i];
  return datamunge_nn_sum_f64(squares, length);
}

/** @brief Compute complete independent norms for one-position input batches. */
static datamunge_status outer_rows(void* userdata, int64_t begin, int64_t end) {
  const OuterJob* job = userdata;
  for (int64_t n = begin; n < end; ++n) {
    const int64_t x = n * job->inputs, y = n * job->outputs;
    const double  xx = job->inputs ? sum_squares(job->x + x, job->x_squared + x, job->inputs) : 0;
    const double  dd =
        job->outputs ? sum_squares(job->dy + y, job->dy_squared + y, job->outputs) : 0;
    const volatile double weight = xx * dd;
    job->result[n]               = sqrt(job->bias ? weight + dd : weight);
  }
  return DATAMUNGE_OK;
}

/** @brief Evaluate single-position norms without allocating intermediate tensors. */
static datamunge_status outer_norms(
    const datamunge_nn_DenseGradNormPlan* plan,
    const double*                         x,
    const double*                         dy,
    int64_t                               nx,
    int64_t                               nd,
    bool                                  bias,
    double*                               out) {
  double local[1024];
  if ((uint64_t)nx + (uint64_t)nd > SIZE_MAX / sizeof(double))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "dense_per_example_grad_norms: scratch extent overflow");
  const size_t count = (size_t)nx + (size_t)nd;
  double*      work =
      count <= sizeof(local) / sizeof(*local) ? local : datamunge_alloc(count * sizeof(double));
  if (!work)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "dense_per_example_grad_norms: allocating scratch");
  const OuterJob         job   = {x, dy, work, work + nx, out, bias, plan->inputs, plan->outputs};
  const int64_t          width = plan->inputs + plan->outputs;
  const int64_t          grain = width >= 32768 ? 1 : 32768 / (width ? width : 1);
  const datamunge_status status =
      datamunge_nn_parallel_for(0, plan->batch, grain, outer_rows, (void*)&job);
  if (work != local)
    datamunge_free(work);
  return status;
}

/** @brief Compute a packed Float64 batched product with the existing matrix kernel. */
static datamunge_status product(
    const int64_t* a_shape,
    const int64_t* b_shape,
    bool           trans_a,
    bool           trans_b,
    const double*  x,
    const double*  y,
    double*        out) {
  int64_t                 shape[3];
  datamunge_nn_MatmulPlan plan;
  DATAMUNGE_TRY(datamunge_nn_matmul_plan(a_shape, 3, b_shape, 3, trans_a, trans_b, shape, &plan));
  return datamunge_nn_matmul_packed(&plan, DATAMUNGE_NN_FLOAT64, x, y, out);
}

/** @brief Multiply two packed work arrays element by element and reduce by example. */
static datamunge_status product_norms(
    const datamunge_nn_DenseGradNormPlan* plan,
    const double*                         x,
    const double*                         dy,
    double*                               out) {
  const int64_t x_shape[]  = {plan->batch, plan->positions, plan->inputs};
  const int64_t dy_shape[] = {plan->batch, plan->positions, plan->outputs};
  const bool    gram       = plan->route == DATAMUNGE_NN_DENSE_GRAD_GRAM;
  const int64_t a          = gram ? plan->positions : plan->inputs,
                b          = gram ? plan->positions : plan->outputs;
  const int64_t shape[]    = {plan->batch, a, b};
  int64_t       count      = 0;
  DATAMUNGE_TRY(extent(shape, 3, &count));
  if (!count)
    return sum_rows(NULL, out, plan->batch, 0);
  const size_t buffers = gram ? 2 : 1;
  if ((uint64_t)count > SIZE_MAX / sizeof(double) / buffers)
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "dense_per_example_grad_norms: scratch extent overflow");
  double  local[1024];
  double* left = (size_t)count * buffers <= sizeof(local) / sizeof(*local)
                     ? local
                     : datamunge_alloc((size_t)count * buffers * sizeof(double));
  if (!left)
    return datamunge_error(
        DATAMUNGE_NO_MEMORY, "dense_per_example_grad_norms: allocating products");
  double*          right = gram ? left + count : left;
  datamunge_status status;
  if (gram) {
    status = product(x_shape, x_shape, false, true, x, x, left);
    if (status == DATAMUNGE_OK)
      status = product(dy_shape, dy_shape, false, true, dy, dy, right);
  } else {
    status = product(x_shape, dy_shape, true, false, x, dy, left);
  }
  if (status == DATAMUNGE_OK) {
    for (int64_t i = 0; i < count; ++i)
      left[i] *= right[i];
    status = sum_rows(left, out, plan->batch, a * b);
  }
  if (left != local)
    datamunge_free(left);
  return status;
}

/** @brief Add the norm of each bias gradient after reducing the position axis. */
static datamunge_status
add_bias(const datamunge_nn_DenseGradNormPlan* plan, const double* dy, double* out) {
  const int64_t t = plan->positions, outputs = plan->outputs;
  if (!t || !outputs)
    return DATAMUNGE_OK;
  const int64_t shape[] = {plan->batch, outputs, t};
  int64_t       count   = 0;
  DATAMUNGE_TRY(extent(shape, 3, &count));
  const uint64_t workspace = (uint64_t)count + (uint64_t)plan->batch * (uint64_t)outputs;
  if (workspace > SIZE_MAX / sizeof(double))
    return datamunge_error(
        DATAMUNGE_OVERFLOW, "dense_per_example_grad_norms: scratch extent overflow");
  double  local[1024];
  double* transposed = workspace <= sizeof(local) / sizeof(*local)
                           ? local
                           : datamunge_alloc((size_t)workspace * sizeof(double));
  if (!transposed)
    return datamunge_error(
        DATAMUNGE_NO_MEMORY, "dense_per_example_grad_norms: allocating bias scratch");
  double* sums = transposed + count;
  for (int64_t n = 0; n < plan->batch; ++n)
    for (int64_t c = 0; c < outputs; ++c)
      for (int64_t i = 0; i < t; ++i)
        transposed[(n * outputs + c) * t + i] = dy[(n * t + i) * outputs + c];
  const datamunge_status status = sum_rows(transposed, sums, plan->batch * outputs, t);
  if (status == DATAMUNGE_OK) {
    for (int64_t i = 0; i < plan->batch * outputs; ++i)
      sums[i] *= sums[i];
    for (int64_t i = 0; i < plan->batch; ++i)
      out[i] += datamunge_nn_sum_f64(sums + i * outputs, outputs);
  }
  if (transposed != local)
    datamunge_free(transposed);
  return status;
}

datamunge_status datamunge_nn_dense_per_example_grad_norms(
    const datamunge_nn_DenseGradNormPlan* plan,
    const double*                         x,
    const double*                         dy,
    bool                                  bias,
    double*                               out) {
  if (!plan || (plan->batch && !out))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: missing plan or result");
  const int64_t x_shape[]  = {plan->batch, plan->positions, plan->inputs};
  const int64_t dy_shape[] = {plan->batch, plan->positions, plan->outputs};
  int64_t       nx = 0, nd = 0, n = 0;
  DATAMUNGE_TRY(extent(x_shape, 3, &nx));
  DATAMUNGE_TRY(extent(dy_shape, 3, &nd));
  DATAMUNGE_TRY(extent(x_shape, 1, &n));
  if (!n)
    return DATAMUNGE_OK;
  if ((nx && !x) || (nd && !dy))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dense_per_example_grad_norms: missing host operand");
  if (plan->route == DATAMUNGE_NN_DENSE_GRAD_OUTER && plan->positions == 1)
    return outer_norms(plan, x, dy, nx, nd, bias, out);
  DATAMUNGE_TRY(product_norms(plan, x, dy, out));
  if (bias)
    DATAMUNGE_TRY(add_bias(plan, dy, out));
  for (int64_t i = 0; i < n; ++i)
    out[i] = sqrt(out[i]);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_clip_norm_validate(double max_norm) {
  return max_norm > 0 ? DATAMUNGE_OK
                      : datamunge_error(
                            DATAMUNGE_INVALID_ARGUMENT, "clip_factors: max_norm must be positive");
}

/** @brief Preserve the tensor maximum's tie and unordered selection before division. */
#define CLIP_VALUES(INPUT, OUTPUT, LIMIT)                                     \
  do {                                                                        \
    const INPUT* first     = norms;                                           \
    OUTPUT*      result    = out;                                             \
    const INPUT  limit     = (LIMIT);                                         \
    const OUTPUT numerator = (OUTPUT)max_norm;                                \
    for (int64_t i = 0; i < count; ++i)                                       \
      result[i] = numerator / (OUTPUT)(first[i] >= limit ? first[i] : limit); \
  } while (0)

datamunge_status
datamunge_nn_clip_factors(const void* norms, int64_t count, int dtype, double max_norm, void* out) {
  DATAMUNGE_TRY(datamunge_nn_clip_norm_validate(max_norm));
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  if (!width || count < 0 || (count && (!norms || !out)))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "clip_factors: invalid packed buffers or dtype");
  if ((uint64_t)count > SIZE_MAX / width ||
      (uint64_t)count > SIZE_MAX / (dtype == DATAMUNGE_NN_FLOAT64 ? sizeof(double) : sizeof(float)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "clip_factors: buffer extent overflow");
  uint8_t   pattern[8];
  const int bound_type =
      dtype == DATAMUNGE_NN_BOOL && isfinite(max_norm) && floor(max_norm) == max_norm
          ? DATAMUNGE_NN_INT64
          : dtype;
  if (datamunge_nn_dtype_scalar_pattern_inline(bound_type, max_norm, true, pattern) != DATAMUNGE_OK)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "full: scalar outside integral dtype range");
  switch (dtype) {
    case DATAMUNGE_NN_BOOL:
      for (int64_t i = 0; i < count; ++i)
        ((float*)out)[i] = (float)max_norm;
      break;
    case DATAMUNGE_NN_INT32:
      CLIP_VALUES(int32_t, float, datamunge_nn_i32_from_f64_inline(max_norm));
      break;
    case DATAMUNGE_NN_INT64:
      CLIP_VALUES(int64_t, float, datamunge_nn_i64_from_f64_inline(max_norm));
      break;
    case DATAMUNGE_NN_FLOAT32:
      CLIP_VALUES(float, float, (float)max_norm);
      break;
    case DATAMUNGE_NN_FLOAT64:
      CLIP_VALUES(double, double, max_norm);
      break;
  }
  return DATAMUNGE_OK;
}
#undef CLIP_VALUES

/** @brief Validate the probability and Gaussian scale in the public accountant's diagnostic order.
 */
static datamunge_status validate_gaussian(double q, double noise) {
  if (!(q >= 0 && q <= 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rdp_subsampled_gaussian: q must be in [0, 1]");
  if (!(noise > 0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rdp_subsampled_gaussian: noise multiplier must be positive");
  return DATAMUNGE_OK;
}

/** @brief Reusable log-factorials and per-order terms for log-sum-exp. */
typedef struct Accountant {
  double* logs;           /**< Log-factorials, one per index. */
  double* terms;          /**< Scratch for one order's terms. */
  double  log_q;          /**< Log of the sampling probability. */
  double  log_miss;       /**< Log of one minus the sampling probability. */
  double  twice_variance; /**< Twice the square of the noise multiplier. */
} Accountant;

/** @brief Initialize the log-factorials once for all requested orders. */
static datamunge_status accountant_init(
    Accountant* accountant,
    int64_t     order,
    double      q,
    double      twice_variance,
    double*     local,
    size_t      capacity) {
  const uint64_t size = (uint64_t)order + 1;
  if (size > SIZE_MAX / (2 * sizeof(double)))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "rdp_subsampled_gaussian: order exceeds workspace capacity");
  double* logs = size <= capacity / 2 ? local : datamunge_alloc((size_t)size * 2 * sizeof(double));
  if (!logs)
    return datamunge_error(
        DATAMUNGE_NO_MEMORY, "rdp_subsampled_gaussian: allocating log-sum workspace");
  for (size_t k = 0; k < (size_t)size; ++k)
    logs[k] = lgamma((double)k + 1);
  *accountant = (Accountant){logs, logs + size, log(q), log1p(-q), twice_variance};
  return DATAMUNGE_OK;
}

/** @brief Compute one order's log-sum-exp in the original summation order. */
static double divergence(Accountant accountant, int64_t order) {
  const double a = (double)order, log_factorial = accountant.logs[order];
  double       largest = -INFINITY;
  for (int64_t k = 0; k <= order; ++k) {
    const double kd    = (double)k;
    const double value = log_factorial - accountant.logs[k] - accountant.logs[order - k] +
                         (a - kd) * accountant.log_miss + kd * accountant.log_q +
                         (kd * kd - kd) / accountant.twice_variance;
    if (value == INFINITY)
      return INFINITY;
    accountant.terms[k] = value;
    if (value > largest)
      largest = value;
  }
  double sum = 0;
  for (int64_t k = 0; k <= order; ++k)
    sum += exp(accountant.terms[k] - largest);
  const double bound = (largest + log(sum)) / (a - 1);
  return bound > 0 ? bound : 0;
}

datamunge_status
datamunge_nn_rdp_subsampled_gaussian(double q, double noise, int64_t order, double* out) {
  DATAMUNGE_TRY(validate_gaussian(q, noise));
  if (order < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rdp_subsampled_gaussian: order must be at least 2");
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "rdp_subsampled_gaussian: missing result");
  const double twice_variance = 2 * (noise * noise);
  if (!q)
    *out = 0;
  else if (!twice_variance)
    *out = INFINITY;
  else if (q == 1)
    *out = (double)order / twice_variance;
  else if (isinf(noise))
    *out = 0;
  else {
    double     local[514];
    Accountant accountant = {0};
    DATAMUNGE_TRY(accountant_init(
        &accountant, order, q, twice_variance, local, sizeof(local) / sizeof(*local)));
    *out = divergence(accountant, order);
    if (accountant.logs != local)
      datamunge_free(accountant.logs);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_dp_sgd_epsilon(
    double                  q,
    double                  noise,
    int64_t                 steps,
    double                  delta,
    int64_t                 max_order,
    datamunge_nn_DpEpsilon* out) {
  if (steps < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dp_sgd_epsilon: steps must be non-negative");
  if (!(delta > 0 && delta < 1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dp_sgd_epsilon: delta must be in (0, 1)");
  if (max_order < 2)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "dp_sgd_epsilon: max_order must be at least 2");
  DATAMUNGE_TRY(validate_gaussian(q, noise));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "dp_sgd_epsilon: missing result");

  const double adjustment = -log(delta);
  if (!steps || !q || isinf(noise)) {
    *out = (datamunge_nn_DpEpsilon){adjustment / (double)(max_order - 1), max_order};
    return DATAMUNGE_OK;
  }
  datamunge_nn_DpEpsilon best           = {INFINITY, 0};
  const double           twice_variance = 2 * (noise * noise);
  if (twice_variance) {
    double     local[514];
    Accountant accountant = {0};
    if (q != 1)
      DATAMUNGE_TRY(accountant_init(
          &accountant, max_order, q, twice_variance, local, sizeof(local) / sizeof(*local)));
    for (int64_t order = 2;; ++order) {
      const double per_step =
          q == 1 ? (double)order / twice_variance : divergence(accountant, order);
      const volatile double composed = (double)steps * per_step;
      const double          epsilon  = composed + adjustment / (double)(order - 1);
      if (epsilon < best.epsilon)
        best = (datamunge_nn_DpEpsilon){epsilon, order};
      if (order == max_order)
        break;
    }
    if (q != 1 && accountant.logs != local)
      datamunge_free(accountant.logs);
  }
  *out = best;
  return DATAMUNGE_OK;
}
