/** @file slice_sampling.h
 *  @brief Univariate stepping-out slice sampling and elliptical slice sampling for Gaussian priors.
 *
 *  C++: datamunge/bayes/slice_sampling.hpp (SliceOptions, univariate_slice_step, EllipticalSliceSampler) wraps
 *  this API. Log callbacks may return negative infinity (zero density); NaN or positive infinity fails with
 *  DATAMUNGE_DOMAIN_ERROR ("slice sampling: log callback returned NaN or positive infinity").
 */
#ifndef DATAMUNGE_BAYES_SLICE_SAMPLING_H
#define DATAMUNGE_BAYES_SLICE_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/random/random.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Scalar log density: writes log p(x) to *out. */
typedef datamunge_status (*datamunge_bayes_SliceLogDensityFn)(void* context, double x, double* out);
/** @brief Vector log likelihood: writes log L(x) to *out. */
typedef datamunge_status (*datamunge_bayes_SliceLogLikelihoodFn)(void* context, const double* x, size_t n,
                                                                 double* out);

/** @brief Stepping-out and shrinkage controls (C++ SliceOptions). */
typedef struct datamunge_bayes_SliceOptions {
  double width;         /**< Positive finite initial width (default 1). */
  size_t max_intervals; /**< Total interval-width budget (default 100). */
  size_t max_proposals; /**< Shrinkage proposal limit (default 1000). */
} datamunge_bayes_SliceOptions;

/** @brief The C++ defaults. */
DATAMUNGE_C_API datamunge_bayes_SliceOptions datamunge_bayes_SliceOptions_default(void);

/** @brief One univariate slice-sampling update from @p current.
 *  @param options Controls (NULL for defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("univariate_slice_step: invalid callback, current state or
 *          options", "univariate_slice_step: current state must have positive density"), the callback domain
 *          error, DATAMUNGE_RUNTIME_ERROR ("univariate_slice_step: bracket collapsed or proposal limit
 *          exhausted"), or a callback or source failure. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_univariate_slice_step(datamunge_bayes_SliceLogDensityFn log_density,
                                                                       void* context, double current,
                                                                       datamunge_random_Source* rng,
                                                                       const datamunge_bayes_SliceOptions* options,
                                                                       double* out);

/** @brief Gaussian prior N(mean, L L') of an elliptical slice sampler (library-owned). */
typedef struct datamunge_bayes_EllipticalSliceSampler {
  double* prior_mean;   /**< n means. */
  double* prior_factor; /**< n x n row-major lower Cholesky factor. */
  size_t n;             /**< Dimension. */
} datamunge_bayes_EllipticalSliceSampler;

/** @brief Validates and factors the prior (left empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EllipticalSliceSampler: covariance shape must match a
 *          nonempty mean", "...: mean must be finite", "...: covariance must be finite and symmetric",
 *          "...: covariance must be positive definite") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_EllipticalSliceSampler_init(
    const double* prior_mean, size_t n, datamunge_cmat_f64 prior_covariance,
    datamunge_bayes_EllipticalSliceSampler* out);

/** @brief Releases the sampler and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_bayes_EllipticalSliceSampler_clear(datamunge_bayes_EllipticalSliceSampler* s);

/** @brief One elliptical slice update from @p current into @p out (n values).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("EllipticalSliceSampler::step: invalid callback, state or
 *          proposal limit", "EllipticalSliceSampler::step: current state must have positive likelihood"), the
 *          callback domain error, DATAMUNGE_RUNTIME_ERROR ("EllipticalSliceSampler::step: bracket collapsed or
 *          proposal limit exhausted"), a callback or source failure, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_EllipticalSliceSampler_step(
    const datamunge_bayes_EllipticalSliceSampler* sampler, datamunge_bayes_SliceLogLikelihoodFn log_likelihood,
    void* context, const double* current, size_t n_current, datamunge_random_Source* rng, size_t max_proposals,
    double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_SLICE_SAMPLING_H */
