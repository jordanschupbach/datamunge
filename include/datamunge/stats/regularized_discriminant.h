/** @file regularized_discriminant.h
 *  @brief Gaussian (quadratic/regularized) discriminant analysis with class covariance pooling
 *         and isotropic shrinkage (Friedman's RDA).
 *
 *  C++: datamunge/stats/regularized_discriminant.hpp wraps this API. Class labels are byte strings
 *  ordered by unsigned byte comparison (std::string order); the fitted classes, priors, means and
 *  covariances follow that order.
 */
#ifndef DATAMUNGE_STATS_REGULARIZED_DISCRIMINANT_H
#define DATAMUNGE_STATS_REGULARIZED_DISCRIMINANT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Normalization used for within-class covariance estimates. */
typedef enum datamunge_stats_DiscriminantCovariance {
  DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_SAMPLE = 0,            /**< Divide by within-class degrees of freedom. */
  DATAMUNGE_STATS_DISCRIMINANT_COVARIANCE_MAXIMUM_LIKELIHOOD = 1 /**< Divide by the observation count. */
} datamunge_stats_DiscriminantCovariance;

/** @brief Pooling, shrinkage, normalization and optional priors. */
typedef struct datamunge_stats_RegularizedDiscriminantOptions {
  double pooling;   /**< Mix of class and pooled scatter and divisors, in [0,1]. */
  double shrinkage; /**< Mix of the covariance with its average variance times the identity, in [0,1]. */
  datamunge_stats_DiscriminantCovariance normalization; /**< Scatter divisor convention. */
  const double* priors; /**< Positive class weights in sorted label order (borrowed), or NULL. */
  size_t priors_size;   /**< Number of priors; 0 uses sample proportions. */
} datamunge_stats_RegularizedDiscriminantOptions;

/** @brief Default options: no pooling, no shrinkage, sample normalization, empirical priors. */
DATAMUNGE_C_API datamunge_stats_RegularizedDiscriminantOptions datamunge_stats_RegularizedDiscriminantOptions_default(
    void);

/** @brief Fitted model; all arrays are library-allocated, released by _clear().
 *  Matrices are row-major: means classes x p, covariances/lower classes x p x p. */
typedef struct datamunge_stats_RegularizedDiscriminantFit {
  size_t classes;          /**< Number of observed classes. */
  size_t p;                /**< Number of predictors. */
  char** labels;           /**< Sorted labels (NUL-terminated copies; may contain NUL, see label_sizes). */
  size_t* label_sizes;     /**< Byte length of each label. */
  double* priors;          /**< Normalized prior probabilities. */
  double* means;           /**< Class means rounded to double. */
  long double* mean_offsets; /**< Extra precision of the means. */
  double* covariances;     /**< Fitted covariances after pooling and shrinkage. */
  long double* lower;      /**< Cholesky factors of the class correlation matrices. */
  long double* deviations; /**< Marginal standard deviations (classes x p). */
  long double* log_weight; /**< Log prior minus half the log covariance determinant. */
} datamunge_stats_RegularizedDiscriminantFit;

/** @brief Releases a fit's arrays and zeroes it (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_RegularizedDiscriminantFit_clear(datamunge_stats_RegularizedDiscriminantFit* fit);

/** @brief Fits Gaussian discriminant analysis with optional pooling and covariance shrinkage.
 *  @param predictors n x p training predictors.
 *  @param labels n nonempty class labels.
 *  @param label_count Number of labels (must equal n).
 *  @param options Options, or NULL for the defaults.
 *  @param out Receives the fit (zeroed on failure).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, DOMAIN_ERROR (singular class covariance), LENGTH_ERROR,
 *          OVERFLOW or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_regularized_discriminant(
    datamunge_cmat_f64 predictors, const datamunge_text* labels, size_t label_count,
    const datamunge_stats_RegularizedDiscriminantOptions* options, datamunge_stats_RegularizedDiscriminantFit* out);

/** @brief Predicts the maximum-posterior class (first on ties) and posterior probabilities.
 *  @param fit Fitted model.
 *  @param predictors n x p rows.
 *  @param class_index Receives n indices into fit->labels.
 *  @param posterior n x classes output.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_stats_RegularizedDiscriminantFit_predict(
    const datamunge_stats_RegularizedDiscriminantFit* fit, datamunge_cmat_f64 predictors, size_t* class_index,
    datamunge_mat_f64 posterior);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_REGULARIZED_DISCRIMINANT_H */
