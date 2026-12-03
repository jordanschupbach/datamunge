/** @file manova.h
 *  @brief Multivariate analysis of variance: nested linear-model MANOVA and one-way MANOVA with
 *         Pillai, Wilks, Hotelling-Lawley and Roy criteria.
 *
 *  C++: datamunge/stats/manova.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MANOVA_H
#define DATAMUNGE_STATS_MANOVA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief F approximation of a criterion (C++ MANOVAFReference). */
typedef struct datamunge_stats_MANOVAFReference {
  double statistic;      /**< F statistic. */
  double df_numerator;   /**< Numerator degrees of freedom. */
  double df_denominator; /**< Denominator degrees of freedom. */
  double p_value;        /**< Upper F tail. */
} datamunge_stats_MANOVAFReference;

/** @brief One test criterion (C++ MANOVACriterion). */
typedef struct datamunge_stats_MANOVACriterion {
  double statistic;                           /**< Criterion on its own scale. */
  int has_reference;                          /**< Zero when the F degrees of freedom are nonpositive. */
  datamunge_stats_MANOVAFReference reference; /**< F reference (if has_reference). */
} datamunge_stats_MANOVACriterion;

/** @brief MANOVA result (C++ MANOVAResult). Arrays are library-allocated; release them with
 *         datamunge_stats_MANOVAResult_clear(). */
typedef struct datamunge_stats_MANOVAResult {
  double* hypothesis;     /**< dimension x dimension row-major hypothesis SSCP. */
  double* error;          /**< dimension x dimension row-major residual SSCP. */
  size_t dimension;       /**< Number of outcomes. */
  double* roots;          /**< Largest generalized eigenvalues, decreasing. */
  size_t roots_size;      /**< Number of roots. */
  size_t hypothesis_df;   /**< Hypothesis degrees of freedom. */
  size_t error_df;        /**< Residual degrees of freedom. */
  datamunge_stats_MANOVACriterion pillai;           /**< Pillai's trace. */
  datamunge_stats_MANOVACriterion wilks;            /**< Wilks' lambda. */
  datamunge_stats_MANOVACriterion hotelling_lawley; /**< Hotelling-Lawley trace. */
  datamunge_stats_MANOVACriterion roy;              /**< Roy's largest root. */
} datamunge_stats_MANOVAResult;

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MANOVAResult_clear(datamunge_stats_MANOVAResult* result);

/** @brief Tests the full design against a nested reduced design for the multivariate @p response
 *         (rows x outcomes).
 *  @param out Receives the result (overwritten; not released first).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MANOVA: incompatible models, nonfinite input or
 *          insufficient residual degrees of freedom", design-basis and nesting errors);
 *          DATAMUNGE_DOMAIN_ERROR ("MANOVA: zero residual outcome variance", "MANOVA: full model leaves
 *          no residual variation in an outcome", "MANOVA: singular full-model residual covariance");
 *          DATAMUNGE_OVERFLOW ("MANOVA: cross-product exceeds the finite reporting range");
 *          DATAMUNGE_RUNTIME_ERROR (factorization failures); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_manova(datamunge_cmat_f64 response, datamunge_cmat_f64 full_design,
                                                       datamunge_cmat_f64 reduced_design,
                                                       datamunge_stats_MANOVAResult* out);

/** @brief One-way MANOVA of @p response (n x outcomes) by @p group labels (@p n_group values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("MANOVA: incompatible groups or nonfinite
 *          response", "MANOVA: insufficient groups or residual degrees of freedom"); the errors of
 *          datamunge_stats_manova() from scaling onward. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_way_manova(datamunge_cmat_f64 response, const int64_t* group,
                                                               size_t n_group, datamunge_stats_MANOVAResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MANOVA_H */
