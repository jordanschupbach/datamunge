/** @file balance_impl.h
 *  @brief Private primitives shared by covariate balance and entropy weighting.
 */
#ifndef DATAMUNGE_CAUSAL_BALANCE_IMPL_H
#define DATAMUNGE_CAUSAL_BALANCE_IMPL_H

#include <datamunge/causal/balance.h>

/** @brief Rejects nonfinite covariates or missing matrix storage.
 *  @param x Matrix to validate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
datamunge_status datamunge_causal_finite_covariates(datamunge_cmat_f64 x);

/** @brief Checks whether a finite column contains only zeros and ones.
 *  @param x Covariate matrix.
 *  @param col Column index.
 *  @return Nonzero when all values are zero or one. */
int datamunge_causal_binary_covariate(datamunge_cmat_f64 x, size_t col);

/** @brief Completes a sandwich contrast with a Student t p-value and confidence interval.
 *  @param estimate Treatment contrast.
 *  @param se Sandwich standard error.
 *  @param df Residual degrees of freedom.
 *  @param confidence Confidence level in (0, 1).
 *  @param out Receives the completed result.
 *  @return DATAMUNGE_OK or a status from the Student t distribution. */
datamunge_status datamunge_causal_contrast_inference(double estimate, double se, double df, double confidence,
                                                     datamunge_causal_MatchedEffect* out);

#endif
