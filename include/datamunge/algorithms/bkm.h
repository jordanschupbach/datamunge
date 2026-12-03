/** @file bkm.h
 *  @brief Checked real positive-digit BKM-style shift/add logarithms and exponentials, with traces.
 *
 *  Starting from product = 1 and log_sum = 0, attempt k = 0..terms-1 forms
 *  product + 2^-k product and log_sum + log1p(2^-k) and accepts both when the product stays at
 *  most the logarithm argument (logarithm mode) or the sum at most the exponent (exponential
 *  mode). No range reduction is performed; inputs must lie in the unreduced 53-term domain.
 *
 *  C++: datamunge/algorithms/bkm.hpp wraps this API.
 *
 *  Reference: Bajard, Kla and Muller (1994), BKM: a new hardware algorithm for complex
 *  elementary functions, IEEE Trans. Comput. 43(8) (restricted real {0,1}-digit variant).
 */
#ifndef DATAMUNGE_ALGORITHMS_BKM_H
#define DATAMUNGE_ALGORITHMS_BKM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of available shifts (0 through 52). */
#define DATAMUNGE_ALGORITHMS_BKM_TERMS 53

/** @brief Supported input intervals: logarithms [1, max_argument], exponentials [0, max_exponent]. */
typedef struct datamunge_algorithms_BkmDomain {
  int terms;           /**< Available shifts (53). */
  double max_argument; /**< Product of all 1 + 2^-k factors (about 4.76846). */
  double max_exponent; /**< Sum of all log1p(2^-k) entries (about 1.56202). */
} datamunge_algorithms_BkmDomain;

/** @brief One attempted factor and the resulting state. */
typedef struct datamunge_algorithms_BkmStep {
  int shift;                /**< Factor index k in 1 + 2^-k. */
  double candidate_product; /**< product + ldexp(product, -k) before the decision. */
  double candidate_log;     /**< log_sum + log1p(2^-k) before the decision. */
  bool accepted;            /**< Whether the candidate met the constraint. */
  double product;           /**< Product after this attempt. */
  double log_sum;           /**< Logarithm sum after this attempt. */
} datamunge_algorithms_BkmStep;

/** @brief Result and attempted factors of one run. */
typedef struct datamunge_algorithms_BkmTrace {
  double input;   /**< The argument. */
  bool logarithm; /**< True for logarithm mode, false for exponential mode. */
  double value;   /**< Final log_sum (logarithm) or product (exponential). */
  datamunge_algorithms_BkmStep steps[DATAMUNGE_ALGORITHMS_BKM_TERMS]; /**< The attempts. */
  size_t step_count; /**< Number of attempts (the requested terms). */
} datamunge_algorithms_BkmTrace;

/** @brief The 53 entries log1p(2^-k), computed once (thread-safe).
 *  @return Process-lifetime read-only table. */
DATAMUNGE_C_API const double* datamunge_algorithms_bkm_table(void);

/** @brief The supported domain (accumulated with the evaluation's own additions).
 *  @return The domain. */
DATAMUNGE_C_API datamunge_algorithms_BkmDomain datamunge_algorithms_bkm_domain(void);

/** @brief One run of the greedy iteration.
 *  @param input Argument within the selected full 53-term domain.
 *  @param logarithm Logarithm (true) or exponential (false) mode.
 *  @param terms Attempts, in [1, 53].
 *  @param steps Receives the terms attempts (may be NULL).
 *  @param product Receives the final product.
 *  @param log_sum Receives the final log sum.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("BKM terms must be in [1,53]");
 *          DATAMUNGE_DOMAIN_ERROR ("BKM input outside the unreduced positive-digit domain"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bkm_run(double input, bool logarithm, int terms,
                                                              datamunge_algorithms_BkmStep* steps, double* product,
                                                              double* log_sum);

/** @brief Approximate ln(v) for v in [1, max_argument] with 53 attempts.
 *  @param v The argument.
 *  @param out Receives the logarithm.
 *  @return As datamunge_algorithms_bkm_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bkm_ln(double v, double* out);

/** @brief Approximate exp(y) for y in [0, max_exponent] with 53 attempts.
 *  @param y The argument.
 *  @param out Receives the exponential.
 *  @return As datamunge_algorithms_bkm_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bkm_exp(double y, double* out);

/** @brief Records the logarithm iteration.
 *  @param v The argument.
 *  @param terms Attempts, in [1, 53].
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_bkm_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bkm_ln_trace(double v, int terms,
                                                                   datamunge_algorithms_BkmTrace* out);

/** @brief Records the exponential iteration.
 *  @param y The argument.
 *  @param terms Attempts, in [1, 53].
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_bkm_run(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bkm_exp_trace(double y, int terms,
                                                                    datamunge_algorithms_BkmTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BKM_H */
