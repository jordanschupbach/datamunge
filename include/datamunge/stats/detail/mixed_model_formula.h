/** @file mixed_model_formula.h
 *  @brief lme4-style "(... | group)" random-effects grammar shared by the LMM and GLMM fits.
 *
 *  The random-effects side is limited to an intercept and/or plain numeric predictor names
 *  against one grouping factor, e.g. "(1 | group)", "(1 + x1 | group)" or "(0 + x1 | group)".
 *  Text arguments are datamunge_text views; results point into them (no copies).
 *  C++: datamunge/stats/detail/mixed_model_formula.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_DETAIL_MIXED_MODEL_FORMULA_H
#define DATAMUNGE_STATS_DETAIL_MIXED_MODEL_FORMULA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Location of a top-level random-effects group (C++ RandomTermSpan). */
typedef struct datamunge_stats_RandomTermSpan {
  size_t start; /**< Index of '('. */
  size_t end;   /**< Index of the matching ')' (inclusive). */
} datamunge_stats_RandomTermSpan;

/** @brief Parsed left side of a random-effects term (C++ RandomEffectSpec). */
typedef struct datamunge_stats_RandomEffectSpec {
  int             intercept;  /**< Whether a random intercept is kept. */
  datamunge_text* slope_vars; /**< Trimmed slope names, views into the input (library-allocated array). */
  size_t          count;      /**< Number of slope names. */
} datamunge_stats_RandomEffectSpec;

/** @brief The view of @p s without leading and trailing isspace() characters. */
DATAMUNGE_C_API datamunge_text datamunge_stats_detail_mixed_model_trim(datamunge_text s);

/** @brief Finds the single top-level "(...)" group whose content contains '|'.
 *  @param text Formula.  @param found Receives 1 when a group exists, else 0.
 *  @param span Receives its location (content is text[start + 1, end)).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("mixed model: unbalanced parentheses in
 *          formula '<text>'", "mixed model: only a single random-effects term '(... | group)' is
 *          supported"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_find_random_effect_span(datamunge_text text, int* found,
                                                                                datamunge_stats_RandomTermSpan* span);

/** @brief Parses the text before '|', e.g. "1 + x1" or "0 + x1" ("0" or "-1" drop the intercept).
 *  @param rhs Term text.  @param out Receives the spec; release with
 *         datamunge_stats_RandomEffectSpec_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_parse_random_effect_rhs(datamunge_text rhs,
                                                                                datamunge_stats_RandomEffectSpec* out);

/** @brief Releases the slope list of @p spec (accepts NULL) and empties it. */
DATAMUNGE_C_API void datamunge_stats_RandomEffectSpec_free(datamunge_stats_RandomEffectSpec* spec);

/** @brief Fills the q x q lower-triangular @p lambda from @p theta packed row-major
 *         ((0,0), (1,0), (1,1), (2,0), ...); the upper triangle is set to 0.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR ("build_lambda: lambda must be q x q") or
 *          DATAMUNGE_INVALID_ARGUMENT ("build_lambda: theta has fewer than q(q+1)/2 entries"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_detail_build_lambda(const double* theta, size_t theta_size, size_t q,
                                                                     datamunge_mat_f64 lambda);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DETAIL_MIXED_MODEL_FORMULA_H */
