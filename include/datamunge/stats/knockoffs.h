/** @file knockoffs.h
 *  @brief Model-X Gaussian knockoffs: the equicorrelated or SDP diagonal, knockoff draws and
 *         the knockoff(+) filter.
 *
 *  The SDP diagonal maximizes sum(s) over 0 <= s <= 1 with 2G - diag(s) PSD (G the correlation
 *  matrix) by a primal log-barrier Newton path. Knockoff rows are X - (X - mu) Sigma^{-1} D + Z C
 *  with C the symmetric square root of 2D - D Sigma^{-1} D and Z standard normal: library
 *  Box-Muller normals over an MT19937-64 engine, drawn row by row.
 *
 *  C++: datamunge/stats/knockoffs.hpp wraps this API.
 *
 *  References: R. F. Barber and E. J. Candes (2015), Controlling the false discovery rate via
 *  knockoffs, Annals of Statistics 43(5); E. Candes, Y. Fan, L. Janson and J. Lv (2018),
 *  Panning for gold: model-X knockoffs, JRSS B 80(3).
 */
#ifndef DATAMUNGE_STATS_KNOCKOFFS_H
#define DATAMUNGE_STATS_KNOCKOFFS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Rule for the knockoff diagonal (same order as KnockoffScale). */
typedef enum datamunge_stats_KnockoffScale {
  DATAMUNGE_STATS_KNOCKOFF_SCALE_EQUICORRELATED, /**< Common s_j = min(1, 2 lambda_min(G)). */
  DATAMUNGE_STATS_KNOCKOFF_SCALE_SDP             /**< Semidefinite program. */
} datamunge_stats_KnockoffScale;

/** @brief Knockoff construction options (C++ defaults: sdp, no diagonal, seed 1). */
typedef struct datamunge_stats_GaussianKnockoffOptions {
  datamunge_stats_KnockoffScale scale; /**< Rule for s when no diagonal is given. */
  const double* diagonal;              /**< Caller-chosen s on the covariance scale, or NULL. */
  size_t diagonal_size;                /**< Entries of @p diagonal (0: use @p scale). */
  uint64_t seed;                       /**< MT19937-64 seed of the Gaussian innovations. */
} datamunge_stats_GaussianKnockoffOptions;

/** @brief Library-owned knockoff draw; release with datamunge_stats_GaussianKnockoffs_clear(). */
typedef struct datamunge_stats_GaussianKnockoffs {
  size_t rows;                    /**< n. */
  size_t cols;                    /**< p. */
  double* knockoffs;              /**< n x p knockoff matrix, row-major. */
  double* diagonal;               /**< p values s on the covariance scale. */
  double* conditional_covariance; /**< p x p matrix 2D - D Sigma^{-1} D, row-major. */
} datamunge_stats_GaussianKnockoffs;

/** @brief Feature statistics W_j from predictors, knockoffs and response.
 *  @param predictors n x p predictors.  @param knockoffs n x p knockoffs.
 *  @param response n responses.  @param n Rows.
 *  @param statistics Receives p values.
 *  @param userdata The pointer given with the callback.
 *  @return DATAMUNGE_OK, or a failure that stops the filter. */
typedef datamunge_status (*datamunge_stats_KnockoffStatistic)(datamunge_cmat_f64 predictors,
                                                              datamunge_cmat_f64 knockoffs, const double* response,
                                                              size_t n, double* statistics, void* userdata);

/** @brief Knockoff filter options (C++ defaults: 0.1, true, default knockoff options). */
typedef struct datamunge_stats_KnockoffFilterOptions {
  double fdr;                                        /**< Target FDR in (0, 1). */
  bool plus;                                         /**< Knockoff+ (offset 1). */
  datamunge_stats_GaussianKnockoffOptions knockoffs; /**< Knockoff construction. */
} datamunge_stats_KnockoffFilterOptions;

/** @brief Library-owned filter result; release with datamunge_stats_KnockoffFilterResult_clear(). */
typedef struct datamunge_stats_KnockoffFilterResult {
  datamunge_stats_GaussianKnockoffs draw; /**< Knockoffs passed to the statistic. */
  double* statistics;                     /**< p statistics W_j. */
  double threshold;                       /**< Selection threshold (infinity when none). */
  size_t* selected;                       /**< Selected predictors, ascending. */
  size_t selected_count;                  /**< Number selected. */
} datamunge_stats_KnockoffFilterResult;

/** @brief Releases a draw and zeroes it (NULL is accepted).  @param draw The draw. */
DATAMUNGE_C_API void datamunge_stats_GaussianKnockoffs_clear(datamunge_stats_GaussianKnockoffs* draw);

/** @brief Releases a filter result and zeroes it (NULL is accepted).  @param result The result. */
DATAMUNGE_C_API void datamunge_stats_KnockoffFilterResult_clear(datamunge_stats_KnockoffFilterResult* result);

/** @brief The knockoff diagonal s on the covariance scale.
 *  @param covariance p x p finite symmetric positive definite covariance.
 *  @param scale Equicorrelated or SDP.
 *  @param out Receives p values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knockoffs: covariance must be a nonempty
 *          finite square matrix", "knockoffs: covariance must be symmetric", "knockoffs:
 *          covariance must be positive definite"); DATAMUNGE_RUNTIME_ERROR ("knockoffs: SDP
 *          iterate left the feasible region", "knockoffs: SDP Newton system is singular",
 *          eigensolver); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_knockoff_diagonal(datamunge_cmat_f64 covariance,
                                                                   datamunge_stats_KnockoffScale scale, double* out);

/** @brief Draws one Gaussian knockoff matrix.
 *  @param predictors n x p finite predictors.  @param mean p means.  @param nmean Its length.
 *  @param covariance p x p covariance.  @param options Options.
 *  @param out Receives the draw (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knockoffs: predictors, mean and
 *          covariance dimensions disagree", "knockoffs: predictors must be finite", "knockoffs:
 *          diagonal must hold p finite nonnegative values", "knockoffs: diagonal makes the
 *          conditional covariance indefinite", covariance errors); as
 *          datamunge_stats_knockoff_diagonal(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gaussian_knockoffs(
    datamunge_cmat_f64 predictors, const double* mean, size_t nmean, datamunge_cmat_f64 covariance,
    const datamunge_stats_GaussianKnockoffOptions* options, datamunge_stats_GaussianKnockoffs* out);

/** @brief Knockoff(+) threshold: the smallest t in {0, |W_j|} with
 *         (offset + #{W_j <= -t}) / max(1, #{W_j >= t}) <= fdr (infinity if none).
 *  @param statistics W values.  @param n Their number.  @param fdr Target in (0, 1).
 *  @param plus Offset 1 (knockoff+) or 0.  @param out Receives the threshold.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knockoffs: statistics must be finite and
 *          fdr in (0, 1)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_knockoff_threshold(const double* statistics, size_t n, double fdr,
                                                                    bool plus, double* out);

/** @brief Draws knockoffs, computes W with @p statistic and selects W_j >= threshold.
 *  @param predictors n x p predictors.  @param response n finite responses.
 *  @param nresponse Its length (must be n).  @param mean p means.  @param nmean Its length.
 *  @param covariance p x p covariance.  @param statistic Statistic callback (non-NULL).
 *  @param userdata Passed to @p statistic.  @param options Options.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("knockoffs: statistic is empty or response
 *          is invalid", "knockoffs: fdr must lie in (0, 1)"); the callback's status; as
 *          datamunge_stats_gaussian_knockoffs() and datamunge_stats_knockoff_threshold(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_knockoff_filter(
    datamunge_cmat_f64 predictors, const double* response, size_t nresponse, const double* mean, size_t nmean,
    datamunge_cmat_f64 covariance, datamunge_stats_KnockoffStatistic statistic, void* userdata,
    const datamunge_stats_KnockoffFilterOptions* options, datamunge_stats_KnockoffFilterResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_KNOCKOFFS_H */
