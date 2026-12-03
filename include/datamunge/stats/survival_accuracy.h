/** @file survival_accuracy.h
 *  @brief Inverse-probability-of-censoring-weighted time-dependent AUC and (integrated) Brier
 *         scores for survival predictions.
 *
 *  Prediction matrices have one row per observation and one column per evaluation time.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, prefixed by
 *  the caller ("time_dependent_auc: need observations", "...: times must be finite and nonnegative",
 *  "...: need one prediction column per time and one row per observation", "...: times must be
 *  finite, nonnegative and increasing", "...: time beyond the support of the censoring
 *  distribution", "...: predictions must be finite", "time_dependent_auc: every time needs cases and
 *  controls", "brier_score: predicted survival must lie in [0, 1]"); DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/survival_accuracy.hpp (TimeDependentAuc, time_dependent_auc(), BrierScore,
 *  brier_score()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_SURVIVAL_ACCURACY_H
#define DATAMUNGE_STATS_SURVIVAL_ACCURACY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/survival.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Cumulative/dynamic time-dependent AUC with inverse-probability-of-censoring weights
 *         (C++ time_dependent_auc()).
 *  @param observations Times and event indicators.  @param n Their number.
 *  @param risk n x m risk scores, higher meaning earlier failure.
 *  @param times m evaluation times, increasing.  @param m Number of times.
 *  @param auc Receives m AUC values (caller buffer).
 *  @param cases Receives m case counts (caller buffer).
 *  @param controls Receives m control counts (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_time_dependent_auc(
    const datamunge_stats_SurvivalObservation* observations, size_t n, datamunge_cmat_f64 risk, const double* times,
    size_t m, double* auc, size_t* cases, size_t* controls);

/** @brief Summary of datamunge_stats_brier_score() (the scalar fields of C++ BrierScore). */
typedef struct datamunge_stats_BrierSummary {
  double integrated;      /**< Left-step integral of the Brier score over the grid divided by its length. */
  double null_integrated; /**< The same for the pooled Kaplan-Meier prediction. */
  double explained;       /**< 1 - integrated / null_integrated (0 when null_integrated is not positive). */
} datamunge_stats_BrierSummary;

/** @brief Brier scores with inverse-probability-of-censoring weights (C++ brier_score()).
 *  @param observations Times and event indicators.  @param n Their number.
 *  @param survival n x m predicted survival probabilities.
 *  @param times m evaluation times, increasing.  @param m Number of times.
 *  @param brier Receives m model Brier scores (caller buffer).
 *  @param null_brier Receives m Kaplan-Meier benchmark scores (caller buffer).
 *  @param summary Receives the integrated scores.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_brier_score(const datamunge_stats_SurvivalObservation* observations,
                                                            size_t n, datamunge_cmat_f64 survival, const double* times,
                                                            size_t m, double* brier, double* null_brier,
                                                            datamunge_stats_BrierSummary* summary);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVIVAL_ACCURACY_H */
