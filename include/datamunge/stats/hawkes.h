/** @file hawkes.h
 *  @brief Univariate Hawkes process with exponential kernel: log-likelihood, maximum
 *         likelihood fit, Ogata thinning simulation and time-rescaling residuals.
 *
 *  Intensity lambda(t) = mu + alpha sum_{t_i < t} exp(-beta (t - t_i)). The log-likelihood
 *  over [0, T] uses Ozaki's O(n) recursion with its analytic gradient. The fit runs damped
 *  Newton on (log mu, log alpha, log beta) from nine starts (central-difference Hessian) and
 *  reports standard errors from the inverse observed information on the natural scale.
 *  Simulation draws from a SplitMix64 engine.
 *
 *  C++: datamunge/stats/hawkes.hpp wraps this API.
 *
 *  Reference: A. G. Hawkes (1971), Spectra of some self-exciting and mutually exciting point
 *  processes, Biometrika 58(1), 83-90; T. Ozaki (1979), Maximum likelihood estimation of
 *  Hawkes' self-exciting point processes, Annals of the Institute of Statistical Mathematics
 *  31(1), 145-155; Y. Ogata (1981), On Lewis' simulation method for point processes, IEEE
 *  Transactions on Information Theory 27(1), 23-31.
 */
#ifndef DATAMUNGE_STATS_HAWKES_H
#define DATAMUNGE_STATS_HAWKES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Parameters (C++ defaults: 1, 0.5, 1). */
typedef struct datamunge_stats_HawkesParameters {
  double mu;    /**< Baseline rate. */
  double alpha; /**< Jump in intensity after each event. */
  double beta;  /**< Exponential decay rate. */
} datamunge_stats_HawkesParameters;

/** @brief Log-likelihood of event times on [0, end_time].
 *  @param times Positive, finite, strictly increasing event times.
 *  @param n Number of events.
 *  @param params Positive finite parameters.
 *  @param end_time Observation end, at or after the last event (NaN: the last event).
 *  @param out Receives the log-likelihood.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for bad parameters, times or end time. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hawkes_log_likelihood(const double* times, size_t n,
                                                                       const datamunge_stats_HawkesParameters* params,
                                                                       double end_time, double* out);

/** @brief Fit settings (C++ defaults: NaN, 200). */
typedef struct datamunge_stats_HawkesFitOptions {
  double end_time;       /**< Observation end (NaN: last event). */
  size_t max_iterations; /**< Newton iterations per start. */
} datamunge_stats_HawkesFitOptions;

/** @brief Maximum likelihood fit. */
typedef struct datamunge_stats_HawkesFit {
  datamunge_stats_HawkesParameters parameters; /**< MLE of (mu, alpha, beta). */
  double standard_errors[3];                   /**< SEs of mu, alpha, beta (NaN if unavailable). */
  double log_likelihood;                       /**< Maximised log-likelihood. */
  double branching_ratio;                      /**< alpha / beta. */
  double aic;                                  /**< -2 log_likelihood + 6. */
  size_t iterations;                           /**< Newton iterations of the best start. */
  bool converged;                              /**< Whether the gradient vanished at the optimum. */
} datamunge_stats_HawkesFit;

/** @brief Fits (mu, alpha, beta) by maximum likelihood.
 *  @param times At least three valid event times.
 *  @param n Number of events.
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for too few events or bad times. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hawkes_fit(const double* times, size_t n,
                                                            const datamunge_stats_HawkesFitOptions* options,
                                                            datamunge_stats_HawkesFit* out);

/** @brief Simulates event times on (0, end_time] by Ogata thinning.
 *  @param params Positive finite parameters.
 *  @param end_time Positive finite horizon.
 *  @param seed SplitMix64 seed.
 *  @param out Receives library-owned times (release with datamunge_free(); NULL when none).
 *  @param count Receives the number of events.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for bad parameters or horizon;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hawkes_simulate(const datamunge_stats_HawkesParameters* params,
                                                                 double end_time, uint64_t seed, double** out,
                                                                 size_t* count);

/** @brief Time-rescaling residuals: compensator increments between consecutive events
 *         (i.i.d. Exp(1) under a correct model).
 *  @param times Valid event times.
 *  @param n Number of events.
 *  @param params Positive finite parameters.
 *  @param out Receives @p n values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for bad parameters or times. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hawkes_residuals(const double* times, size_t n,
                                                                  const datamunge_stats_HawkesParameters* params,
                                                                  double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HAWKES_H */
