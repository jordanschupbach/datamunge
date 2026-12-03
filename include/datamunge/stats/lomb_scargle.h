/** @file lomb_scargle.h
 *  @brief Generalized (floating-mean) Lomb-Scargle periodogram for irregular sampling, with the
 *         automatic frequency grid, false-alarm calibration and sinusoid model.
 *
 *  C++: datamunge/stats/lomb_scargle.hpp wraps this API.
 *
 *  Every data function takes times @p t (n values), values @p y (ny values) and uncertainties
 *  @p dy (ndy values, 0 for unit weights); unequal lengths are rejected with the C++ messages.
 *
 *  References: Zechmeister and Kürster (2009), A&A 496; VanderPlas (2018), ApJS 236; Baluev
 *  (2008), MNRAS 385.
 */
#ifndef DATAMUNGE_STATS_LOMB_SCARGLE_H
#define DATAMUNGE_STATS_LOMB_SCARGLE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Normalization of the power (as Astropy's LombScargle). */
typedef enum datamunge_stats_LombScargleNormalization {
  DATAMUNGE_STATS_LOMB_SCARGLE_STANDARD = 0, /**< 1 - chi2_sin / chi2_0. */
  DATAMUNGE_STATS_LOMB_SCARGLE_MODEL = 1,    /**< chi2_0 / chi2_sin - 1. */
  DATAMUNGE_STATS_LOMB_SCARGLE_LOG = 2,      /**< ln(chi2_0 / chi2_sin). */
  DATAMUNGE_STATS_LOMB_SCARGLE_PSD = 3       /**< (chi2_0 - chi2_sin) / 2. */
} datamunge_stats_LombScargleNormalization;

/** @brief False-alarm approximation for the highest peak. */
typedef enum datamunge_stats_FalseAlarmMethod {
  DATAMUNGE_STATS_FALSE_ALARM_SINGLE = 0, /**< One pre-chosen frequency. */
  DATAMUNGE_STATS_FALSE_ALARM_NAIVE = 1,  /**< 1 - (1 - p1)^Neff. */
  DATAMUNGE_STATS_FALSE_ALARM_DAVIES = 2, /**< Davies upper bound. */
  DATAMUNGE_STATS_FALSE_ALARM_BALUEV = 3  /**< Baluev (2008) alias-free approximation. */
} datamunge_stats_FalseAlarmMethod;

/** @brief Options (see datamunge_stats_lomb_scargle_options_default()). */
typedef struct datamunge_stats_LombScargleOptions {
  int fit_mean;                                           /**< Fit an offset at each frequency. */
  int center_data;                                        /**< Subtract the weighted mean first. */
  datamunge_stats_LombScargleNormalization normalization; /**< Power units. */
  double samples_per_peak;                                /**< Grid points per peak width 1/T. */
  double nyquist_factor;                                  /**< Upper frequency as a multiple of n/(2T). */
  int has_minimum_frequency;                              /**< Whether minimum_frequency is set. */
  double minimum_frequency;                               /**< Lower grid limit (default half a step). */
  int has_maximum_frequency;                              /**< Whether maximum_frequency is set. */
  double maximum_frequency;                               /**< Upper grid limit. */
  datamunge_stats_FalseAlarmMethod method;                /**< False-alarm approximation. */
} datamunge_stats_LombScargleOptions;

/** @brief Periodogram over the automatic grid. Release with datamunge_stats_LombScargleResult_free(). */
typedef struct datamunge_stats_LombScargleResult {
  double* frequencies;            /**< Evenly spaced grid. */
  double* power;                  /**< Power at each frequency. */
  size_t count;                   /**< Grid size. */
  double best_frequency;          /**< Frequency of the highest power. */
  double best_power;              /**< Highest power. */
  double false_alarm_probability; /**< False-alarm probability of the highest peak. */
  double offset;                  /**< Fitted mean level at the best frequency. */
  double amplitude;               /**< Fitted semi-amplitude at the best frequency. */
} datamunge_stats_LombScargleResult;

/** @brief The C++ default options (fit and center, standard, 5 samples per peak, Nyquist factor 5, Baluev). */
DATAMUNGE_C_API datamunge_stats_LombScargleOptions datamunge_stats_lomb_scargle_options_default(void);

/** @brief Power at the given frequencies.
 *  @param power Receives @p nf values (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle_power(const double* t, size_t n, const double* y, size_t ny,
                                                                    const double* dy, size_t ndy,
                                                                    const double* frequencies, size_t nf,
                                                                    const datamunge_stats_LombScargleOptions* options,
                                                                    double* power);

/** @brief Automatic frequency grid (Astropy's autofrequency).
 *  @param frequencies Receives the library-allocated grid (release with datamunge_free()).
 *  @param count Receives its size.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR (grid too large) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle_frequencies(const double* t, size_t n,
                                                                          const datamunge_stats_LombScargleOptions* options,
                                                                          double** frequencies, size_t* count);

/** @brief Periodogram over the automatic grid, best peak, its false-alarm probability and fit.
 *  @return As datamunge_stats_lomb_scargle_power() and the false-alarm and grid functions. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle(const double* t, size_t n, const double* y, size_t ny,
                                                              const double* dy, size_t ndy,
                                                              const datamunge_stats_LombScargleOptions* options,
                                                              datamunge_stats_LombScargleResult* out);

/** @brief Releases the arrays of @p r (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_LombScargleResult_free(datamunge_stats_LombScargleResult* r);

/** @brief Probability that noise alone gives a highest peak at least @p power.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle_false_alarm_probability(
    double power, const double* t, size_t n, const double* y, size_t ny, const double* dy, size_t ndy,
    const datamunge_stats_LombScargleOptions* options, double* out);

/** @brief Peak power whose false-alarm probability equals @p probability (bisection).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle_false_alarm_level(
    double probability, const double* t, size_t n, const double* y, size_t ny, const double* dy, size_t ndy,
    const datamunge_stats_LombScargleOptions* options, double* out);

/** @brief Best-fitting sinusoid at @p frequency evaluated at @p t_fit.
 *  @param out Receives @p nfit values (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lomb_scargle_model(const double* t, size_t n, const double* y, size_t ny,
                                                                    const double* dy, size_t ndy, double frequency,
                                                                    const double* t_fit, size_t nfit,
                                                                    const datamunge_stats_LombScargleOptions* options,
                                                                    double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LOMB_SCARGLE_H */
