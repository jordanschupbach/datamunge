/** @file circular.h
 *  @brief Circular statistics (Fisher 1993; Mardia and Jupp 2000): trigonometric moments,
 *         spread and mean-direction intervals, von Mises sampling, density helpers and fitting,
 *         and the Rayleigh and Kuiper tests of uniformity.
 *
 *  Angles are radians. Seeded draws use SplitMix64 uniforms (random.h). The modified Bessel
 *  function I0 is the library's own series. C++: datamunge/stats/circular.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_CIRCULAR_H
#define DATAMUNGE_STATS_CIRCULAR_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief p-th trigonometric moment (C++ TrigonometricMoment). */
typedef struct datamunge_stats_TrigonometricMoment {
  double direction;        /**< atan2(S_p, C_p) (NaN when the resultant is below 1e-12). */
  double resultant_length; /**< sqrt(C_p^2 + S_p^2). */
  double cosine;           /**< C_p. */
  double sine;             /**< S_p. */
} datamunge_stats_TrigonometricMoment;

/** @brief Descriptive summary of a circular sample (C++ CircularSummary). */
typedef struct datamunge_stats_CircularSummary {
  size_t n;                     /**< Sample size. */
  double mean_direction;        /**< Mean direction (NaN if R < 1e-12). */
  double resultant_length;      /**< Mean resultant length R. */
  double circular_variance;     /**< 1 - R. */
  double circular_sd;           /**< sqrt(-2 log R). */
  double angular_deviation;     /**< sqrt(2 (1 - R)). */
  double second_central_cosine; /**< Mean of cos 2(theta - mean). */
  double circular_dispersion;   /**< (1 - rho2) / (2 R^2). */
  double standard_error;        /**< sqrt(dispersion / n). */
  double lower;                 /**< Lower end of the mean-direction interval. */
  double upper;                 /**< Upper end (NaN when the interval is the whole circle). */
} datamunge_stats_CircularSummary;

/** @brief Result of a test of uniformity (C++ CircularTest). */
typedef struct datamunge_stats_CircularTest {
  double statistic;           /**< Test statistic. */
  double p_value;             /**< Analytic p-value. */
  double monte_carlo_p_value; /**< Simulated p-value; NaN without simulations. */
} datamunge_stats_CircularTest;

/** @brief Monte Carlo settings of the tests (C++ CircularTestOptions). */
typedef struct datamunge_stats_CircularTestOptions {
  size_t   simulations; /**< Uniform samples simulated under the null (0 skips). Default 0. */
  uint64_t seed;        /**< SplitMix64 seed. Default 1. */
} datamunge_stats_CircularTestOptions;

/** @brief Options of von Mises fitting (C++ VonMisesFitOptions). */
typedef struct datamunge_stats_VonMisesFitOptions {
  double mean_direction;  /**< Known mu (NaN estimates it). Default NaN. */
  int    exact_inverse;   /**< Solve A1(kappa) = R exactly (else Fisher's approximation). Default 1. */
  int    bias_correction; /**< Best-Fisher small-sample correction. Default 0. */
  double confidence;      /**< Coverage of the intervals. Default 0.95. */
} datamunge_stats_VonMisesFitOptions;

/** @brief Von Mises maximum likelihood fit (C++ VonMisesFit). */
typedef struct datamunge_stats_VonMisesFit {
  size_t n;                     /**< Sample size. */
  double mean_direction;        /**< mu-hat (or the known value); NaN when undefined. */
  double concentration;         /**< kappa-hat. */
  double mean_se;               /**< Standard error of mu-hat. */
  double concentration_se;      /**< Standard error of kappa-hat. */
  double resultant_length;      /**< Mean of cos(theta - mu-hat). */
  double log_likelihood;        /**< At the estimates. */
  double aic;                   /**< -2 log L + 2 parameters. */
  double mean_lower;            /**< Wald interval for mu. */
  double mean_upper;            /**< Upper end of the mean interval. */
  double concentration_lower;   /**< Profile-likelihood interval for kappa. */
  double concentration_upper;   /**< Upper end of the profile interval. */
  double rayleigh_p_value;      /**< Rayleigh test of uniformity. */
  int    boundary;              /**< kappa-hat is 0. */
  int    vanishing_resultant;   /**< The Rayleigh p-value exceeds 1 - confidence. */
} datamunge_stats_VonMisesFit;

/** @brief Hypothesised CDF on [0, 2 pi) for the Kuiper test. */
typedef datamunge_status (*datamunge_stats_CircularCdf)(double angle, double* out, void* user);

/** @brief The defaults of datamunge_stats_CircularTestOptions. */
DATAMUNGE_C_API datamunge_stats_CircularTestOptions datamunge_stats_CircularTestOptions_default(void);
/** @brief The defaults of datamunge_stats_VonMisesFitOptions. */
DATAMUNGE_C_API datamunge_stats_VonMisesFitOptions datamunge_stats_VonMisesFitOptions_default(void);

/** @brief The @p order-th trigonometric moment about zero.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("trigonometric_moment: need a nonempty
 *          sample of finite angles", "trigonometric_moment: order must be at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_trigonometric_moment(const double* angles, size_t n, size_t order,
                                                                      datamunge_stats_TrigonometricMoment* out);

/** @brief Mean direction, spread and the large-sample interval for the mean direction.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("circular_summary: need a nonempty sample of
 *          finite angles", "circular_summary: confidence must be in (0, 1)"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_circular_summary(const double* angles, size_t n, double confidence,
                                                                  datamunge_stats_CircularSummary* out);

/** @brief Bootstrap interval for the mean direction (out: {lower, upper}).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (sample, "need n >= 2, confidence in (0, 1) and at
 *          least 100 replicates", "the mean resultant is zero") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_circular_mean_bootstrap_interval(const double* angles, size_t n,
                                                                                  double confidence,
                                                                                  size_t replicates, uint64_t seed,
                                                                                  double out[2]);

/** @brief Draws @p n von Mises angles (Best and Fisher 1979) into @p out.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("von_mises_sample: need a finite mean and a
 *          nonnegative finite concentration"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_sample(size_t n, double mean_direction,
                                                                  double concentration, uint64_t seed, double* out);

/** @brief Rayleigh test of uniformity against a unimodal alternative.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("rayleigh_test: need a nonempty sample of
 *          finite angles"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_rayleigh_test(const double* angles, size_t n,
                                                               const datamunge_stats_CircularTestOptions* options,
                                                               datamunge_stats_CircularTest* out);

/** @brief Rayleigh test against a specified mean direction (V test).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (sample, "rayleigh_test_direction: the
 *          direction must be finite"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_rayleigh_test_direction(
    const double* angles, size_t n, double direction, const datamunge_stats_CircularTestOptions* options,
    datamunge_stats_CircularTest* out);

/** @brief Kuiper test of fit to @p cdf (NULL: the uniform distribution).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (sample, "kuiper_test: the CDF must return values
 *          in [0, 1]"), DATAMUNGE_NO_MEMORY or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_kuiper_test(const double* angles, size_t n,
                                                             datamunge_stats_CircularCdf cdf, void* user,
                                                             const datamunge_stats_CircularTestOptions* options,
                                                             datamunge_stats_CircularTest* out);

/** @brief A1(kappa) = I1(kappa) / I0(kappa).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("von_mises_a1: the concentration must be
 *          nonnegative") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_a1(double concentration, double* out);

/** @brief Inverse of A1 by Newton iteration.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("von_mises_a1_inverse: the resultant length must
 *          be in [0, 1]") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_a1_inverse(double resultant_length, double* out);

/** @brief Von Mises log-likelihood.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT (sample, "von_mises_log_likelihood: need a
 *          finite mean and concentration >= 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_log_likelihood(const double* angles, size_t n,
                                                                          double mean_direction,
                                                                          double concentration, double* out);

/** @brief Von Mises CDF on [0, 2 pi).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("von_mises_cdf: need finite inputs and
 *          concentration >= 0") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_cdf(double angle, double mean_direction,
                                                               double concentration, double* out);

/** @brief Von Mises maximum likelihood fit with intervals.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (sample, "von_mises_fit: need two or more angles
 *          and confidence in (0, 1)", "von_mises_fit: the known mean direction must be finite") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_von_mises_fit(const double* angles, size_t n,
                                                               const datamunge_stats_VonMisesFitOptions* options,
                                                               datamunge_stats_VonMisesFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CIRCULAR_H */
