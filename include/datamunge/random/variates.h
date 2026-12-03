/** @file variates.h
 *  @brief Gamma, chi-square and binomial variates, and Dirichlet / Dirichlet–multinomial
 *         densities and samplers, drawn from a datamunge_random_Source.
 *
 *  Every sampler draws only through the source (and its normal spare), so equal engine states
 *  reproduce equal draws on every platform. C++: datamunge/random/variates.hpp and
 *  datamunge/random/simplex.hpp.
 */
#ifndef DATAMUNGE_RANDOM_VARIATES_H
#define DATAMUNGE_RANDOM_VARIATES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Gamma(shape, scale) draw (Marsaglia–Tsang).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("gamma_variate: shape and scale must be
 *          positive and finite"), or the source's error. */
DATAMUNGE_C_API datamunge_status datamunge_random_gamma_variate(datamunge_random_Source* source, double shape,
                                                               double scale, double* out);

/** @brief Chi-square(df) draw, a Gamma(df / 2, 2) draw ("chi_squared_variate: degrees of
 *  freedom must be positive and finite"). */
DATAMUNGE_C_API datamunge_status datamunge_random_chi_squared_variate(datamunge_random_Source* source, double df,
                                                                     double* out);

/** @brief Binomial(trials, probability) draw, exact for every trial count.
 *
 *  Knuth's beta splitting (TAOCP 3.4.1) halves the trials through Beta order-statistic draws
 *  until at most 64 remain, then counts successes by geometric gaps; expected work is
 *  O(log trials + trials * min(p, 1 - p)) for the remainder.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("binomial_variate: probability must be in
 *          [0, 1]") or the source's error. */
DATAMUNGE_C_API datamunge_status datamunge_random_binomial_variate(datamunge_random_Source* source, size_t trials,
                                                                  double probability, size_t* out);

/** @brief Validates Dirichlet concentrations ("Dirichlet: need at least one concentration",
 *  "Dirichlet: concentrations must be finite and positive"). */
DATAMUNGE_C_API datamunge_status datamunge_random_check_concentration(const double* concentration, size_t size);

/** @brief Normalized Dirichlet log density of @p point (-Inf off the open simplex).
 *  @param point Coordinates.  @param concentration Concentrations.  @param size Categories of both.
 *  @param out Receives the log density. */
DATAMUNGE_C_API datamunge_status datamunge_random_dirichlet_log_pdf(const double* point, size_t point_size,
                                                                   const double* concentration, size_t size,
                                                                   double* out);

/** @brief Dirichlet–multinomial log probability of @p counts (DATAMUNGE_OVERFLOW when the total
 *  count exceeds SIZE_MAX). */
DATAMUNGE_C_API datamunge_status datamunge_random_dirichlet_multinomial_log_pmf(const size_t* counts,
                                                                               size_t counts_size,
                                                                               const double* concentration,
                                                                               size_t size, double* out);

/** @brief Draws one Dirichlet vector into @p out (@p size values). */
DATAMUNGE_C_API datamunge_status datamunge_random_dirichlet_sample(datamunge_random_Source* source,
                                                                  const double* concentration, size_t size,
                                                                  double* out);

/** @brief Draws Dirichlet–multinomial counts summing to @p trials into @p out (@p size values). */
DATAMUNGE_C_API datamunge_status datamunge_random_dirichlet_multinomial_sample(datamunge_random_Source* source,
                                                                              size_t trials,
                                                                              const double* concentration,
                                                                              size_t size, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_RANDOM_VARIATES_H */
