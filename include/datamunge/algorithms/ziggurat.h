/** @file ziggurat.h
 *  @brief Marsaglia-Tsang Ziggurat standard-normal sampler: tables, sampling, path
 *         diagnostics, envelope plot and Gaussian measurement simulation.
 *
 *  C++: datamunge/algorithms/ziggurat.hpp (class ZigguratNormal) wraps this API; the class keeps
 *  its boundary and ratio tables and passes them here as a datamunge_algorithms_ZigguratTables.
 *  Uniform draws come from datamunge_random_uniform01() and the strip index from
 *  datamunge_random_uniform_u64() (the C++ original used <random> distributions).
 *
 *  Reference: G. Marsaglia and W. W. Tsang (2000), The Ziggurat Method for Generating Random
 *  Variables, Journal of Statistical Software 5(8).
 */
#ifndef DATAMUNGE_ALGORITHMS_ZIGGURAT_H
#define DATAMUNGE_ALGORITHMS_ZIGGURAT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed Ziggurat tables (as filled by datamunge_algorithms_ziggurat_tables()). */
typedef struct datamunge_algorithms_ZigguratTables {
  size_t layers;       /**< Strip count n (128 or 256). */
  const double* x;     /**< n + 1 decreasing boundaries: x[0] = V/f(r), x[1] = r, x[n] = 0. */
  const double* ratio; /**< n fast-path thresholds x[i+1] / x[i]. */
} datamunge_algorithms_ZigguratTables;

/** @brief Sampling path counters. */
typedef struct datamunge_algorithms_ZigguratCounters {
  uint64_t proposals;   /**< Outer strip proposals. */
  uint64_t fast;        /**< Inner-rectangle returns. */
  uint64_t wedge;       /**< Curved-wedge returns. */
  uint64_t tail;        /**< Tail returns. */
  uint64_t rejected;    /**< Rejected outer strip proposals. */
  uint64_t tail_trials; /**< Tail proposal attempts, including successes. */
} datamunge_algorithms_ZigguratCounters;

/** @brief One-row diagnostics table (C++ ZigguratNormal::diagnostics columns). */
typedef struct datamunge_algorithms_ZigguratDiagnostics {
  double layers;                     /**< Strip count. */
  double draws;                      /**< Number of draws. */
  double proposals;                  /**< Outer proposals. */
  double fast;                       /**< Fast returns. */
  double wedge;                      /**< Wedge returns. */
  double tail;                       /**< Tail returns. */
  double rejected;                   /**< Rejections. */
  double tail_trials;                /**< Tail attempts. */
  double fast_per_proposal;          /**< fast / proposals. */
  double expected_fast_per_proposal; /**< Mean ratio. */
  double expected_acceptance;        /**< sqrt(pi/2) / (n V). */
} datamunge_algorithms_ZigguratDiagnostics;

/** @brief One simulated measurement row (C++ simulate_measurements output columns). */
typedef struct datamunge_algorithms_ZigguratMeasurement {
  double mc_mean;         /**< Welford mean of the draws. */
  double mc_sd;           /**< Sample standard deviation of the draws. */
  double mc_positive;     /**< Fraction of positive draws. */
  double normal_positive; /**< Normal P(X > 0). */
  double mc_positive_se;  /**< Binomial standard error of the positive fraction. */
} datamunge_algorithms_ZigguratMeasurement;

/** @brief Builds the tables of an @p layers-strip Ziggurat.
 *  @param layers 128 or 256.
 *  @param x Receives layers + 1 boundaries.  @param ratio Receives layers thresholds.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ZigguratNormal: layers must be 128 or 256"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_tables(size_t layers, double* x, double* ratio);

/** @brief One standard-normal draw.
 *  @param t Tables.  @param source Uniform source.  @param counts Counters to bump (NULL for none).
 *  @param out Receives the draw.
 *  @return DATAMUNGE_OK or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_sample(const datamunge_algorithms_ZigguratTables* t,
                                                                      datamunge_random_Source* source,
                                                                      datamunge_algorithms_ZigguratCounters* counts,
                                                                      double* out);

/** @brief @p count draws of N(mean, sd^2) from an MT19937-64 stream seeded with @p seed.
 *  @param out Receives count values (datamunge_alloc(); NULL when count is zero).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ZigguratNormal::draw: invalid mean or sd");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_draw(const datamunge_algorithms_ZigguratTables* t,
                                                                    size_t count, uint64_t seed, double mean,
                                                                    double sd, double** out);

/** @brief Strip density bounds and rectangle areas.
 *  @param lower,upper,area Each receive layers values. */
DATAMUNGE_C_API void datamunge_algorithms_ziggurat_table(const datamunge_algorithms_ZigguratTables* t, double* lower,
                                                         double* upper, double* area);

/** @brief Draws every @p stride-th strip rectangle over exp(-x^2/2).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_envelope: stride must be positive");
 *          or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_plot_envelope(
    datamunge_plot_PlotBuilder* p, const datamunge_algorithms_ZigguratTables* t, size_t stride);

/** @brief Path counters over @p count draws from MT19937-64(@p seed).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("diagnostics: count must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_diagnostics(
    const datamunge_algorithms_ZigguratTables* t, size_t count, uint64_t seed,
    datamunge_algorithms_ZigguratDiagnostics* out);

/** @brief Checks a simulation draw count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_measurements: need at least two draws"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_check_draws(size_t count);

/** @brief Simulates one measurement N(mu, sd^2) @p count times from @p source.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_measurements: need at least two
 *          draws", "simulate_measurements: invalid mean or standard error"); or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ziggurat_measure(const datamunge_algorithms_ZigguratTables* t,
                                                                       datamunge_random_Source* source, double mu,
                                                                       double sd, size_t count,
                                                                       datamunge_algorithms_ZigguratMeasurement* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ZIGGURAT_H */
