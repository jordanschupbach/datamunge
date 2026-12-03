/** @file clock_synchronization.h
 *  @brief Berkeley clock synchronization (plain and Gusella-Zatti fault-tolerant averaging),
 *         the quartz drift law, and a simulator of Berkeley rounds over drifting clocks.
 *
 *  C++: datamunge/algorithms/clock_synchronization.hpp wraps this API
 *  (datamunge::algorithms::berkeley_sync, berkeley_sync_window, crystal_drift_ppm,
 *  simulate_berkeley_network). Cristian's algorithm lives in cristian.h.
 */
#ifndef DATAMUNGE_ALGORITHMS_CLOCK_SYNCHRONIZATION_H
#define DATAMUNGE_ALGORITHMS_CLOCK_SYNCHRONIZATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Settings for datamunge_algorithms_simulate_berkeley_network(). */
typedef struct datamunge_algorithms_BerkeleyNetworkOptions {
  double round_interval; /**< Seconds between synchronization rounds (C++ default 3600). */
  double min_delay;      /**< Smallest one-way message delay in seconds (default 0.002). */
  double max_delay;      /**< Largest one-way message delay in seconds (default 0.050). */
  double window;         /**< Fault-tolerant averaging window in seconds; 0 averages all (default 1). */
  size_t master;         /**< Index of the polling node (default 0). */
  bool synchronize;      /**< false lets the clocks drift freely (default true). */
  unsigned seed;         /**< Seed of the MT19937-64 stream for the message delays (default 1). */
} datamunge_algorithms_BerkeleyNetworkOptions;

/** @brief Simulation trace; node matrices are row-major `nodes x rounds` (`[i * rounds + k]`).
 *  Release with datamunge_algorithms_BerkeleyNetworkTrace_free(). */
typedef struct datamunge_algorithms_BerkeleyNetworkTrace {
  size_t nodes;        /**< Number of clocks. */
  size_t rounds;       /**< Number of rounds. */
  double* time_days;   /**< True time of each round in days (rounds entries). */
  double* before;      /**< Offset of node i just before round k. */
  double* after;       /**< Offset of node i just after round k. */
  double* skew_before; /**< Spread of the included clocks just before each round. */
  double* skew_after;  /**< Spread of the included clocks just after each round. */
  size_t* rejected;    /**< Clocks left out of each round's average. */
  int* included;       /**< 1 if node i was in round k's average. */
} datamunge_algorithms_BerkeleyNetworkTrace;

/** @brief The C++ default options (3600 s rounds, 2-50 ms delays, 1 s window, master 0, seed 1).
 *  @return The options. */
DATAMUNGE_C_API datamunge_algorithms_BerkeleyNetworkOptions datamunge_algorithms_berkeley_network_options_default(void);

/** @brief Releases the arrays of @p trace (NULL is ignored) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BerkeleyNetworkTrace_free(datamunge_algorithms_BerkeleyNetworkTrace* trace);

/** @brief Berkeley round: averages the clocks within @p outlier_margin of the master.
 *  @param clocks Clock readings.
 *  @param n Number of clocks (0 writes nothing and gives synchronized time 0).
 *  @param outlier_margin Clocks farther than this from the master are excluded; 0 disables.
 *  @param master Master index (read only when @p outlier_margin > 0).
 *  @param synchronized_time Receives the agreed time.
 *  @param adjustments Caller buffer of @p n corrections.
 *  @param included Caller buffer of @p n 0/1 inclusion flags.
 *  @return DATAMUNGE_OK; DATAMUNGE_OUT_OF_RANGE ("berkeley_sync: master out of range") when
 *          @p outlier_margin > 0 and @p master >= @p n > 0. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_berkeley_sync(const double* clocks, size_t n,
                                                                    double outlier_margin, size_t master,
                                                                    double* synchronized_time, double* adjustments,
                                                                    int* included);

/** @brief Gusella-Zatti fault-tolerant Berkeley round: averages the largest group of readings
 *         within an interval of width @p window (ties: smaller spread, then lower start).
 *  @param readings Clock readings.
 *  @param n Number of readings (0 writes nothing and gives synchronized time 0).
 *  @param window Group width; 0 or less averages every reading.
 *  @param synchronized_time Receives the average.
 *  @param adjustments Caller buffer of @p n corrections.
 *  @param included Caller buffer of @p n 0/1 inclusion flags.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_berkeley_sync_window(const double* readings, size_t n,
                                                                           double window, double* synchronized_time,
                                                                           double* adjustments, int* included);

/** @brief Quartz tuning-fork frequency error -coefficient * (T - T0)^2 in ppm.
 *  @param temperature_c Temperature in Celsius.
 *  @param turnover_c Turnover temperature T0 (typically 25).
 *  @param coefficient Parabolic coefficient in ppm per degree squared (typically 0.034).
 *  @return The rate error in ppm. */
DATAMUNGE_C_API double datamunge_algorithms_crystal_drift_ppm(double temperature_c, double turnover_c,
                                                             double coefficient);

/** @brief Simulates Berkeley synchronization of drifting clocks over many days.
 *
 *  Message delays are uniform on [min_delay, max_delay): `min + (max - min) * u` with u from
 *  datamunge_random_uniform01() over an MT19937-64 engine seeded with `options->seed`.
 *  @param drift_ppm Per node, a row of daily rate errors in ppm.
 *  @param lengths Length of each row.
 *  @param nodes Number of rows.
 *  @param options Settings.
 *  @param out Receives the trace (release with datamunge_algorithms_BerkeleyNetworkTrace_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulate_berkeley_network: no clocks or no
 *          days", "...: ragged drift table", "...: master out of range", "...: bad interval or
 *          delays"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_simulate_berkeley_network(
    const double* const* drift_ppm, const size_t* lengths, size_t nodes,
    const datamunge_algorithms_BerkeleyNetworkOptions* options, datamunge_algorithms_BerkeleyNetworkTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CLOCK_SYNCHRONIZATION_H */
