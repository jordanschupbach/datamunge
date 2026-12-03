/** @file cristian.h
 *  @brief Cristian clock synchronization: estimates, error bounds, interval analyses, controlled
 *         exchanges and smallest-radius probe selection.
 *
 *  C++: datamunge/algorithms/cristian.hpp wraps this API (datamunge::algorithms::cristian_estimate,
 *  cristian_error_bound, cristian_analyze, cristian_exchange, cristian_select).
 *
 *  Reference: Cristian (1989), Probabilistic clock synchronization, Distributed Computing 3, 146-158.
 */
#ifndef DATAMUNGE_ALGORITHMS_CRISTIAN_H
#define DATAMUNGE_ALGORITHMS_CRISTIAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One server reply observation and its delay assumptions. */
typedef struct datamunge_algorithms_CristianProbe {
  double server_time;         /**< Server clock at reply departure. */
  double round_trip_time;     /**< Request-to-receipt duration including processing. */
  double min_one_way_latency; /**< Lower bound on each network leg. */
  double server_processing;   /**< Known server residence duration. */
} datamunge_algorithms_CristianProbe;

/** @brief Admissible receipt-time interval of one probe. */
typedef struct datamunge_algorithms_CristianAnalysis {
  datamunge_algorithms_CristianProbe probe; /**< The observation. */
  double network_round_trip;                /**< RTT minus processing. */
  double lower_delay;                       /**< Minimum return delay. */
  double estimate_delay;                    /**< Half the network round trip. */
  double upper_delay;                       /**< Network round trip minus the minimum delay. */
  double error_bound;                       /**< estimate_delay minus the minimum delay. */
  double lower_time;                        /**< server_time + lower_delay. */
  double estimate;                          /**< server_time + estimate_delay. */
  double upper_time;                        /**< server_time + upper_delay. */
} datamunge_algorithms_CristianAnalysis;

/** @brief A controlled exchange with known one-way delays. */
typedef struct datamunge_algorithms_CristianExchange {
  double outbound_delay;                          /**< Request delay. */
  double return_delay;                            /**< Reply delay. */
  datamunge_algorithms_CristianAnalysis analysis; /**< Interval from the exchange's RTT. */
  double receipt_time;                            /**< server_time + return_delay. */
  double model_error;                             /**< (outbound - return)/2. */
} datamunge_algorithms_CristianExchange;

/** @brief Analyses of several probes and the first with the smallest radius.
 *  Release with datamunge_algorithms_CristianSelection_free(). */
typedef struct datamunge_algorithms_CristianSelection {
  bool has_probe;                                 /**< Whether any probe exists. */
  size_t index;                                   /**< Selected probe (0 when empty). */
  datamunge_algorithms_CristianAnalysis* probes;  /**< probe_count analyses in input order. */
  size_t probe_count;                             /**< Number of analyses. */
} datamunge_algorithms_CristianSelection;

/** @brief server_time + round_trip_time/2.
 *  @param server_time Server timestamp.
 *  @param round_trip_time Nonnegative RTT.
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cristian: invalid timestamp or RTT");
 *          DATAMUNGE_OVERFLOW ("Cristian: half-duration underflow", "Cristian: timestamp overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cristian_estimate(double server_time, double round_trip_time,
                                                                        double* out);

/** @brief round_trip_time/2 - min_one_way_latency.
 *  @param round_trip_time Nonnegative RTT.
 *  @param min_one_way_latency Nonnegative minimum one-way delay.
 *  @param out Receives the bound.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cristian: invalid delay parameters",
 *          "Cristian: infeasible minimum latency"); DATAMUNGE_OVERFLOW ("Cristian: half-duration
 *          underflow", "Cristian: positive radius underflow"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cristian_error_bound(double round_trip_time,
                                                                           double min_one_way_latency, double* out);

/** @brief Validates one probe and computes its interval.
 *  @param probe The observation.
 *  @param out Receives the analysis.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cristian: invalid observation", error-bound
 *          errors); DATAMUNGE_OVERFLOW ("Cristian: unrepresentable duration or timestamp", ...). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cristian_analyze(const datamunge_algorithms_CristianProbe* probe,
                                                                       datamunge_algorithms_CristianAnalysis* out);

/** @brief Simulates one exchange with known delays.
 *  @param server_time Server timestamp.
 *  @param outbound_delay Request delay.
 *  @param server_processing Residence duration.
 *  @param return_delay Reply delay.
 *  @param min_one_way_latency Minimum one-way delay.
 *  @param out Receives the exchange.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Cristian: invalid controlled exchange");
 *          DATAMUNGE_OVERFLOW ("Cristian: residence hides network duration", "Cristian: rounding
 *          invalidates network interval", "Cristian: nonzero model error underflow", ...). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cristian_exchange(double server_time, double outbound_delay,
                                                                        double server_processing, double return_delay,
                                                                        double min_one_way_latency,
                                                                        datamunge_algorithms_CristianExchange* out);

/** @brief Analyzes every probe (all validated first) and selects the smallest radius.
 *  @param probes Observations.
 *  @param count Number of observations.
 *  @param max_probes Budget on @p count; zero disables it.
 *  @param out Receives the selection (zeroed on failure).
 *  @return DATAMUNGE_OK; analysis errors; DATAMUNGE_LENGTH_ERROR ("Cristian: complete probe cap
 *          exceeded"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cristian_select(const datamunge_algorithms_CristianProbe* probes,
                                                                      size_t count, size_t max_probes,
                                                                      datamunge_algorithms_CristianSelection* out);

/** @brief Releases a selection and zeroes it (NULL is ignored).
 *  @param selection The selection. */
DATAMUNGE_C_API void datamunge_algorithms_CristianSelection_free(datamunge_algorithms_CristianSelection* selection);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CRISTIAN_H */
