/** @file clarke_wright.h
 *  @brief Clarke-Wright parallel savings heuristic for the capacitated vehicle routing problem on
 *         Euclidean points, with work limits, decision records and an independent route checker.
 *
 *  C++: datamunge/algorithms/clarke_wright.hpp wraps this API (datamunge::algorithms::clarke_wright_savings,
 *  clarke_wright_savings_with_options, clarke_wright_trace, evaluate_vehicle_routes).
 *
 *  Points are passed flat as (x0, y0, x1, y1, ...). Routes are passed and returned in CSR form:
 *  route r is vertices[offsets[r] .. offsets[r+1]). Distances and loads are accumulated in long double.
 *  Savings are sorted by decreasing saving, ties by (i, j); sort_comparisons counts the comparisons of
 *  this library's merge sort.
 *
 *  Reference: G. Clarke and J. W. Wright (1964), Scheduling of vehicles from a central depot to a number
 *  of delivery points, Operations Research 12(4), 568-581, doi:10.1287/opre.12.4.568.
 */
#ifndef DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_H
#define DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Depot-closed routes. Release with datamunge_algorithms_VehicleRoutes_free(). */
typedef struct datamunge_algorithms_VehicleRoutes {
  size_t* vertices;      /**< Concatenated routes, each starting and ending at the depot. */
  size_t* offsets;       /**< route_count + 1 offsets. */
  size_t route_count;    /**< Number of routes. */
  double total_distance; /**< Total Euclidean length. */
} datamunge_algorithms_VehicleRoutes;

/** @brief Feasibility checks of supplied routes. Release with datamunge_algorithms_VehicleRouteEvaluation_free(). */
typedef struct datamunge_algorithms_VehicleRouteEvaluation {
  bool feasible;                /**< All checks pass. */
  size_t malformed_routes;      /**< Routes shorter than 3 or not closed at the depot. */
  size_t interior_depot_visits; /**< Depot visits strictly inside a route. */
  size_t missing_customers;     /**< Customers never visited. */
  size_t repeated_visits;       /**< Customer visits after the first. */
  size_t overloaded_routes;     /**< Routes whose load exceeds capacity. */
  long double* route_loads;     /**< Load of each route (route_count entries). */
  size_t route_count;           /**< Number of routes. */
  long double total_distance;   /**< Length of all route edges. */
} datamunge_algorithms_VehicleRouteEvaluation;

/** @brief Work limits checked before routing (0 means unlimited). */
typedef struct datamunge_algorithms_ClarkeWrightOptions {
  size_t max_savings_pairs;   /**< Limit on m(m-1)/2 customer pairs. */
  size_t max_endpoint_visits; /**< Limit on pairs * m endpoint inspections. */
  size_t max_decisions;       /**< Limit on recorded decisions (trace only). */
} datamunge_algorithms_ClarkeWrightOptions;

/** @brief Decision for one savings pair. */
typedef enum datamunge_algorithms_ClarkeWrightDecision {
  DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_MERGED = 0,            /**< Routes were joined. */
  DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_MISSING_ENDPOINT = 1,  /**< A customer is interior to its route. */
  DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_SAME_ROUTE = 2,        /**< Both are on the same route. */
  DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_CAPACITY_EXCEEDED = 3  /**< The joined load would exceed capacity. */
} datamunge_algorithms_ClarkeWrightDecision;

/** @brief One savings-pair decision. */
typedef struct datamunge_algorithms_ClarkeWrightStep {
  size_t i;                  /**< Lower customer id. */
  size_t j;                  /**< Higher customer id. */
  long double saving;        /**< d(0,i) + d(0,j) - d(i,j). */
  bool has_route_i;          /**< Whether i is a route endpoint. */
  size_t route_i;            /**< Route slot of i (when has_route_i). */
  bool has_route_j;          /**< Whether j is a route endpoint. */
  size_t route_j;            /**< Route slot of j (when has_route_j). */
  long double load_i;        /**< Load of route_i before the decision (0 if absent). */
  long double load_j;        /**< Load of route_j before the decision (0 if absent). */
  bool reversed_i;           /**< route_i was reversed to end at i. */
  bool reversed_j;           /**< route_j was reversed to start at j. */
  datamunge_algorithms_ClarkeWrightDecision decision; /**< Decision. */
  size_t* merged_customers;  /**< Joined route (merges only). */
  size_t merged_count;       /**< Number of joined customers. */
} datamunge_algorithms_ClarkeWrightStep;

/** @brief Work counts. */
typedef struct datamunge_algorithms_ClarkeWrightWork {
  size_t validated_points;     /**< Points validated. */
  size_t savings_pairs;        /**< Savings computed. */
  size_t distance_evaluations; /**< Distances computed. */
  size_t sort_comparisons;     /**< Comparisons made by the savings sort. */
  size_t endpoint_slot_visits; /**< Route slots inspected. */
  size_t decisions;            /**< Pairs processed. */
  size_t merges;               /**< Routes joined. */
  size_t route_reversals;      /**< Route reversals. */
  size_t appended_customers;   /**< Customers appended by joins. */
  size_t output_edges;         /**< Edges in the returned routes. */
} datamunge_algorithms_ClarkeWrightWork;

/** @brief Routes with decision records. Release with datamunge_algorithms_ClarkeWrightTrace_free(). */
typedef struct datamunge_algorithms_ClarkeWrightTrace {
  datamunge_algorithms_VehicleRoutes result;     /**< Final routes. */
  datamunge_algorithms_ClarkeWrightStep* steps;  /**< Decisions in savings order. */
  size_t step_count;                             /**< Number of decisions. */
  long double* route_loads;                      /**< Load of each result route. */
  long double initial_star_distance;             /**< Length of the one-customer-per-route star. */
  long double accepted_savings;                  /**< Sum of accepted savings. */
  long double measured_distance;                 /**< Length of the result routes. */
  long double accounting_residual;               /**< measured - (initial star - accepted savings). */
  datamunge_algorithms_ClarkeWrightWork work;    /**< Work counts. */
} datamunge_algorithms_ClarkeWrightTrace;

/** @brief Clarke-Wright routes.
 *  @param xy Flat coordinates (2 * point_count values).
 *  @param point_count Number of points (depot included).
 *  @param demand Demands (demand_count values; the depot's demand is ignored).
 *  @param demand_count Number of demands (must equal point_count).
 *  @param capacity Finite positive vehicle capacity.
 *  @param depot Depot index.
 *  @param options Work limits (max_decisions is ignored).
 *  @param out Receives the routes (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("clarke_wright: invalid shape, depot or capacity",
 *          "clarke_wright: invalid coordinate or demand"); DATAMUNGE_LENGTH_ERROR ("clarke_wright: logical
 *          work overflow", "clarke_wright: complete work cap exceeded"); DATAMUNGE_OVERFLOW
 *          ("clarke_wright: nonfinite arithmetic", "clarke_wright: counter overflow", "clarke_wright: final
 *          distance exceeds double range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_clarke_wright_savings(const double* xy, size_t point_count,
                                                                            const double* demand, size_t demand_count,
                                                                            double capacity, size_t depot,
                                                                            datamunge_algorithms_ClarkeWrightOptions options,
                                                                            datamunge_algorithms_VehicleRoutes* out);

/** @brief Clarke-Wright routes with every decision recorded.
 *  @param xy Flat coordinates.
 *  @param point_count Number of points.
 *  @param demand Demands.
 *  @param demand_count Number of demands.
 *  @param capacity Vehicle capacity.
 *  @param depot Depot index.
 *  @param options Work and record limits.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_clarke_wright_savings(), plus DATAMUNGE_LENGTH_ERROR ("clarke_wright:
 *          complete record cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_clarke_wright_trace(const double* xy, size_t point_count,
                                                                          const double* demand, size_t demand_count,
                                                                          double capacity, size_t depot,
                                                                          datamunge_algorithms_ClarkeWrightOptions options,
                                                                          datamunge_algorithms_ClarkeWrightTrace* out);

/** @brief Checks supplied routes for closure, coverage, uniqueness and capacity, and measures them.
 *  @param xy Flat coordinates.
 *  @param point_count Number of points.
 *  @param demand Demands.
 *  @param demand_count Number of demands.
 *  @param capacity Vehicle capacity.
 *  @param route_vertices Concatenated routes.
 *  @param route_offsets route_count + 1 offsets (may be NULL when route_count is 0).
 *  @param route_count Number of routes.
 *  @param depot Depot index.
 *  @param out Receives the evaluation (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (as for routing, or "vehicle routes: invalid vertex");
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_evaluate_vehicle_routes(
    const double* xy, size_t point_count, const double* demand, size_t demand_count, double capacity,
    const size_t* route_vertices, const size_t* route_offsets, size_t route_count, size_t depot,
    datamunge_algorithms_VehicleRouteEvaluation* out);

/** @brief Releases routes and zeroes them (NULL is ignored).
 *  @param routes The routes. */
DATAMUNGE_C_API void datamunge_algorithms_VehicleRoutes_free(datamunge_algorithms_VehicleRoutes* routes);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_ClarkeWrightTrace_free(datamunge_algorithms_ClarkeWrightTrace* trace);

/** @brief Releases an evaluation and zeroes it (NULL is ignored).
 *  @param evaluation The evaluation. */
DATAMUNGE_C_API void datamunge_algorithms_VehicleRouteEvaluation_free(datamunge_algorithms_VehicleRouteEvaluation* evaluation);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CLARKE_WRIGHT_H */
