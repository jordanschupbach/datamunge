/** @file nonblocking_switch.h
 *  @brief Two-middle-switch routing of a three-stage (Clos/Benes-style) network: calls between
 *         input and output groups of degree at most two are two-coloured by breadth-first search
 *         in original call order, with assignment and incidence-scan histories.
 *
 *  Calls are (input group, output group) pairs; routes are middle switches 0 or 1.
 *
 *  C++: datamunge/algorithms/nonblocking_switch.hpp wraps this API (nonblocking_switch_routes,
 *  nonblocking_switch_analyze, nonblocking_switch_trace, nonblocking_switch_feasible,
 *  nonblocking_switch_demo_calls, nonblocking_switch_cycle_calls).
 *
 *  Reference: Benes (1965), Mathematical Theory of Connecting Networks and Telephone Traffic.
 */
#ifndef DATAMUNGE_ALGORITHMS_NONBLOCKING_SWITCH_H
#define DATAMUNGE_ALGORITHMS_NONBLOCKING_SWITCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One call. */
typedef struct datamunge_algorithms_SwitchCall {
  size_t input;  /**< Input group. */
  size_t output; /**< Output group. */
} datamunge_algorithms_SwitchCall;

/** @brief Policies (zero disables each). */
typedef struct datamunge_algorithms_SwitchRouteOptions {
  size_t max_groups;        /**< Cap on input + output groups. */
  size_t max_calls;         /**< Cap on calls. */
  size_t max_trace_entries; /**< Cap on history units (traces only). */
} datamunge_algorithms_SwitchRouteOptions;

/** @brief Work counts (routes go to a caller buffer). */
typedef struct datamunge_algorithms_SwitchRouteWork {
  size_t components;      /**< Traversal components. */
  size_t queue_pops;      /**< Processed calls. */
  size_t incidence_reads; /**< Candidate reads. */
  size_t assignments;     /**< Colour assignments. */
} datamunge_algorithms_SwitchRouteWork;

/** @brief One colour assignment. */
typedef struct datamunge_algorithms_SwitchRouteAssignment {
  size_t call;          /**< Call receiving a colour. */
  size_t middle;        /**< Middle switch 0 or 1. */
  size_t component;     /**< Component id. */
  size_t parent;        /**< Discovering call (call count for a start). */
  bool via_input;       /**< Discovered through a shared input. */
  bool component_start; /**< Component start. */
} datamunge_algorithms_SwitchRouteAssignment;

/** @brief One incidence visit. */
typedef struct datamunge_algorithms_SwitchRouteScan {
  size_t from;         /**< Dequeued call. */
  size_t candidate;    /**< Candidate call (including itself). */
  bool via_input;      /**< Input list (true) or output list. */
  size_t color_before; /**< Candidate colour before (2 = unassigned). */
  bool assigned;       /**< Whether the visit assigned the candidate. */
} datamunge_algorithms_SwitchRouteScan;

/** @brief Histories. Release with datamunge_algorithms_SwitchRouteTrace_free(). */
typedef struct datamunge_algorithms_SwitchRouteTrace {
  datamunge_algorithms_SwitchRouteAssignment* assignments; /**< One per call, assignment order. */
  size_t assignment_count;                                 /**< Number of assignments. */
  datamunge_algorithms_SwitchRouteScan* scans;             /**< Visits in order. */
  size_t scan_count;                                       /**< Number of visits. */
  size_t captured_entries;                                 /**< 2 + 4C + incidence reads. */
} datamunge_algorithms_SwitchRouteTrace;

/** @brief Colours the calls.
 *  @param input_groups Input groups.  @param output_groups Output groups.
 *  @param calls Calls.  @param n Number of calls.  @param options Policies (trace cap ignored).
 *  @param routes Buffer of n routes.  @param work Receives the counts (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("switch routes: endpoint out of range", "switch routes:
 *          endpoint degree exceeds two", "switch routes: conflicting route"); DATAMUNGE_LENGTH_ERROR ("switch
 *          routes: count overflow", "switch routes: container geometry", "switch routes: complete group/call
 *          cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nonblocking_switch_analyze(
    size_t input_groups, size_t output_groups, const datamunge_algorithms_SwitchCall* calls, size_t n,
    datamunge_algorithms_SwitchRouteOptions options, size_t* routes, datamunge_algorithms_SwitchRouteWork* work);

/** @brief Colours the calls with histories.
 *  @param input_groups Input groups.  @param output_groups Output groups.  @param calls Calls.  @param n Count.
 *  @param options Policies.  @param routes Buffer of n routes.  @param work Receives the counts.
 *  @param trace Receives the histories (zeroed on failure).
 *  @return As analyze(), plus DATAMUNGE_LENGTH_ERROR ("switch routes: complete capture cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nonblocking_switch_trace(
    size_t input_groups, size_t output_groups, const datamunge_algorithms_SwitchCall* calls, size_t n,
    datamunge_algorithms_SwitchRouteOptions options, size_t* routes, datamunge_algorithms_SwitchRouteWork* work,
    datamunge_algorithms_SwitchRouteTrace* trace);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_SwitchRouteTrace_free(datamunge_algorithms_SwitchRouteTrace* trace);

/** @brief Whether @p routes is a valid routing.
 *  @param input_groups Input groups.  @param output_groups Output groups.  @param calls Calls.  @param n Count.
 *  @param routes Candidate routes.  @param route_count Their count.  @param out Receives the verdict.
 *  @return DATAMUNGE_OK or the endpoint/degree/geometry errors of analyze(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nonblocking_switch_feasible(
    size_t input_groups, size_t output_groups, const datamunge_algorithms_SwitchCall* calls, size_t n,
    const size_t* routes, size_t route_count, bool* out);

/** @brief The demonstration calls (0,0), (0,1), (1,1), (1,0).  @param calls Buffer of 4 calls. */
DATAMUNGE_C_API void datamunge_algorithms_nonblocking_switch_demo_calls(datamunge_algorithms_SwitchCall calls[4]);

/** @brief The 2n-call cycle (i,i), (i,(i+1) mod n).
 *  @param groups n, at most 1000000.  @param calls Buffer of 2n calls.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("switch cycle fixture: group cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nonblocking_switch_cycle_calls(
    size_t groups, datamunge_algorithms_SwitchCall* calls);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NONBLOCKING_SWITCH_H */
