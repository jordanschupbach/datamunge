/** @file grasp.h
 *  @brief GRASP for weighted MAX-CUT (greedy randomized construction with a restricted candidate
 *         list, then first-improvement single-vertex flips), with traces and analysis helpers.
 *
 *  Graphs are adjacency rows: @p rows[v] holds @p row_sizes[v] (neighbor, weight) entries. Every
 *  entry must be mirrored by its reverse with the same weight and multiplicity. Randomness is a
 *  xorshift64 generator (datamunge_algorithms_grasp_rng_next()).
 *
 *  C++: datamunge/algorithms/grasp.hpp and grasp_analysis.hpp wrap this API.
 *
 *  Reference: T. A. Feo and M. G. C. Resende (1995), Greedy randomized adaptive search procedures,
 *  Journal of Global Optimization 6.
 */
#ifndef DATAMUNGE_ALGORITHMS_GRASP_H
#define DATAMUNGE_ALGORITHMS_GRASP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One adjacency entry. */
typedef struct datamunge_algorithms_GraspNeighbor {
  int vertex;    /**< Neighbor. */
  double weight; /**< Edge weight. */
} datamunge_algorithms_GraspNeighbor;

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_GraspOptions {
  size_t max_vertices;          /**< Vertex cap. */
  size_t max_adjacency_entries; /**< Directed entry cap. */
  size_t max_local_passes;      /**< Local-search scans per restart. */
  size_t max_trace_entries;     /**< Logical capture entries (traces only). */
} datamunge_algorithms_GraspOptions;

/** @brief Work counters. */
typedef struct datamunge_algorithms_GraspWork {
  size_t candidate_scores;       /**< Better-side scores. */
  size_t construction_neighbors; /**< Neighbor entries read while scoring. */
  size_t rcl_tests;              /**< Candidate-list membership tests. */
  size_t rng_words;              /**< Random words drawn. */
  size_t local_passes;           /**< Local-search scans. */
  size_t flip_tests;             /**< Flip gains computed. */
  size_t local_neighbors;        /**< Neighbor entries read for gains. */
  size_t accepted_flips;         /**< Flips with gain > 1e-12. */
  size_t objective_calls;        /**< Cut evaluations. */
  size_t objective_neighbors;    /**< Entries read by them. */
  size_t restarts;               /**< Completed restarts. */
} datamunge_algorithms_GraspWork;

/** @brief Best cut. Release with datamunge_algorithms_GraspRun_free(). */
typedef struct datamunge_algorithms_GraspRun {
  double value;                        /**< Best cut value. */
  int* side;                           /**< Its labels (0/1), n entries. */
  size_t n;                            /**< Vertex count. */
  datamunge_algorithms_GraspWork work; /**< Work counters. */
} datamunge_algorithms_GraspRun;

/** @brief One scored candidate. */
typedef struct datamunge_algorithms_GraspCandidate {
  int vertex;   /**< Candidate vertex. */
  int side;     /**< Better side (0 on ties). */
  double gain0; /**< Gain on side 0. */
  double gain1; /**< Gain on side 1. */
  double gain;  /**< Better gain. */
  int in_rcl;   /**< Nonzero when gain >= threshold - 1e-12. */
} datamunge_algorithms_GraspCandidate;

/** @brief One construction step; its candidates are a slice of the trace's candidate array. */
typedef struct datamunge_algorithms_GraspConstruction {
  int restart;             /**< Restart index. */
  int step;                /**< Vertices placed before this step. */
  double best_gain;        /**< Largest gain. */
  double worst_gain;       /**< Smallest gain. */
  double threshold;        /**< best - alpha * (best - worst). */
  uint64_t rng_before;     /**< Generator state before the draw. */
  uint64_t rng_after;      /**< State after it. */
  size_t pick;             /**< Chosen candidate index. */
  size_t candidate_offset; /**< First candidate in the trace's array. */
  size_t candidate_count;  /**< Number of candidates. */
} datamunge_algorithms_GraspConstruction;

/** @brief One local-search flip test. */
typedef struct datamunge_algorithms_GraspFlip {
  int restart;     /**< Restart index. */
  size_t pass;     /**< One-based scan. */
  int vertex;      /**< Tested vertex. */
  int before_side; /**< Label before. */
  double delta;    /**< Flip gain. */
  int accepted;    /**< Nonzero when delta > 1e-12. */
} datamunge_algorithms_GraspFlip;

/** @brief One restart summary; its partitions are rows of the trace's side arrays. */
typedef struct datamunge_algorithms_GraspRestart {
  int restart;        /**< Restart index. */
  double final_value; /**< Cut after local search. */
  double best_value;  /**< Best so far. */
  int improved_best;  /**< Nonzero on strict improvement. */
} datamunge_algorithms_GraspRestart;

/** @brief Full record. Release with datamunge_algorithms_GraspTrace_free(). */
typedef struct datamunge_algorithms_GraspTrace {
  datamunge_algorithms_GraspRun run;                   /**< The result. */
  datamunge_algorithms_GraspConstruction* construction; /**< Construction steps. */
  size_t construction_count;                           /**< Number of steps. */
  datamunge_algorithms_GraspCandidate* candidates;     /**< All step candidates. */
  size_t candidate_count;                              /**< Number of candidates. */
  datamunge_algorithms_GraspFlip* flips;               /**< Flip tests. */
  size_t flip_count;                                   /**< Number of flip tests. */
  datamunge_algorithms_GraspRestart* restarts;         /**< Restarts. */
  size_t restart_count;                                /**< Number of restarts. */
  int* constructed_sides;                              /**< restart_count * n constructed labels. */
  int* final_sides;                                    /**< restart_count * n final labels. */
  size_t captured_entries;                             /**< Logical entries admitted. */
} datamunge_algorithms_GraspTrace;

/** @brief Independent cut check. Release with datamunge_algorithms_GraspCutCheck_free(). */
typedef struct datamunge_algorithms_GraspCutCheck {
  double value;        /**< Cut value. */
  double* flip_gains;  /**< Per-vertex flip gains. */
  size_t n;            /**< Vertex count. */
  int tolerance_local; /**< Nonzero when every gain <= 1e-12. */
} datamunge_algorithms_GraspCutCheck;

/** @brief Exhaustive optimum. Release with datamunge_algorithms_GraspExactCut_free(). */
typedef struct datamunge_algorithms_GraspExactCut {
  double value;      /**< Best value. */
  int* side;         /**< Its labels. */
  size_t n;          /**< Vertex count. */
  size_t partitions; /**< Partitions examined. */
} datamunge_algorithms_GraspExactCut;

/** @brief The fixed 14-vertex demonstration graph. */
typedef struct datamunge_algorithms_GraspDemoGraph {
  datamunge_algorithms_GraspNeighbor rows[14][13]; /**< Adjacency rows. */
  size_t row_sizes[14];                            /**< Row lengths. */
} datamunge_algorithms_GraspDemoGraph;

/** @brief Initial xorshift state (0 maps to 0x9E3779B97F4A7C15). @param seed Seed. @return State. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_grasp_rng_seed(uint64_t seed);
/** @brief Advances a xorshift64 (13, 7, 17) state. @param state The state. @return The new state. */
DATAMUNGE_C_API uint64_t datamunge_algorithms_grasp_rng_next(uint64_t* state);
/** @brief Uniform double in [0, 1) from the top 53 bits. @param state The state. @return The draw. */
DATAMUNGE_C_API double datamunge_algorithms_grasp_rng_uniform(uint64_t* state);
/** @brief next() % n.
 *  @param state The state.
 *  @param n Range size.
 *  @param out Receives the draw.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("GRASP empty modulo range") for n = 0 (no draw). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_rng_below(uint64_t* state, size_t n, size_t* out);

/** @brief Validates shape, parameters, endpoints, caps and reciprocal multiplicities.
 *  @param n Vertex count.
 *  @param rows Adjacency rows.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows (must equal n).
 *  @param iterations Restarts (positive).
 *  @param alpha RCL parameter in [0, 1].
 *  @param options Caps.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR ("GRASP complete input cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_validate(
    int n, const datamunge_algorithms_GraspNeighbor* const* rows, const size_t* row_sizes, size_t row_count,
    int iterations, double alpha, datamunge_algorithms_GraspOptions options);

/** @brief Runs GRASP MAX-CUT.
 *  @param n Vertex count.
 *  @param rows Adjacency rows.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param iterations Restarts.
 *  @param alpha RCL parameter.
 *  @param seed Generator seed.
 *  @param options Caps.
 *  @param out Receives the result (zeroed first).
 *  @return As datamunge_algorithms_grasp_validate(); DATAMUNGE_LENGTH_ERROR ("GRASP local-pass
 *          cap"); DATAMUNGE_OVERFLOW ("GRASP arithmetic became nonfinite"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_max_cut_run(
    int n, const datamunge_algorithms_GraspNeighbor* const* rows, const size_t* row_sizes, size_t row_count,
    int iterations, double alpha, uint64_t seed, datamunge_algorithms_GraspOptions options,
    datamunge_algorithms_GraspRun* out);

/** @brief datamunge_algorithms_grasp_max_cut_run() recording everything (entry cap applies).
 *  @param n Vertex count.
 *  @param rows Adjacency rows.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param iterations Restarts.
 *  @param alpha RCL parameter.
 *  @param seed Generator seed.
 *  @param options Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_grasp_max_cut_run(); DATAMUNGE_LENGTH_ERROR ("GRASP trace-entry quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_max_cut_trace(
    int n, const datamunge_algorithms_GraspNeighbor* const* rows, const size_t* row_sizes, size_t row_count,
    int iterations, double alpha, uint64_t seed, datamunge_algorithms_GraspOptions options,
    datamunge_algorithms_GraspTrace* out);

/** @brief Writes the demonstration graph (xorshift seed 12345, edge probability 1/2, weights 1..9).
 *  @param out Receives the graph. */
DATAMUNGE_C_API void datamunge_algorithms_grasp_demo_graph(datamunge_algorithms_GraspDemoGraph* out);

/** @brief Evaluates a partition's cut and every single-vertex flip gain.
 *  @param rows Adjacency rows.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param side Labels (0/1), row_count entries.
 *  @param side_count Number of labels.
 *  @param out Receives the check.
 *  @return DATAMUNGE_LENGTH_ERROR; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_cut_check(
    const datamunge_algorithms_GraspNeighbor* const* rows, const size_t* row_sizes, size_t row_count, const int* side,
    size_t side_count, datamunge_algorithms_GraspCutCheck* out);

/** @brief Exhaustive MAX-CUT over the partitions with vertex 0 on side 0 (at most 24 vertices).
 *  @param rows Adjacency rows.
 *  @param row_sizes Row lengths.
 *  @param row_count Number of rows.
 *  @param max_partitions Partition cap (0 disables).
 *  @param out Receives the optimum.
 *  @return DATAMUNGE_LENGTH_ERROR; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grasp_exact_max_cut(
    const datamunge_algorithms_GraspNeighbor* const* rows, const size_t* row_sizes, size_t row_count,
    size_t max_partitions, datamunge_algorithms_GraspExactCut* out);

/** @brief Releases a run (accepts NULL) and zeroes it. @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_GraspRun_free(datamunge_algorithms_GraspRun* run);
/** @brief Releases a trace (accepts NULL) and zeroes it. @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_GraspTrace_free(datamunge_algorithms_GraspTrace* trace);
/** @brief Releases a cut check (accepts NULL) and zeroes it. @param check The check. */
DATAMUNGE_C_API void datamunge_algorithms_GraspCutCheck_free(datamunge_algorithms_GraspCutCheck* check);
/** @brief Releases an exact cut (accepts NULL) and zeroes it. @param cut The cut. */
DATAMUNGE_C_API void datamunge_algorithms_GraspExactCut_free(datamunge_algorithms_GraspExactCut* cut);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GRASP_H */
