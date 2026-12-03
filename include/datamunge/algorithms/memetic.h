/** @file memetic.h
 *  @brief Memetic (genetic plus local search) heuristic for weighted max-cut: random initial
 *         partitions, elitism, three-way tournaments, uniform crossover, 1/n bit mutation and
 *         strict-gain single-vertex local refinement, driven by a 13/7/17 xorshift64 generator;
 *         plus exact enumeration, cut values, optional complete capture and a demonstration graph.
 *
 *  C++: datamunge/algorithms/memetic.hpp wraps this API (datamunge::algorithms::memetic_max_cut,
 *  memetic_max_cut_analyze, memetic_max_cut_trace, memetic_cut_value, memetic_max_cut_exact,
 *  memetic_demo_graph). Graphs are compressed weighted lists: row u holds
 *  edges[offsets[u] .. offsets[u+1]); every listed (u, v, w) needs a matching (v, u, w).
 */
#ifndef DATAMUNGE_ALGORITHMS_MEMETIC_H
#define DATAMUNGE_ALGORITHMS_MEMETIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One listed neighbour (C++: std::pair<int, double>). */
typedef struct datamunge_algorithms_MemeticEdge {
  int v;    /**< Neighbour. */
  double w; /**< Finite weight. */
} datamunge_algorithms_MemeticEdge;

/** @brief Weighted adjacency lists (C++: MemeticGraph). Release library-built graphs with
 *         datamunge_algorithms_MemeticGraph_free(). */
typedef struct datamunge_algorithms_MemeticGraph {
  size_t rows;                             /**< Number of lists. */
  size_t* offsets;                         /**< rows + 1 offsets. */
  datamunge_algorithms_MemeticEdge* edges; /**< Concatenated lists. */
} datamunge_algorithms_MemeticGraph;

/** @brief A partition (C++: MemeticMaxCutResult). Release with datamunge_algorithms_MemeticMaxCutResult_free(). */
typedef struct datamunge_algorithms_MemeticMaxCutResult {
  double value;      /**< Cut weight. */
  int* side;         /**< 0/1 per vertex (library-allocated; NULL when empty). */
  size_t side_count; /**< Vertices (0 when no candidate was evaluated). */
} datamunge_algorithms_MemeticMaxCutResult;

/** @brief Work counters (C++: MemeticWork). */
typedef struct datamunge_algorithms_MemeticWork {
  size_t rng_draws;          /**< Generator advances. */
  size_t local_sweeps;       /**< Local sweeps started. */
  size_t local_checks;       /**< Vertex deltas evaluated. */
  size_t delta_references;   /**< Neighbour reads in deltas. */
  size_t flips;              /**< Bit flips. */
  size_t individuals;        /**< Candidates evaluated. */
  size_t fitness_references; /**< Neighbour reads in objectives. */
  size_t best_comparisons;   /**< Population best comparisons. */
  size_t improvements;       /**< Global best replacements. */
} datamunge_algorithms_MemeticWork;

/** @brief Result and status. Release with datamunge_algorithms_MemeticAnalysis_free(). */
typedef struct datamunge_algorithms_MemeticAnalysis {
  datamunge_algorithms_MemeticMaxCutResult result; /**< Best evaluated partition. */
  bool complete;                                   /**< No local-check cap stop. */
  bool locally_refined;                            /**< Winner finished local refinement. */
  bool initialized;                                /**< Whole initial population evaluated. */
  int generations_completed;                       /**< Installed offspring generations. */
  datamunge_algorithms_MemeticWork work;           /**< Work. */
} datamunge_algorithms_MemeticAnalysis;

/** @brief One generator advance (C++: MemeticDraw). */
typedef struct datamunge_algorithms_MemeticDraw {
  unsigned kind;     /**< 0 init, 1 tournament, 2 crossover, 3 mutation. */
  int generation;    /**< -1 for initialization. */
  size_t individual; /**< Output slot. */
  size_t slot;       /**< Vertex or tournament position. */
  uint64_t before;   /**< State before. */
  uint64_t after;    /**< State/output after. */
  size_t bound;      /**< Modulo bound (0 for mutation). */
  size_t choice;     /**< after % bound (0 for mutation). */
  double unit;       /**< Mutation uniform (0 otherwise). */
} datamunge_algorithms_MemeticDraw;

/** @brief One local delta decision (C++: MemeticLocalStep). */
typedef struct datamunge_algorithms_MemeticLocalStep {
  int generation;    /**< Generation label. */
  size_t individual; /**< Slot. */
  size_t sweep;      /**< Global sweep id. */
  int vertex;        /**< Vertex. */
  int before;        /**< Bit before. */
  double delta;      /**< Flip gain. */
  bool flipped;      /**< delta > 1e-12. */
  int after;         /**< Bit after. */
} datamunge_algorithms_MemeticLocalStep;

/** @brief One candidate (C++: MemeticIndividual). Arrays hold n values. */
typedef struct datamunge_algorithms_MemeticIndividual {
  int generation;    /**< Generation label. */
  size_t slot;       /**< Output slot. */
  int parent_a;      /**< First parent, -1 at initialization. */
  int parent_b;      /**< Second parent, -1 at initialization. */
  int* before_local; /**< Candidate before refinement. */
  int* after_local;  /**< Candidate after refinement. */
  double fitness;    /**< Objective of after_local. */
  bool refined;      /**< Refinement completed. */
  size_t first_draw; /**< First draw record. */
  size_t past_draw;  /**< Past-last draw record. */
  size_t first_local; /**< First local-step record. */
  size_t past_local; /**< Past-last local-step record. */
} datamunge_algorithms_MemeticIndividual;

/** @brief One installed population (C++: MemeticGeneration). */
typedef struct datamunge_algorithms_MemeticGeneration {
  int index;            /**< Generation (0 = initialization). */
  int* population;      /**< members x n bits. */
  double* fitness;      /**< members objectives. */
  size_t members;       /**< Population size. */
  size_t best_index;    /**< First strictly best member. */
  double best_value;    /**< Its fitness. */
  double mean_fitness;  /**< Mean fitness (long double accumulation). */
  size_t distinct_cuts; /**< Distinct partitions up to complement. */
} datamunge_algorithms_MemeticGeneration;

/** @brief Complete record. Release with datamunge_algorithms_MemeticTrace_free(). */
typedef struct datamunge_algorithms_MemeticTrace {
  int n;                                             /**< Vertices. */
  datamunge_algorithms_MemeticGraph graph;           /**< Copy of the graph. */
  int population_size;                               /**< Population size. */
  int requested_generations;                         /**< Requested generations. */
  uint64_t seed;                                     /**< Seed. */
  size_t max_local_checks;                           /**< Local-check cap. */
  datamunge_algorithms_MemeticAnalysis analysis;     /**< Result. */
  datamunge_algorithms_MemeticDraw* draws;           /**< Draws. */
  size_t draw_count;                                 /**< Number of draws. */
  datamunge_algorithms_MemeticLocalStep* local_steps; /**< Local decisions. */
  size_t local_step_count;                           /**< Number of local decisions. */
  datamunge_algorithms_MemeticIndividual* individuals; /**< Candidates. */
  size_t individual_count;                           /**< Number of candidates. */
  datamunge_algorithms_MemeticGeneration* generations; /**< Installed populations. */
  size_t generation_count;                           /**< Number of populations. */
  size_t captured_entries;                           /**< Logical capture count. */
} datamunge_algorithms_MemeticTrace;

/** @brief Validates a graph.
 *  @param n Vertices.
 *  @param graph Lists (graph->rows must equal n).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("memetic graph rows", "memetic graph edge",
 *          "memetic reverse weight multiplicity"); DATAMUNGE_OVERFLOW ("memetic absolute weight range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_validate(int n,
                                                                      const datamunge_algorithms_MemeticGraph* graph);

/** @brief Runs the memetic search.
 *  @param n Vertices.
 *  @param graph Lists.
 *  @param pop_size Population (> 0).
 *  @param generations Offspring generations (>= 0).
 *  @param seed xorshift seed (0 selects a fixed nonzero state).
 *  @param max_local_checks Local-check cap, 0 for none.
 *  @param out Receives the analysis (zeroed on failure).
 *  @return As validate(); DATAMUNGE_INVALID_ARGUMENT ("memetic population/generations");
 *          DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_max_cut_analyze(
    int n, const datamunge_algorithms_MemeticGraph* graph, int pop_size, int generations, uint64_t seed,
    size_t max_local_checks, datamunge_algorithms_MemeticAnalysis* out);

/** @brief Runs with capture.
 *  @param n Vertices.
 *  @param graph Lists.
 *  @param pop_size Population.
 *  @param generations Offspring generations.
 *  @param seed Seed.
 *  @param max_local_checks Local-check cap.
 *  @param max_entries Logical quota, 0 for none.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As analyze(); DATAMUNGE_LENGTH_ERROR ("memetic complete capture"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_max_cut_trace(
    int n, const datamunge_algorithms_MemeticGraph* graph, int pop_size, int generations, uint64_t seed,
    size_t max_local_checks, size_t max_entries, datamunge_algorithms_MemeticTrace* out);

/** @brief Cut weight of a partition (each u < v listed entry once).
 *  @param n Vertices.
 *  @param graph Lists.
 *  @param side 0/1 per vertex.
 *  @param side_count Length of side (must equal n).
 *  @param out Receives the value.
 *  @return As validate(); DATAMUNGE_INVALID_ARGUMENT ("memetic side length", "memetic binary side");
 *          DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_cut_value(int n,
                                                                       const datamunge_algorithms_MemeticGraph* graph,
                                                                       const int* side, size_t side_count, double* out);

/** @brief Exact maximum cut by enumeration with vertex 0 fixed on side 0.
 *  @param n Vertices (<= 63).
 *  @param graph Lists.
 *  @param max_vertices Vertex cap, 0 for none.
 *  @param out Receives the result (zeroed on failure).
 *  @return As validate(); DATAMUNGE_LENGTH_ERROR ("memetic exact enumeration vertex cap"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_max_cut_exact(
    int n, const datamunge_algorithms_MemeticGraph* graph, size_t max_vertices,
    datamunge_algorithms_MemeticMaxCutResult* out);

/** @brief Sixteen-vertex random graph with weights 1..9 (xorshift seed 999).
 *  @param out Receives the graph (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_memetic_demo_graph(datamunge_algorithms_MemeticGraph* out);

/** @brief Releases members and zeroes (NULL ignored). @param p The graph. */
DATAMUNGE_C_API void datamunge_algorithms_MemeticGraph_free(datamunge_algorithms_MemeticGraph* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The result. */
DATAMUNGE_C_API void datamunge_algorithms_MemeticMaxCutResult_free(datamunge_algorithms_MemeticMaxCutResult* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The analysis. */
DATAMUNGE_C_API void datamunge_algorithms_MemeticAnalysis_free(datamunge_algorithms_MemeticAnalysis* p);
/** @brief Releases members and zeroes (NULL ignored). @param p The trace. */
DATAMUNGE_C_API void datamunge_algorithms_MemeticTrace_free(datamunge_algorithms_MemeticTrace* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_MEMETIC_H */
