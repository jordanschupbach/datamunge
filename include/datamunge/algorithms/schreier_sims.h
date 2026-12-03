/** @file schreier_sims.h
 *  @brief Schreier-Sims base and strong generating set with counted work and histories.
 *
 *  Permutations are zero-based image vectors of n ints. A BSGS stores, per stabilizer level,
 *  the base point, its orbit (points in discovery order) and one coset representative per orbit
 *  point (orbit_size * n ints, row k mapping the base point to orbit[k]).
 *
 *  C++: datamunge/algorithms/schreier_sims.hpp wraps this API (the C++ BSGS keeps one
 *  std::unordered_map per level).
 *
 *  Reference: Sims (1970); Seress (2003), Permutation Group Algorithms.
 */
#ifndef DATAMUNGE_ALGORITHMS_SCHREIER_SIMS_H
#define DATAMUNGE_ALGORITHMS_SCHREIER_SIMS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One stabilizer level of a BSGS. */
typedef struct datamunge_algorithms_BSGSLevel {
  int point;            /**< Base point. */
  size_t orbit_size;    /**< Number of orbit points. */
  int* orbit;           /**< Orbit points. */
  int* representatives; /**< orbit_size rows of n ints; row k maps point to orbit[k]. */
} datamunge_algorithms_BSGSLevel;

/** @brief Base and strong generating set. Release with datamunge_algorithms_BSGS_free(). */
typedef struct datamunge_algorithms_BSGS {
  int n;                                  /**< Degree. */
  size_t levels;                          /**< Number of base points. */
  datamunge_algorithms_BSGSLevel* level;  /**< The levels. */
  unsigned long long order;               /**< Product of orbit sizes. */
} datamunge_algorithms_BSGS;

/** @brief Input, work and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SchreierSimsOptions {
  size_t max_degree;           /**< Permutation degree (default 64). */
  size_t max_generators;       /**< Supplied generators (default 10000). */
  size_t max_point_operations; /**< Counted permutation-loop point operations (default 10000000). */
  size_t max_trace_entries;    /**< Headers plus copied permutation entries (default 1000000). */
} datamunge_algorithms_SchreierSimsOptions;

/** @brief One orbit discovery; its representative is row k of the run's discovery_representatives. */
typedef struct datamunge_algorithms_SchreierOrbitStep {
  size_t level;           /**< Chain level. */
  size_t generator_index; /**< Local generator index. */
  int base;               /**< Base point. */
  int source;             /**< Orbit point the generator was applied to. */
  int target;             /**< Newly discovered orbit point. */
} datamunge_algorithms_SchreierOrbitStep;

/** @brief One sift; its input and residue are row k of sift_inputs and sift_residues. */
typedef struct datamunge_algorithms_SchreierSiftStep {
  size_t start_level;  /**< First level sifted. */
  size_t failed_level; /**< First missing level, or the chain size on completion. */
} datamunge_algorithms_SchreierSiftStep;

/** @brief Group chain, work counters and optional histories. Release with datamunge_algorithms_SchreierSimsRun_free(). */
typedef struct datamunge_algorithms_SchreierSimsRun {
  datamunge_algorithms_BSGS group;                    /**< Completed chain. */
  size_t point_operations;                            /**< Counted point operations. */
  size_t compositions;                                /**< Compositions. */
  size_t inversions;                                  /**< Inversions. */
  size_t orbit_builds;                                /**< Orbit (re)builds. */
  size_t schreier_generators;                         /**< Schreier generators tested. */
  size_t sifts;                                       /**< Sifts. */
  datamunge_algorithms_SchreierOrbitStep* discoveries; /**< Orbit discoveries (trace only). */
  size_t discoveries_size;                            /**< Number of discoveries. */
  int* discovery_representatives;                     /**< discoveries_size rows of n ints. */
  datamunge_algorithms_SchreierSiftStep* sift_steps;  /**< Sifts (trace only). */
  size_t sift_steps_size;                             /**< Number of sift records. */
  int* sift_inputs;                                   /**< sift_steps_size rows of n ints. */
  int* sift_residues;                                 /**< sift_steps_size rows of n ints. */
} datamunge_algorithms_SchreierSimsRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SchreierSimsOptions datamunge_algorithms_SchreierSimsOptions_default(void) {
  datamunge_algorithms_SchreierSimsOptions o;
  o.max_degree = 64;
  o.max_generators = 10000;
  o.max_point_operations = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Runs Schreier-Sims on generators of degree n.
 *  @param n Degree (nonnegative).
 *  @param generators count rows of n ints, each a bijection of 0..n-1.
 *  @param count Number of generators.
 *  @param options Policies.
 *  @param capture Nonzero to record discoveries and sifts.
 *  @param out Receives the run; release with datamunge_algorithms_SchreierSimsRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (negative degree, non-bijection);
 *          DATAMUNGE_LENGTH_ERROR (input, work or capture policy); DATAMUNGE_OVERFLOW (order);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_schreier_sims_run(int n, const int* generators, size_t count,
                                                                        datamunge_algorithms_SchreierSimsOptions options,
                                                                        int capture,
                                                                        datamunge_algorithms_SchreierSimsRun* out);

/** @brief Releases a run (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SchreierSimsRun_free(datamunge_algorithms_SchreierSimsRun* run);

/** @brief Releases a BSGS's levels (NULL is accepted).
 *  @param group The group. */
DATAMUNGE_C_API void datamunge_algorithms_BSGS_free(datamunge_algorithms_BSGS* group);

/** @brief Validates a BSGS and tests membership of a permutation.
 *  @param group The group (levels in order; orbits checked as given).
 *  @param perm Candidate image vector.
 *  @param size Candidate length (a non-bijection or wrong length is simply not a member).
 *  @param out Receives whether perm is in the group.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("BSGS: shape", "BSGS: base/orbit", "BSGS: order
 *          capacity", "BSGS: missing base representative", "BSGS: representative", "BSGS: stabilizer",
 *          "BSGS: order metadata"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bsgs_contains(const datamunge_algorithms_BSGS* group, const int* perm,
                                                                    size_t size, bool* out);

/** @brief Generators of S_n: the transposition (0 1) and the n-cycle i -> i+1 mod n.
 *  @param n Degree in [2, 64].
 *  @param swap Caller buffer of n ints for the transposition.
 *  @param cycle Caller buffer of n ints for the cycle.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("symmetric group: degree [2,64]"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_symmetric_group_generators(int n, int* swap, int* cycle);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SCHREIER_SIMS_H */
