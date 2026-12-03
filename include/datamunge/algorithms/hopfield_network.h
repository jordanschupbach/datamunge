/** @file hopfield_network.h
 *  @brief Bipolar Hopfield network: Hebbian training, energy, and shuffled asynchronous recall
 *         with per-sweep records.
 *
 *  Weight matrices are given as row pointers plus row lengths (n rows), so ragged input is
 *  diagnosed here. Recall shuffles the neuron order each sweep with a Fisher-Yates pass driven by
 *  datamunge_random_uniform_u64() over a seeded MT19937-64 engine.
 *
 *  C++: datamunge/algorithms/hopfield_network.hpp wraps this API.
 *
 *  Reference: J. J. Hopfield (1982), Neural networks and physical systems with emergent collective
 *  computational abilities, PNAS 79(8).
 */
#ifndef DATAMUNGE_ALGORITHMS_HOPFIELD_NETWORK_H
#define DATAMUNGE_ALGORITHMS_HOPFIELD_NETWORK_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables). C++ defaults: 10000, 1000000, 1000000. */
typedef struct datamunge_algorithms_HopfieldOptions {
  size_t max_neurons;       /**< Neuron cap. */
  size_t max_weights;       /**< n * n cap. */
  size_t max_trace_entries; /**< Logical history cap (traces only). */
} datamunge_algorithms_HopfieldOptions;

/** @brief Why recall stopped. */
typedef enum datamunge_algorithms_HopfieldStop {
  DATAMUNGE_ALGORITHMS_HOPFIELD_NO_CHANGE = 0,  /**< A sweep changed no neuron. */
  DATAMUNGE_ALGORITHMS_HOPFIELD_SWEEP_LIMIT = 1 /**< The sweep budget ran out. */
} datamunge_algorithms_HopfieldStop;

/** @brief Work counters. */
typedef struct datamunge_algorithms_HopfieldWork {
  size_t field_terms;             /**< Weighted-state terms added to local fields. */
  size_t neuron_updates;          /**< Neuron decisions. */
  size_t flips;                   /**< Decisions that changed a sign. */
  size_t diagnostic_energy_terms; /**< Energy terms computed for traces only. */
} datamunge_algorithms_HopfieldWork;

/** @brief Recall result. Release with datamunge_algorithms_HopfieldRecallRun_free(). */
typedef struct datamunge_algorithms_HopfieldRecallRun {
  int* state;                             /**< Final state (n signs). */
  size_t n;                               /**< Neuron count. */
  size_t sweeps;                          /**< Sweeps applied. */
  datamunge_algorithms_HopfieldStop stop; /**< Terminal branch. */
  datamunge_algorithms_HopfieldWork work; /**< Work counters. */
} datamunge_algorithms_HopfieldRecallRun;

/** @brief One neuron decision. */
typedef struct datamunge_algorithms_HopfieldUpdate {
  size_t neuron; /**< Neuron updated. */
  double field;  /**< Local field from the current state. */
  int before;    /**< Sign before. */
  int after;     /**< Sign chosen (field >= 0 ? +1 : -1). */
} datamunge_algorithms_HopfieldUpdate;

/** @brief One sweep summary. */
typedef struct datamunge_algorithms_HopfieldSweep {
  size_t sweep;         /**< One-based sweep number. */
  size_t flips;         /**< Sign changes in the sweep. */
  double energy_before; /**< Energy before the sweep. */
  double energy_after;  /**< Energy after the sweep. */
} datamunge_algorithms_HopfieldSweep;

/** @brief Recall with every sweep. Sweep k's order, updates and end state are rows k of the
 *         flattened arrays (n entries each). Release with datamunge_algorithms_HopfieldRecallTrace_free(). */
typedef struct datamunge_algorithms_HopfieldRecallTrace {
  datamunge_algorithms_HopfieldRecallRun run;   /**< The recall. */
  double initial_energy;                        /**< Energy of the initial state. */
  datamunge_algorithms_HopfieldSweep* sweeps;   /**< Sweep summaries. */
  size_t sweep_count;                           /**< Number of sweeps. */
  size_t* orders;                               /**< sweep_count * n shuffled orders. */
  datamunge_algorithms_HopfieldUpdate* updates; /**< sweep_count * n decisions. */
  int* states_after;                            /**< sweep_count * n end states. */
  size_t captured_entries;                      /**< Logical history units retained. */
} datamunge_algorithms_HopfieldRecallTrace;

/** @brief n * n with overflow and container-size checks.
 *  @param n Neuron count.
 *  @param out Receives n * n.
 *  @return DATAMUNGE_LENGTH_ERROR ("Hopfield weight count", "Hopfield matrix size"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_square(size_t n, size_t* out);

/** @brief Checks that every value is -1 or +1.
 *  @param state Values.
 *  @param n Number of values.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hopfield signs must be -1 or +1"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_signs(const int* state, size_t n);

/** @brief Checks a square, finite, symmetric, zero-diagonal weight matrix.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of rows.
 *  @return DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_network(const double* const* rows,
                                                                       const size_t* row_sizes, size_t n);

/** @brief Checks a state's length against the neuron count, then its signs.
 *  @param n Neuron count.
 *  @param state Signs.
 *  @param state_size Number of signs.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hopfield state length", bad signs). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_state(size_t n, const int* state, size_t state_size);

/** @brief Checks the matrix size against the caps.
 *  @param n Neuron count.
 *  @param options Caps.
 *  @return As datamunge_algorithms_hopfield_square(); DATAMUNGE_LENGTH_ERROR ("Hopfield matrix policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_admit(size_t n,
                                                                     datamunge_algorithms_HopfieldOptions options);

/** @brief Energy -1/2 sum w_ij s_i s_j without input validation.
 *  @param rows Row pointers of an n-by-n matrix.
 *  @param n Neuron count.
 *  @param state n signs.
 *  @param diagnostic_terms Incremented per term when not NULL.
 *  @param out Receives the energy.
 *  @return DATAMUNGE_OVERFLOW ("Hopfield nonfinite energy"); DATAMUNGE_LENGTH_ERROR on counter overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_energy_terms(const double* const* rows, size_t n,
                                                                            const int* state, size_t* diagnostic_terms,
                                                                            double* out);

/** @brief Energy of a state after validating the network and state.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of rows.
 *  @param state Signs.
 *  @param state_size Number of signs.
 *  @param out Receives the energy.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_energy(const double* const* rows,
                                                                      const size_t* row_sizes, size_t n,
                                                                      const int* state, size_t state_size, double* out);

/** @brief Hebbian training: w_ij = (1/n) sum_p p_i p_j for i != j.
 *  @param patterns Pattern pointers.
 *  @param pattern_sizes Pattern lengths (all must equal the first).
 *  @param count Number of patterns.
 *  @param options Caps.
 *  @param weights Receives the library-allocated n * n row-major matrix (free with datamunge_free();
 *         NULL when n is 0).
 *  @param n Receives the neuron count.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hopfield pattern row length", bad signs); as
 *          datamunge_algorithms_hopfield_admit(); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_train(const int* const* patterns,
                                                                     const size_t* pattern_sizes, size_t count,
                                                                     datamunge_algorithms_HopfieldOptions options,
                                                                     double** weights, size_t* n);

/** @brief Asynchronous recall for up to @p max_sweeps sweeps.
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of rows.
 *  @param state Initial signs.
 *  @param state_size Number of signs.
 *  @param max_sweeps Sweep budget.
 *  @param seed MT19937-64 seed.
 *  @param options Caps.
 *  @param out Receives the result (zeroed first).
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW ("Hopfield
 *          nonfinite field"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_recall_run(
    const double* const* rows, const size_t* row_sizes, size_t n, const int* state, size_t state_size,
    size_t max_sweeps, uint64_t seed, datamunge_algorithms_HopfieldOptions options,
    datamunge_algorithms_HopfieldRecallRun* out);

/** @brief datamunge_algorithms_hopfield_recall_run() recording every sweep (history cap applies).
 *  @param rows Row pointers.
 *  @param row_sizes Row lengths.
 *  @param n Number of rows.
 *  @param state Initial signs.
 *  @param state_size Number of signs.
 *  @param max_sweeps Sweep budget.
 *  @param seed MT19937-64 seed.
 *  @param options Caps.
 *  @param out Receives the trace.
 *  @return As datamunge_algorithms_hopfield_recall_run(); DATAMUNGE_LENGTH_ERROR ("Hopfield history policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_recall_trace(
    const double* const* rows, const size_t* row_sizes, size_t n, const int* state, size_t state_size,
    size_t max_sweeps, uint64_t seed, datamunge_algorithms_HopfieldOptions options,
    datamunge_algorithms_HopfieldRecallTrace* out);

/** @brief Number of positions where two sign vectors differ.
 *  @param a First signs.
 *  @param a_size Its length.
 *  @param b Second signs.
 *  @param b_size Its length.
 *  @param out Receives the distance.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Hopfield Hamming lengths differ", bad signs). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_hamming(const int* a, size_t a_size, const int* b,
                                                                       size_t b_size, size_t* out);

/** @brief Releases a recall result (accepts NULL) and zeroes it. @param run The result. */
DATAMUNGE_C_API void datamunge_algorithms_HopfieldRecallRun_free(datamunge_algorithms_HopfieldRecallRun* run);
/** @brief Releases a recall trace (accepts NULL) and zeroes it. @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_HopfieldRecallTrace_free(datamunge_algorithms_HopfieldRecallTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HOPFIELD_NETWORK_H */
