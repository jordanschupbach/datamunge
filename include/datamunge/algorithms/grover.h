/** @file grover.h
 *  @brief Grover search on the state-vector simulator: checked runs, full phase traces,
 *         success-probability curves and iteration schedules.
 *
 *  C++: datamunge/algorithms/grover.hpp wraps this API (grover, grover_run, grover_trace,
 *  grover_success_trace, grover_first_peak_iterations, detail::grover_step).
 *
 *  Reference: L. K. Grover (1996), A fast quantum mechanical algorithm for database search, STOC.
 */
#ifndef DATAMUNGE_ALGORITHMS_GROVER_H
#define DATAMUNGE_ALGORITHMS_GROVER_H

#include <datamunge/algorithms/fft.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Final summary. */
typedef struct datamunge_algorithms_GroverResult {
  size_t measured;     /**< First maximum-probability basis index. */
  double success_prob; /**< |marked amplitude|^2. */
  int iterations;      /**< Iterations applied. */
} datamunge_algorithms_GroverResult;

/** @brief Caps (zero disables each). */
typedef struct datamunge_algorithms_GroverOptions {
  size_t max_amplitudes;    /**< State size cap (C++ default 1048576). */
  size_t max_trace_entries; /**< Captured complex values cap (C++ default 1000000). */
} datamunge_algorithms_GroverOptions;

/** @brief Selected operator work. */
typedef struct datamunge_algorithms_GroverWork {
  size_t initialized_slots; /**< Amplitudes initialized. */
  size_t hadamard_gates;    /**< Hadamard gates. */
  size_t hadamard_pairs;    /**< Amplitude pairs across Hadamards. */
  size_t oracle_calls;      /**< Phase flips. */
  size_t mean_terms;        /**< Amplitudes summed for means. */
  size_t diffusion_updates; /**< Inversion updates. */
  size_t argmax_terms;      /**< Candidates in the final argmax. */
} datamunge_algorithms_GroverWork;

/** @brief Final state, summary and work. Release with datamunge_algorithms_GroverRun_free(). */
typedef struct datamunge_algorithms_GroverRun {
  datamunge_algorithms_GroverResult result; /**< Summary. */
  datamunge_algorithms_c128* state;         /**< Final amplitudes (library-allocated). */
  size_t size;                              /**< Number of amplitudes (2^n). */
  datamunge_algorithms_GroverWork work;     /**< Work. */
} datamunge_algorithms_GroverRun;

/** @brief One recorded iteration (states of the trace's run.size amplitudes). */
typedef struct datamunge_algorithms_GroverStep {
  int iteration;                             /**< One-based iteration. */
  datamunge_algorithms_c128* after_oracle;    /**< State after the sign flip (library-allocated). */
  datamunge_algorithms_c128 oracle_mean;      /**< Mean after the oracle. */
  datamunge_algorithms_c128* after_diffusion; /**< State after inversion about the mean. */
  double marked_probability;                  /**< |marked amplitude|^2 after diffusion. */
} datamunge_algorithms_GroverStep;

/** @brief Run plus initial state and every iteration. Release with datamunge_algorithms_GroverTrace_free(). */
typedef struct datamunge_algorithms_GroverTrace {
  datamunge_algorithms_GroverRun run;     /**< Final run. */
  datamunge_algorithms_c128* initial;     /**< Post-Hadamard state (library-allocated). */
  datamunge_algorithms_GroverStep* steps; /**< Iterations (library-allocated). */
  size_t step_count;                      /**< Their number. */
  size_t captured_entries;                /**< Retained complex values. */
} datamunge_algorithms_GroverTrace;

/** @brief The default options {1048576, 1000000}.  @return The options. */
DATAMUNGE_C_API datamunge_algorithms_GroverOptions datamunge_algorithms_GroverOptions_default(void);

/** @brief Releases the state of @p run and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GroverRun_free(datamunge_algorithms_GroverRun* run);
/** @brief Releases every array of @p trace and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GroverTrace_free(datamunge_algorithms_GroverTrace* trace);

/** @brief One oracle + diffusion step on a finite state, in place.
 *  @param s Amplitudes.  @param size Their number.  @param target Marked index.
 *  @return DATAMUNGE_INVALID_ARGUMENT for an empty state, bad target or nonfinite input;
 *          DATAMUNGE_OVERFLOW when arithmetic becomes nonfinite (the state may be partly updated). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_step(datamunge_algorithms_c128* s, size_t size,
                                                                  size_t target);

/** @brief Grover with round(pi/4 sqrt(2^n)) iterations and no caps.
 *  @param n Qubits.  @param target Marked index.  @param out Receives the summary.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover(int n, size_t target,
                                                             datamunge_algorithms_GroverResult* out);

/** @brief Grover with an explicit iteration count.
 *  @param n Qubits.  @param target Marked index.  @param iterations Count (>= 0).  @param options Caps.
 *  @param out Receives the run (release with datamunge_algorithms_GroverRun_free()).
 *  @return As datamunge_algorithms_grover(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_run(int n, size_t target, int iterations,
                                                                 datamunge_algorithms_GroverOptions options,
                                                                 datamunge_algorithms_GroverRun* out);

/** @brief Grover with every phase recorded.
 *  @param n Qubits.  @param target Marked index.  @param iterations Count.  @param options Caps.
 *  @param out Receives the trace (release with datamunge_algorithms_GroverTrace_free()).
 *  @return As datamunge_algorithms_grover(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_trace(int n, size_t target, int iterations,
                                                                   datamunge_algorithms_GroverOptions options,
                                                                   datamunge_algorithms_GroverTrace* out);

/** @brief Marked probability before the first and after each of @p max_iters iterations.
 *  @param n Qubits.  @param target Marked index.  @param max_iters Count.
 *  @param out Receives max_iters + 1 library-allocated values (release with datamunge_free()).
 *  @param count Receives their number.
 *  @return As datamunge_algorithms_grover(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_success_trace(int n, size_t target, int max_iters,
                                                                           double** out, size_t* count);

/** @brief floor(pi / (4 asin(2^(-n/2)))), the first peak of the success curve (0 for n <= 1).
 *  @param n Qubits.  @param out Receives the count.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_LENGTH_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_grover_first_peak_iterations(int n, int* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GROVER_H */
