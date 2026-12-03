/** @file jaro_winkler.h
 *  @brief Jaro and Jaro-Winkler byte-string similarity with work counters and an optional
 *         chronological inspection history.
 *
 *  C++: datamunge/algorithms/jaro_winkler.hpp wraps this API.
 *
 *  References: M. A. Jaro (1989), JASA 84(406); W. E. Winkler (1990), String comparator metrics
 *  and enhanced decision rules in the Fellegi-Sunter model of record linkage.
 */
#ifndef DATAMUNGE_ALGORITHMS_JARO_WINKLER_H
#define DATAMUNGE_ALGORITHMS_JARO_WINKLER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (zero disables). C++ defaults are 1000000 each. */
typedef struct datamunge_algorithms_JaroWinklerOptions {
  size_t max_total_bytes; /**< Cap on the summed input lengths. */
  size_t max_events;      /**< Event cap (trace only). */
} datamunge_algorithms_JaroWinklerOptions;

/** @brief Event phase (C++ JaroWinklerPhase). */
typedef enum datamunge_algorithms_JaroWinklerPhase {
  DATAMUNGE_ALGORITHMS_JARO_WINKLER_CANDIDATE = 0, /**< One visited candidate slot. */
  DATAMUNGE_ALGORITHMS_JARO_WINKLER_ORDER = 1,     /**< One ordered matched-byte comparison. */
  DATAMUNGE_ALGORITHMS_JARO_WINKLER_PREFIX = 2     /**< One prefix equality test. */
} datamunge_algorithms_JaroWinklerPhase;

/** @brief One inspection. */
typedef struct datamunge_algorithms_JaroWinklerEvent {
  datamunge_algorithms_JaroWinklerPhase phase; /**< Phase. */
  size_t first_index;                          /**< First-string byte index. */
  size_t second_index;                         /**< Second-string byte index. */
  int occupied;                                /**< Candidate slot already matched (candidate phase). */
  int compared;                                /**< Whether bytes were compared. */
  uint8_t first_byte;                          /**< First byte (when compared). */
  uint8_t second_byte;                         /**< Second byte (when compared). */
  int equal;                                   /**< Equality outcome (when compared). */
} datamunge_algorithms_JaroWinklerEvent;

/** @brief Work counters. */
typedef struct datamunge_algorithms_JaroWinklerWork {
  size_t candidate_slots;      /**< Visited candidate positions. */
  size_t candidate_byte_tests; /**< Unoccupied-candidate equality tests. */
  size_t order_byte_tests;     /**< Ordered matched-byte comparisons. */
  size_t prefix_byte_tests;    /**< Prefix equality tests (at most 4). */
} datamunge_algorithms_JaroWinklerWork;

/** @brief Scores and ingredients. */
typedef struct datamunge_algorithms_JaroWinklerRun {
  double jaro;             /**< Jaro score (both empty 1, one empty 0). */
  double winkler;          /**< jaro + prefix * scale * (1 - jaro). */
  size_t window;           /**< max(floor(max length / 2) - 1, 0); 0 for empty early exits. */
  size_t matches;          /**< One-to-one window matches. */
  size_t order_mismatches; /**< Unequal positions of the ordered matched sequences. */
  size_t prefix;           /**< Common prefix length, capped at 4. */
  datamunge_algorithms_JaroWinklerWork work; /**< Work counters. */
} datamunge_algorithms_JaroWinklerRun;

/** @brief Run plus copies of the inputs and events. Release with
 *         datamunge_algorithms_JaroWinklerTrace_free(). */
typedef struct datamunge_algorithms_JaroWinklerTrace {
  datamunge_algorithms_JaroWinklerRun run;       /**< Scores. */
  char* first;                                   /**< Copy of the first input (NUL-terminated). */
  size_t first_size;                             /**< First input length. */
  char* second;                                  /**< Copy of the second input (NUL-terminated). */
  size_t second_size;                            /**< Second input length. */
  datamunge_algorithms_JaroWinklerEvent* events; /**< Events in order. */
  size_t event_count;                            /**< Number of events. */
} datamunge_algorithms_JaroWinklerTrace;

/** @brief Jaro similarity of two byte strings.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param out Receives the score in [0, 1].
 *  @return DATAMUNGE_LENGTH_ERROR ("Jaro complete input bytes", "Jaro count overflow");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_similarity(datamunge_text a, datamunge_text b, double* out);

/** @brief Jaro-Winkler similarity (no boost threshold).
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param prefix_scale Prefix weight in [0, 0.25] (C++ default 0.1).
 *  @param out Receives the score.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("Winkler finite scale in [0,.25] required"); as
 *          datamunge_algorithms_jaro_similarity(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_winkler_similarity(datamunge_text a, datamunge_text b,
                                                                              double prefix_scale, double* out);

/** @brief Jaro-Winkler scores with ingredients and work.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param prefix_scale Prefix weight in [0, 0.25].
 *  @param options Caps.
 *  @param out Receives the run.
 *  @return As datamunge_algorithms_jaro_winkler_similarity(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_winkler_run(datamunge_text a, datamunge_text b,
                                                                       double prefix_scale,
                                                                       datamunge_algorithms_JaroWinklerOptions options,
                                                                       datamunge_algorithms_JaroWinklerRun* out);

/** @brief datamunge_algorithms_jaro_winkler_run() recording every inspection.
 *  @param a First bytes.
 *  @param b Second bytes.
 *  @param prefix_scale Prefix weight.
 *  @param options Caps.
 *  @param out Receives the trace (zeroed first).
 *  @return As the run, plus DATAMUNGE_LENGTH_ERROR ("Jaro actual event cap"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_winkler_trace(datamunge_text a, datamunge_text b,
                                                                         double prefix_scale,
                                                                         datamunge_algorithms_JaroWinklerOptions options,
                                                                         datamunge_algorithms_JaroWinklerTrace* out);

/** @brief Releases a trace (accepts NULL) and zeroes it.
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_JaroWinklerTrace_free(datamunge_algorithms_JaroWinklerTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_JARO_WINKLER_H */
