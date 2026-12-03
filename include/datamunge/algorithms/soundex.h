/** @file soundex.h
 *  @brief ASCII American Soundex keys with per-byte transition histories.
 *
 *  C++: datamunge/algorithms/soundex.hpp wraps this API (soundex_groups stays in C++).
 */
#ifndef DATAMUNGE_ALGORITHMS_SOUNDEX_H
#define DATAMUNGE_ALGORITHMS_SOUNDEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Input and history policies; zero disables a cap. */
typedef struct datamunge_algorithms_SoundexOptions {
  size_t max_bytes;          /**< Input bytes, including the unused suffix (default 1000000). */
  size_t max_history_values; /**< Records plus copied partial-key/action bytes (default 1000000). */
} datamunge_algorithms_SoundexOptions;

/** @brief One byte transition (or the final pad record). */
typedef struct datamunge_algorithms_SoundexStep {
  size_t offset;          /**< Consumed byte position; the pad record uses the consumed count. */
  unsigned char original; /**< Input byte; zero in the pad record. */
  char uppercase;         /**< ASCII uppercase byte (non-ASCII unchanged). */
  char group;             /**< Consonant class '1'..'6', or '0'. */
  char previous;          /**< Previous consonant class. */
  const char* action;     /**< Static "retain-first", "append", "suppress", "transparent", "reset" or "pad". */
  char partial[5];        /**< NUL-terminated key after the transition. */
  size_t partial_size;    /**< Key length (the first byte may itself be NUL). */
} datamunge_algorithms_SoundexStep;

/** @brief Key, work and optional history. Release with datamunge_algorithms_SoundexRun_free(). */
typedef struct datamunge_algorithms_SoundexRun {
  char code[5];                             /**< NUL-terminated four-byte key, or "" for empty input
                                                 (the first byte is the raw first input byte, which may be NUL). */
  size_t scanned_bytes;                     /**< Consumed prefix bytes. */
  size_t emitted_digits;                    /**< Appended consonant digits (excluding padding). */
  size_t padding;                           /**< Zero padding count. */
  datamunge_algorithms_SoundexStep* history; /**< Transitions (trace only), else NULL. */
  size_t history_size;                      /**< Number of transitions. */
} datamunge_algorithms_SoundexRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_SoundexOptions datamunge_algorithms_SoundexOptions_default(void) {
  datamunge_algorithms_SoundexOptions o;
  o.max_bytes = 1000000;
  o.max_history_values = 1000000;
  return o;
}

/** @brief Encodes a name.
 *  @param name Raw bytes.  @param options Policies.  @param capture Nonzero to record transitions.
 *  @param out Receives the run; release with datamunge_algorithms_SoundexRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("soundex: bytes", "soundex: history capacity",
 *          "soundex: history policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_soundex_run(datamunge_text name, datamunge_algorithms_SoundexOptions options,
                                                                  int capture, datamunge_algorithms_SoundexRun* out);

/** @brief Releases a run's history (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_SoundexRun_free(datamunge_algorithms_SoundexRun* run);

/** @brief Key of a name with no byte cap.
 *  @param name Raw bytes.  @param out Receives the NUL-terminated key ("" for empty input). */
DATAMUNGE_C_API void datamunge_algorithms_soundex(datamunge_text name, char out[5]);

/** @brief The twenty static example names.
 *  @param count Receives 20 (may be NULL).
 *  @return Static array of names. */
DATAMUNGE_C_API const char* const* datamunge_algorithms_soundex_example_names(size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SOUNDEX_H */
