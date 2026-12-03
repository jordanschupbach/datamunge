/** @file goertzel.h
 *  @brief Goertzel single-bin power with recurrence records, sinusoid and DTMF signal synthesis
 *         and an eight-tone DTMF peak search.
 *
 *  s0 = x[i] + c s1 - s2 with c = 2 cos(omega); the raw power is s1^2 + s2^2 - c s1 s2
 *  (zero for empty input). In legacy-bin mode omega = 2 pi trunc(0.5 + N f / fs) / N;
 *  in unrounded mode omega = 2 pi f / fs; the bin interface uses omega = 2 pi k / N.
 *
 *  C++: datamunge/algorithms/goertzel.hpp wraps this API.
 *
 *  Reference: Goertzel (1958), An algorithm for the evaluation of finite trigonometric series,
 *  American Mathematical Monthly 65(1).
 */
#ifndef DATAMUNGE_ALGORITHMS_GOERTZEL_H
#define DATAMUNGE_ALGORITHMS_GOERTZEL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Frequency selection. */
typedef enum datamunge_algorithms_GoertzelFrequencyMode {
  DATAMUNGE_ALGORITHMS_GOERTZEL_LEGACY_BIN = 0, /**< Truncated offset bin trunc(0.5 + N f / fs). */
  DATAMUNGE_ALGORITHMS_GOERTZEL_UNROUNDED = 1   /**< Supplied frequency directly. */
} datamunge_algorithms_GoertzelFrequencyMode;

/** @brief Selection, final states and raw power. */
typedef struct datamunge_algorithms_GoertzelRun {
  size_t sample_count;                                       /**< Number of samples. */
  bool bin_indexed;                                          /**< Bin interface. */
  datamunge_algorithms_GoertzelFrequencyMode frequency_mode; /**< Mode (frequency calls). */
  int selected_bin;                                          /**< Legacy selected bin. */
  size_t bin;                                                /**< Supplied bin (bin calls). */
  bool has_coefficient;                                      /**< omega/coefficient evaluated. */
  double omega;                                              /**< Angular frequency. */
  double coefficient;                                        /**< 2 cos(omega). */
  double s1;                                                 /**< Final newest state. */
  double s2;                                                 /**< Final older state. */
  double power;                                              /**< Raw power. */
  size_t sample_updates;                                     /**< Recurrence updates. */
} datamunge_algorithms_GoertzelRun;

/** @brief Record kinds. */
typedef enum datamunge_algorithms_GoertzelEventKind {
  DATAMUNGE_ALGORITHMS_GOERTZEL_INITIAL = 0, /**< Before the recurrence (value = coefficient). */
  DATAMUNGE_ALGORITHMS_GOERTZEL_SAMPLE = 1,  /**< One update (value = s0). */
  DATAMUNGE_ALGORITHMS_GOERTZEL_STOP = 2     /**< Final states (value = power). */
} datamunge_algorithms_GoertzelEventKind;

/** @brief One record. */
typedef struct datamunge_algorithms_GoertzelEvent {
  datamunge_algorithms_GoertzelEventKind kind; /**< Kind. */
  size_t index;                                /**< Sample index (N for stop). */
  double input;                                /**< Sample (0 for metadata). */
  double before_s1;                            /**< Newest prior state. */
  double before_s2;                            /**< Older prior state. */
  double value;                                /**< Coefficient, s0 or power. */
} datamunge_algorithms_GoertzelEvent;

/** @brief Run and records. Release with datamunge_algorithms_GoertzelTrace_free(). */
typedef struct datamunge_algorithms_GoertzelTrace {
  datamunge_algorithms_GoertzelRun run;       /**< The run. */
  datamunge_algorithms_GoertzelEvent* events; /**< Initial, samples and stop. */
  size_t event_count;                         /**< Number of records. */
} datamunge_algorithms_GoertzelTrace;

/** @brief One sinusoid. */
typedef struct datamunge_algorithms_Sinusoid {
  double frequency_hz;  /**< Frequency in Hz. */
  double amplitude;     /**< Amplitude. */
  double phase_radians; /**< Phase. */
} datamunge_algorithms_Sinusoid;

/** @brief Eight DTMF responses and the peak key. */
typedef struct datamunge_algorithms_DtmfPeaks {
  double target_hz[8];                           /**< Rows then columns, Hz. */
  datamunge_algorithms_GoertzelRun responses[8]; /**< Responses. */
  size_t row;                                    /**< First maximum among rows. */
  size_t column;                                 /**< First maximum among columns. */
  char candidate;                                /**< Key at (row, column). */
  size_t sample_updates;                         /**< Sum of updates. */
} datamunge_algorithms_DtmfPeaks;

/** @brief Releases @p t and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_algorithms_GoertzelTrace_free(datamunge_algorithms_GoertzelTrace* t);

/** @brief Frequency-selected run.
 *  @return DATAMUNGE_INVALID_ARGUMENT for nonfinite samples/frequency/rate, a nonpositive rate or an unknown mode;
 *          DATAMUNGE_OVERFLOW if a selection, state or power is nonfinite or the legacy bin does not fit int. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goertzel_run(const double* x, size_t n, double target_freq,
                                                                   double sample_rate,
                                                                   datamunge_algorithms_GoertzelFrequencyMode mode,
                                                                   datamunge_algorithms_GoertzelRun* out);
/** @brief Bin-indexed run.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a nonfinite sample; DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goertzel_bin_run(const double* x, size_t n, size_t k,
                                                                       datamunge_algorithms_GoertzelRun* out);
/** @brief Frequency-selected run with records (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_goertzel_run(); DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goertzel_trace(const double* x, size_t n, double target_freq,
                                                                     double sample_rate,
                                                                     datamunge_algorithms_GoertzelFrequencyMode mode,
                                                                     size_t max_records,
                                                                     datamunge_algorithms_GoertzelTrace* out);
/** @brief Bin-indexed run with records (max_records 0 disables the quota).
 *  @return As datamunge_algorithms_goertzel_bin_run(); DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_goertzel_bin_trace(const double* x, size_t n, size_t k,
                                                                         size_t max_records,
                                                                         datamunge_algorithms_GoertzelTrace* out);
/** @brief Sum of sinusoids at i / sample_rate, i < n (max_samples 0 disables the quota); free *out with datamunge_free().
 *  @return DATAMUNGE_INVALID_ARGUMENT for a bad rate or descriptor; DATAMUNGE_OVERFLOW for a nonfinite value;
 *          DATAMUNGE_LENGTH_ERROR over the quota; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_sinusoid_signal(size_t n, double sample_rate,
                                                                      const datamunge_algorithms_Sinusoid* terms,
                                                                      size_t term_count, size_t max_samples,
                                                                      double** out);
/** @brief Row plus column tone of a DTMF key; free *out with datamunge_free().
 *  @return DATAMUNGE_INVALID_ARGUMENT for a key outside 0123456789*#ABCD; as datamunge_algorithms_sinusoid_signal(). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dtmf_signal(char key, size_t n, double sample_rate,
                                                                  size_t max_samples, double** out);
/** @brief Eight Goertzel responses and the first row/column maxima.
 *  @return DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_OVERFLOW; DATAMUNGE_LENGTH_ERROR if the update sum overflows. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_dtmf_peaks(const double* x, size_t n, double sample_rate,
                                                                 datamunge_algorithms_GoertzelFrequencyMode mode,
                                                                 datamunge_algorithms_DtmfPeaks* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_GOERTZEL_H */
