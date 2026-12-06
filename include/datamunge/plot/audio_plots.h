/** @file audio_plots.h
 *  @brief Audio envelopes, relative power in decibels, and model-input panels.
 *  C++: datamunge/plot/audio_plots.hpp.
 */
#ifndef DATAMUNGE_PLOT_AUDIO_PLOTS_H
#define DATAMUNGE_PLOT_AUDIO_PLOTS_H

#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Converts finite nonnegative power to decibels relative to the matrix peak.
 *
 *  Zero power and values below the displayed range map to -top_db.
 *  @param power Borrowed row views, with the same positive number of values per row.
 *  @param n_rows Positive row count.
 *  @param top_db Positive dynamic range in decibels.
 *  @param out Receives a contiguous row-major array on success. Release it with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid shape or values,
 *          DATAMUNGE_LENGTH_ERROR for an oversized result, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double power[] = {1, 0.1, 0};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(power, 3);
 *  double* db;
 *  if (datamunge_plot_power_to_db(&row, 1, 80, &db) == DATAMUNGE_OK) {
 *    // db holds 0, -10 and -80.
 *    datamunge_free(db);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_power_to_db(const datamunge_cvec_f64* power, size_t n_rows,
    double top_db, double** out);

/** @brief Samples, features, truth and predictions for one borrowed clip. */
typedef struct datamunge_plot_AudioExample {
  const double* waveform; /**< Contiguous waveform samples. */
  size_t n_waveform; /**< Positive number of waveform samples. */
  const datamunge_cvec_f64* spectrogram; /**< Power frames by frequency bin, spanning zero to Nyquist. */
  size_t n_spectrogram; /**< Number of spectrogram frames. */
  const datamunge_cvec_f64* mel; /**< Log mel frames by band, as passed to the model. */
  size_t n_mel; /**< Number of mel frames. */
  datamunge_text truth; /**< Ground-truth label. */
  const datamunge_text* prediction_labels; /**< Borrowed predictions, best first. May be NULL when empty. */
  const double* prediction_probabilities; /**< Corresponding scores, displayed with three decimals. */
  size_t n_predictions; /**< Number of predictions. */
} datamunge_plot_AudioExample;

/** @brief Sampling rates and display range for the audio panels. */
typedef struct datamunge_plot_AudioPanelsOptions {
  double sample_rate; /**< Samples per second, positive. */
  double frame_step; /**< Seconds between feature frames, positive. */
  double top_db; /**< Dynamic range of the power panels, positive. */
  size_t max_bins; /**< Pool frequencies to this many bins or fewer, with a minimum target of two. */
} datamunge_plot_AudioPanelsOptions;

/** @brief Returns the defaults of the C++ audio panel builder.
 *  @return 16,000 samples per second, a 0.02 second frame step, 80 dB and 64 bins.
 *  @par Example
 *  @code{.c}
 *  const datamunge_plot_AudioPanelsOptions options = datamunge_plot_AudioPanelsOptions_default();
 *  // options.max_bins is 64.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_plot_AudioPanelsOptions datamunge_plot_AudioPanelsOptions_default(void);

/** @brief Draws a 3-row grid of waveforms, power spectrograms and log mel spectrograms.
 *
 *  Power is converted after bin pooling. Mel panels share one color scale across clips.
 *  Builders may retain previously emitted layers if a later panel fails.
 *  @param clips Borrowed clips, with at least two frames and columns per feature matrix.
 *  @param count Positive number of clips and number of panel columns.
 *  @param options Sampling and display options, or NULL for defaults.
 *  @param panels Borrowed array of 3 * count builders in row-major order, normally empty.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or an error from a destination builder.
 *  @par Example
 *  @code{.c}
 *  const double samples[] = {.5, -.5};
 *  const double features[] = {1, 1, 1, .1};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(features, 2),
 *                                      datamunge_cvec_f64_of(features + 2, 2)};
 *  const datamunge_plot_AudioExample clip = {
 *      .waveform = samples, .n_waveform = 2,
 *      .spectrogram = rows, .n_spectrogram = 2, .mel = rows, .n_mel = 2};
 *  const datamunge_plot_AudioPanelsOptions options = {2, .5, 80, 64};
 *  datamunge_plot_audio_panels(&clip, 1, &options, panels); // Three fresh builders.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_audio_panels(const datamunge_plot_AudioExample* clips, size_t count,
    const datamunge_plot_AudioPanelsOptions* options, datamunge_plot_PlotBuilder* panels);

DATAMUNGE_C_END
#endif
