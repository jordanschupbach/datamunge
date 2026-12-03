/** @file audio_plots.h
 *  @brief Audio clips as waveform, spectrogram and mel-spectrogram panels.
 *
 *  C++: datamunge/plot/audio_plots.hpp (`graphics::power_to_db()`, `plot_audio_panels()`). The
 *  C++ wrapper assembles the `RLayout` (3 rows: waveforms, spectrograms, mel spectrograms) from
 *  the panels built here.
 */
#ifndef DATAMUNGE_PLOT_AUDIO_PLOTS_H
#define DATAMUNGE_PLOT_AUDIO_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One clip (borrowed). */
typedef struct datamunge_plot_AudioExample {
  const double* waveform;                  /**< Samples. */
  size_t n_waveform;                       /**< Number of samples. */
  const datamunge_cvec_f64* spectrogram;   /**< Frames x frequency bins of power. */
  size_t n_spectrogram;                    /**< Number of spectrogram frames. */
  const datamunge_cvec_f64* mel;           /**< Frames x mel bands (log-scaled). */
  size_t n_mel;                            /**< Number of mel frames. */
  datamunge_text truth;                    /**< True label. */
  const datamunge_text* prediction_labels; /**< Top predictions, best first. */
  const double* prediction_probabilities;  /**< Their probabilities. */
  size_t n_predictions;                    /**< Number of predictions. */
} datamunge_plot_AudioExample;

/** @brief Options of datamunge_plot_audio_panels(). */
typedef struct datamunge_plot_AudioPanelsOptions {
  double sample_rate; /**< Samples per second. */
  double frame_step;  /**< Seconds between spectrogram frames. */
  double top_db;      /**< Dynamic range of the spectrogram panels. */
  size_t max_bins;    /**< Frequency bins drawn; more are averaged (in power) in groups. */
} datamunge_plot_AudioPanelsOptions;

/** @brief The C++ defaults (16000 Hz, 0.02 s, 80 dB, 64 bins). */
DATAMUNGE_C_API datamunge_plot_AudioPanelsOptions datamunge_plot_AudioPanelsOptions_default(void);

/** @brief Power to decibels relative to the peak, floored at -top_db (zero power gives -top_db).
 *  @param power Rows of power (equal lengths).
 *  @param rows Number of rows.
 *  @param top_db Dynamic range (positive).
 *  @param out Receives rows * power[0].size values, row-major; release with datamunge_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the C++ messages) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_power_to_db(const datamunge_cvec_f64* power, size_t rows, double top_db,
                                                           double** out);

/** @brief Builds the panels of `plot_audio_panels()`: per clip a waveform, a spectrogram in dB
 *         and the mel spectrogram on one shared colour range.
 *  @param clips Clips.
 *  @param n Number of clips (at least one).
 *  @param options Options (NULL: defaults).
 *  @param panels 3 * n builders of fresh plots: the n waveforms, then the n spectrograms, then the
 *         n mel spectrograms.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (the C++ messages) or DATAMUNGE_NO_MEMORY. On
 *          error the panels may be partly written. */
DATAMUNGE_C_API datamunge_status datamunge_plot_audio_panels(const datamunge_plot_AudioExample* clips, size_t n,
                                                            const datamunge_plot_AudioPanelsOptions* options,
                                                            datamunge_plot_PlotBuilder* panels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_AUDIO_PLOTS_H */
