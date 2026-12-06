/** @file audio_plots.c
 *  @brief Native waveform, power, and log mel panel construction.
 */
#include <datamunge/plot/audio_plots.h>

#include "detail/sample_range.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Palette sampling settings for power and mel images. */
enum {
  AUDIO_COLORS = 32 /**< Number of sampled entries along the spectrogram palette. */
};

/** @brief Allocates a numeric scratch rectangle or returns a size or allocation error. */
static datamunge_status audio_matrix(size_t rows, size_t cols, double** out) {
  if (cols > (size_t)PTRDIFF_MAX / sizeof(double) / rows)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "audio plot matrix is too large");
  *out = datamunge_alloc(rows * cols * sizeof(double));
  return *out ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate audio plot matrix");
}

/** @brief Validates rectangular power data and returns its largest element. */
static datamunge_status power_peak(const datamunge_cvec_f64* power, size_t rows, double top_db, double* peak) {
  if (!power || !rows || !power[0].size || !(top_db > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_to_db: need a nonempty matrix and top_db > 0");
  *peak = 0;
  for (size_t i = 0; i < rows; ++i) {
    if (power[i].size != power[0].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_to_db: ragged rows");
    if (!power[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_to_db: missing row data");
    for (size_t j = 0; j < power[i].size; ++j) {
      const double v = datamunge_cvec_f64_get(power[i], j);
      if (!(v >= 0) || !isfinite(v))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_to_db: power must be finite and non-negative");
      if (*peak < v) *peak = v;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Converts validated rows, optionally overwriting the contiguous input. */
static void write_decibels(const datamunge_cvec_f64* power, size_t rows, double peak, double top_db, double* dest) {
  for (size_t i = 0; i < rows; ++i) {
    for (size_t j = 0; j < power[i].size; ++j) {
      const double v = datamunge_cvec_f64_get(power[i], j);
      double db = -top_db;
      if (v > 0) {
        const double relative = 10 * log10(v / peak);
        if (db < relative) db = relative;
      }
      *dest++ = db;
    }
  }
}

datamunge_status datamunge_plot_power_to_db(const datamunge_cvec_f64* power, size_t rows,
    double top_db, double** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "power_to_db: output is required");
  double peak, *data;
  DATAMUNGE_TRY(power_peak(power, rows, top_db, &peak));
  DATAMUNGE_TRY(audio_matrix(rows, power[0].size, &data));
  write_decibels(power, rows, peak, top_db, data);
  *out = data;
  return DATAMUNGE_OK;
}

/** @brief Sets the common audio panel labels after populating its layers. */
static datamunge_status label_panel(datamunge_plot_PlotBuilder* plot, datamunge_text title, const char* subtitle,
    const char* y_label) {
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_of(subtitle)));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("time (s)")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of(y_label));
}

/** @brief Samples the legacy magma-like palette used for both feature images. */
static datamunge_status audio_palette(datamunge_plot_RGB colors[AUDIO_COLORS]) {
  const datamunge_plot_RGB anchors[] = {
      {0, 0, 4, 1}, {59, 15, 112, 1}, {140, 41, 129, 1}, {222, 73, 104, 1}, {254, 159, 109, 1}, {252, 253, 191, 1}};
  datamunge_plot_ColorScale scale;
  DATAMUNGE_TRY(datamunge_plot_ColorScale_sequential(0, 1, anchors, 6, &scale));
  for (size_t k = 0; k < AUDIO_COLORS; ++k)
    DATAMUNGE_TRY(datamunge_plot_ColorScale_color(&scale, (double)k / (AUDIO_COLORS - 1), &colors[k]));
  return DATAMUNGE_OK;
}

/** @brief Formats the title without interpreting embedded NUL bytes in labels. */
static void prediction_title(const datamunge_plot_AudioExample* clip, datamunge_text_buffer* buffer) {
  const datamunge_text truth = clip->truth;
  const datamunge_text best = clip->prediction_labels[0];
  const bool right = truth.size == best.size && (!truth.size || !memcmp(truth.data, best.data, truth.size));
  datamunge_text_append(buffer, truth);
  datamunge_text_append(buffer, datamunge_text_of(right ? ": right (" : ": wrong ("));
  /* Fixed-precision std::format uses nearest rounding regardless of the caller's fenv. */
  const int rounding = fegetround();
  const bool restore = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  for (size_t k = 0; k < clip->n_predictions; ++k) {
    if (k) datamunge_text_append(buffer, datamunge_text_of(", "));
    datamunge_text_append(buffer, clip->prediction_labels[k]);
    datamunge_text_appendf(buffer, " %.3f", clip->prediction_probabilities[k]);
  }
  if (restore) (void)fesetround(rounding);
  datamunge_text_append(buffer, datamunge_text_of(")"));
}

/** @brief Draws up to 2,000 min/max sample pairs with their original times and RMS. */
static datamunge_status waveform_panel(datamunge_plot_PlotBuilder* plot, const datamunge_plot_AudioExample* clip,
    double rate, double duration) {
  const size_t samples = clip->n_waveform;
  const size_t buckets = samples < 2000 ? samples : 2000, points = 2 * buckets;
  double* coordinates;
  DATAMUNGE_TRY(audio_matrix(2, points, &coordinates));
  double* time = coordinates;
  double* amplitude = coordinates + points;
  double peak = 0, ss = 0;
  for (size_t i = 0; i < samples; ++i) {
    const double v = clip->waveform[i];
    const double magnitude = fabs(v);
    if (peak < magnitude) peak = magnitude;
    ss += v * v;
  }
  const size_t whole = samples / buckets, remainder = samples % buckets;
  for (size_t b = 0, start = 0; b < buckets; ++b) {
    const size_t end = (b + 1) * whole + ((b + 1) * remainder) / buckets;
    const datamunge_cvec_f64 window = datamunge_cvec_f64_of(clip->waveform + start, end - start);
    datamunge_plot_sample_range(window, amplitude + 2 * b);
    time[2 * b] = time[2 * b + 1] = (double)start / rate;
    start = end;
  }
  datamunge_text_buffer heading = {0};
  if (clip->n_predictions) prediction_title(clip, &heading);
  const datamunge_text title = clip->n_predictions ? datamunge_text_n(heading.data, heading.size) : clip->truth;
  const datamunge_status status = heading.failed
      ? datamunge_error(DATAMUNGE_NO_MEMORY, "could not format audio predictions")
      : datamunge_plot_line(plot, time, points, amplitude, points, (datamunge_text){0}, (datamunge_plot_RGB){37, 99, 235, 1}, .8);
  datamunge_free(coordinates);
  datamunge_status labeled = status;
  if (labeled == DATAMUNGE_OK) {
    datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
    const double bound = peak < 1e-12 ? 1e-12 : peak;
    labeled = datamunge_plot_PlotSettings_set_x_limits(settings, 0, duration);
    if (labeled == DATAMUNGE_OK) labeled = datamunge_plot_PlotSettings_set_y_limits(settings, -1.15 * bound, 1.15 * bound);
    if (labeled == DATAMUNGE_OK) {
      char p[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], rms[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
      char subtitle[2 * DATAMUNGE_PLOT_FORMAT_VALUE_SIZE + 16];
      datamunge_plot_format_value(peak, 3, p, sizeof(p));
      datamunge_plot_format_value(sqrt(ss / (double)samples), 3, rms, sizeof(rms));
      datamunge_text_snprintf(subtitle, sizeof(subtitle), "peak %s, RMS %s", p, rms);
      labeled = label_panel(plot, title, subtitle, "amplitude");
    }
  }
  datamunge_text_buffer_free(&heading);
  return labeled;
}

/** @brief Fills the time coordinate of each frame. */
static void frame_times(double* values, size_t count, double step) {
  for (size_t i = 0; i < count; ++i) values[i] = ((double)i + .5) * step;
}

/** @brief Populates the frequency axis and averages each row's power in that same bin order. */
static void pool_power(const datamunge_plot_AudioExample* clip, size_t group, size_t pooled_bins, double rate,
    double* frequency, double* power, datamunge_cvec_f64* rows) {
  const size_t bins = clip->spectrogram[0].size;
  for (size_t j = 0; j < pooled_bins; ++j) {
    const size_t start = j * group, width = bins - start < group ? bins - start : group;
    frequency[j] = ((double)start + (double)(width - 1) / 2) * rate / 2 / (double)(bins - 1) / 1000;
  }
  for (size_t i = 0; i < clip->n_spectrogram; ++i) {
    const datamunge_cvec_f64 input = clip->spectrogram[i];
    for (size_t j = 0; j < pooled_bins; ++j) {
      const size_t start = j * group, width = bins - start < group ? bins - start : group;
      double sum = 0;
      for (size_t k = 0; k < width; ++k) sum += datamunge_cvec_f64_get(input, start + k);
      power[j] = sum / (double)width;
    }
    rows[i] = datamunge_cvec_f64_of(power, pooled_bins);
    power += pooled_bins;
  }
}

/** @brief Sets a feature panel's time limits and labels. */
static datamunge_status finish_feature(datamunge_plot_PlotBuilder* plot, double duration, const char* title,
    const char* subtitle, const char* unit) {
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(plot), 0, duration));
  return label_panel(plot, datamunge_text_of(title), subtitle, unit);
}

/** @brief Pools spectrogram bins, converts them in place to decibels, and draws the image. */
static datamunge_status spectrogram_panel(datamunge_plot_PlotBuilder* plot, const datamunge_plot_AudioExample* clip,
    const datamunge_plot_AudioPanelsOptions* options, const datamunge_plot_RGB* palette, double duration) {
  const size_t frames = clip->n_spectrogram, bins = clip->spectrogram[0].size;
  for (size_t i = 0; i < frames; ++i)
    if (clip->spectrogram[i].size != bins || !clip->spectrogram[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: ragged spectrogram rows");
  const size_t target = options->max_bins < 2 ? 2 : options->max_bins;
  const size_t group = bins / target + (bins % target != 0);
  const size_t pooled_bins = bins / group + (bins % group != 0);
  if (frames > SIZE_MAX / sizeof(datamunge_cvec_f64))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "audio plot matrix is too large");
  double* power;
  DATAMUNGE_TRY(audio_matrix(frames, pooled_bins, &power));
  double* axes = NULL;
  datamunge_cvec_f64* rows = datamunge_alloc(frames * sizeof(*rows));
  datamunge_status status = rows
      ? audio_matrix(1, frames + pooled_bins, &axes)
      : datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate audio plot rows");
  if (status == DATAMUNGE_OK) {
    frame_times(axes, frames, options->frame_step);
    pool_power(clip, group, pooled_bins, options->sample_rate, axes + frames, power, rows);
    double peak;
    status = power_peak(rows, frames, options->top_db, &peak);
    if (status == DATAMUNGE_OK) {
      write_decibels(rows, frames, peak, options->top_db, power);
      status = datamunge_plot_image(plot, axes, frames, axes + frames, pooled_bins, rows, frames,
          palette, AUDIO_COLORS, -options->top_db, 0);
    }
  }
  datamunge_free(rows);
  datamunge_free(axes);
  datamunge_free(power);
  if (status != DATAMUNGE_OK) return status;
  char top[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], subtitle[sizeof(top) + 32];
  datamunge_plot_format_value(options->top_db, 3, top, sizeof(top));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "power in dB, top %s dB shown", top);
  return finish_feature(plot, duration, "spectrogram", subtitle, "frequency (kHz)");
}

/** @brief Draws log mel data with clip-independent color limits. */
static datamunge_status mel_panel(datamunge_plot_PlotBuilder* plot, const datamunge_plot_AudioExample* clip,
    double frame_step, const datamunge_plot_RGB* palette, double duration, double low, double high) {
  const size_t frames = clip->n_mel, bands = clip->mel[0].size;
  for (size_t i = 0; i < frames; ++i)
    if (clip->mel[i].size != bands)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: ragged mel rows");
  if (bands > SIZE_MAX - frames)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "audio plot matrix is too large");
  double* axes;
  DATAMUNGE_TRY(audio_matrix(1, frames + bands, &axes));
  frame_times(axes, frames, frame_step);
  for (size_t k = 0; k < bands; ++k) axes[frames + k] = (double)k;
  const datamunge_status status =
      datamunge_plot_image(plot, axes, frames, axes + frames, bands, clip->mel, frames, palette, AUDIO_COLORS, low, high);
  datamunge_free(axes);
  if (status != DATAMUNGE_OK) return status;
  char lo[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], hi[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(lo) + sizeof(hi) + 32];
  datamunge_plot_format_value(low, 3, lo, sizeof(lo));
  datamunge_plot_format_value(high, 3, hi, sizeof(hi));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "log mel, shared range %s to %s", lo, hi);
  return finish_feature(plot, duration, "mel spectrogram (model input)", subtitle, "mel band");
}

/** @brief Checks panel minima and finds the shared finite range across all mel samples. */
static datamunge_status shared_mel_range(const datamunge_plot_AudioExample* clips, size_t count,
    double* low, double* high) {
  *low = 1e300;
  *high = -1e300;
  for (size_t c = 0; c < count; ++c) {
    const datamunge_plot_AudioExample* clip = &clips[c];
    if (!clip->waveform || !clip->n_waveform || !clip->spectrogram || clip->n_spectrogram < 2 ||
        clip->spectrogram[0].size < 2 || !clip->mel || clip->n_mel < 2 || clip->mel[0].size < 2)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: need a waveform and at least 2 frames, bins and mel bands");
    if (clip->n_predictions && (!clip->prediction_labels || !clip->prediction_probabilities))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: missing predictions");
    for (size_t i = 0; i < clip->n_mel; ++i) {
      const datamunge_cvec_f64 row = clip->mel[i];
      if (row.size && !row.data)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: missing mel row data");
      for (size_t j = 0; j < row.size; ++j) {
        const double v = datamunge_cvec_f64_get(row, j);
        if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: mel values must be finite");
        if (v < *low) *low = v;
        if (*high < v) *high = v;
      }
    }
  }
  if (!(*high > *low)) *high = *low + 1;
  return DATAMUNGE_OK;
}

datamunge_plot_AudioPanelsOptions datamunge_plot_AudioPanelsOptions_default(void) {
  return (datamunge_plot_AudioPanelsOptions){16000, .02, 80, 64};
}

datamunge_status datamunge_plot_audio_panels(const datamunge_plot_AudioExample* clips, size_t count,
    const datamunge_plot_AudioPanelsOptions* options, datamunge_plot_PlotBuilder* panels) {
  const datamunge_plot_AudioPanelsOptions defaults = datamunge_plot_AudioPanelsOptions_default();
  if (!options) options = &defaults;
  if (!clips || !count || !(options->sample_rate > 0) || !(options->frame_step > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: need clips and positive rates");
  if (!panels) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_audio_panels: missing panel builders");
  if (count > SIZE_MAX / sizeof(*panels) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "too many audio panels");
  double low, high;
  DATAMUNGE_TRY(shared_mel_range(clips, count, &low, &high));
  datamunge_plot_RGB palette[AUDIO_COLORS];
  DATAMUNGE_TRY(audio_palette(palette));
  for (size_t c = 0; c < count; ++c) {
    const datamunge_plot_AudioExample* clip = &clips[c];
    const double duration = (double)clip->n_waveform / options->sample_rate;
    DATAMUNGE_TRY(waveform_panel(&panels[c], clip, options->sample_rate, duration));
    DATAMUNGE_TRY(spectrogram_panel(&panels[count + c], clip, options, palette, duration));
    DATAMUNGE_TRY(mel_panel(&panels[2 * count + c], clip, options->frame_step, palette, duration, low, high));
  }
  return DATAMUNGE_OK;
}
