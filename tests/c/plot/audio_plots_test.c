/** @file audio_plots_test.c
 *  @brief Tests strided power conversion and native waveform, power, and mel builders.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/audio_plots.h>
#include "../check.h"

#include <fenv.h>
#include <math.h>
#include <stdlib.h>

/** @brief Tracks allocations and fails a selected call. */
typedef struct AudioAllocations {
  size_t calls; /**< Allocator calls so far. */
  size_t fail; /**< One-based call to fail, or zero. */
  size_t live; /**< Current live allocations. */
} AudioAllocations;

/** @brief Allocates through the system allocator unless this call is selected to fail. */
static void* audio_alloc(size_t size, void* user) {
  AudioAllocations* state = user;
  if (++state->calls == state->fail) return NULL;
  void* result = malloc(size);
  if (result) ++state->live;
  return result;
}

/** @brief Reallocates without changing the live count unless the input was NULL. */
static void* audio_realloc(void* pointer, size_t size, void* user) {
  AudioAllocations* state = user;
  if (!pointer) return audio_alloc(size, user);
  if (++state->calls == state->fail) return NULL;
  return realloc(pointer, size);
}

/** @brief Releases an allocation and removes it from the live count. */
static void audio_free(void* pointer, void* user) {
  AudioAllocations* state = user;
  if (pointer) --state->live;
  free(pointer);
}

/** @brief Exercises the C-owned output, row stride, dB floor, and input validation. */
static void check_power(void) {
  const double power[] = {4, 0, .4, 0, 0, 0, .004, 0, 0, 0, 0};
  datamunge_cvec_f64 rows[] = {{power, 3, 2}, {power + 6, 3, 2}};
  double* db = NULL;
  CHECK_OK(datamunge_plot_power_to_db(rows, 2, 30, &db));
  CHECK(db != NULL);
  if (db) {
    CHECK(db[0] == 0);
    CHECK_NEAR(db[1], -10, 1e-12);
    for (size_t i = 2; i < 6; ++i) CHECK(db[i] == -30);
  }
  datamunge_free(db);
  rows[1].size = 2;
  CHECK_STATUS(datamunge_plot_power_to_db(rows, 2, 30, &db), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power_to_db: ragged rows");
  double bad = -1;
  rows[0] = datamunge_cvec_f64_of(&bad, 1);
  CHECK_STATUS(datamunge_plot_power_to_db(rows, 1, 30, &db), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "power_to_db: power must be finite and non-negative");
  bad = 0;
  CHECK_OK(datamunge_plot_power_to_db(rows, 1, 80, &db));
  if (db) CHECK(db[0] == -80);
  datamunge_free(db);
}

/** @brief Creates three independent builders for one clip's panels. */
static void create_panels(datamunge_plot_RPlot* owned[3], datamunge_plot_PlotBuilder panels[3]) {
  for (size_t i = 0; i < 3; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&owned[i]));
    panels[i] = datamunge_plot_RPlot_builder(owned[i]);
  }
}

/** @brief Checks clip titles, both feature panels, shared bounds and pooled frequency coordinates. */
static void check_panels(const datamunge_plot_AudioExample* clips, const datamunge_plot_AudioPanelsOptions* options) {
  datamunge_plot_RPlot* owned[6];
  datamunge_plot_PlotBuilder panels[6];
  for (size_t c = 0; c < 6; c += 3) create_panels(owned + c, panels + c);
  const int rounding = fegetround();
  const bool changed = rounding >= 0 && fesetround(FE_UPWARD) == 0;
  CHECK_OK(datamunge_plot_audio_panels(clips, 2, options, panels));
  if (changed) {
    CHECK(fegetround() == FE_UPWARD);
    CHECK(fesetround(rounding) == 0);
  }
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "yes: right (yes 0.750, no 0.250)");
  CHECK(view.n_series == 1 && view.settings->x_min == 0 && view.settings->x_max == 1);
  if (view.n_series) {
    CHECK(view.series[0].nx == 8 && view.series[0].y[0] == 1 && view.series[0].y[2] == -1);
    CHECK(view.series[0].x[6] == .75);
  }
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK_STR(view.title.data, "no: wrong (yes 0.750, no 0.250)");
  datamunge_plot_RPlot_view(owned[2], &view);
  CHECK_STR(view.title.data, "spectrogram");
  CHECK_STR(view.subtitle.data, "power in dB, top 30 dB shown");
  CHECK(view.n_series > 0);
  if (view.n_series) CHECK_NEAR(view.series[0].y[0], -1.0 / 3000, 1e-15);
  datamunge_plot_RPlot_view(owned[4], &view);
  CHECK_STR(view.title.data, "mel spectrogram (model input)");
  CHECK_STR(view.subtitle.data, "log mel, shared range 0 to 4");
  datamunge_plot_RPlot_view(owned[5], &view);
  CHECK_STR(view.subtitle.data, "log mel, shared range 0 to 4");
  for (size_t i = 0; i < 6; ++i) datamunge_plot_RPlot_free(owned[i]);
}

/** @brief Replays every allocation failure in the successful single-clip build. */
static void check_allocation_failures(AudioAllocations* state, datamunge_plot_AudioExample clip,
    const datamunge_plot_AudioPanelsOptions* options) {
  datamunge_plot_RPlot* owned[3];
  datamunge_plot_PlotBuilder panels[3];
  create_panels(owned, panels);
  const size_t start = state->calls;
  CHECK_OK(datamunge_plot_audio_panels(&clip, 1, options, panels));
  const size_t actions = state->calls - start;
  for (size_t i = 0; i < 3; ++i) datamunge_plot_RPlot_free(owned[i]);
  CHECK(state->live == 0);
  for (size_t fail = 1; fail <= actions; ++fail) {
    create_panels(owned, panels);
    state->fail = state->calls + fail;
    CHECK_STATUS(datamunge_plot_audio_panels(&clip, 1, options, panels), DATAMUNGE_NO_MEMORY);
    state->fail = 0;
    for (size_t i = 0; i < 3; ++i) datamunge_plot_RPlot_free(owned[i]);
    CHECK(state->live == 0);
  }

  clip.n_mel = 1;
  create_panels(owned, panels);
  CHECK_STATUS(datamunge_plot_audio_panels(&clip, 1, options, panels), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK(view.n_series == 0);
  for (size_t i = 0; i < 3; ++i) datamunge_plot_RPlot_free(owned[i]);
}

int main(void) {
  AudioAllocations state = {0};
  const datamunge_allocator allocator = {audio_alloc, audio_realloc, audio_free, &state};
  datamunge_set_allocator(&allocator);
  check_power();
  const datamunge_plot_AudioPanelsOptions defaults = datamunge_plot_AudioPanelsOptions_default();
  CHECK(defaults.sample_rate == 16000 && defaults.frame_step == .02 && defaults.top_db == 80 && defaults.max_bins == 64);

  const double samples[] = {1, -1, 0, 0}, power[] = {1, 1, 2, 2, 4, 4, 3, 3};
  const double mel[] = {0, 2, 1, 2}, mel_other[] = {4, 1, 2, 4};
  const datamunge_cvec_f64 spec[] = {datamunge_cvec_f64_of(power, 4), datamunge_cvec_f64_of(power + 4, 4)};
  const datamunge_cvec_f64 mf[] = {datamunge_cvec_f64_of(mel, 2), datamunge_cvec_f64_of(mel + 2, 2)};
  const datamunge_cvec_f64 ms[] = {datamunge_cvec_f64_of(mel_other, 2), datamunge_cvec_f64_of(mel_other + 2, 2)};
  const datamunge_text labels[] = {datamunge_text_of("yes"), datamunge_text_of("no")};
  const double probabilities[] = {.75, .25};
  const datamunge_plot_AudioExample clips[] = {
      {samples, 4, spec, 2, mf, 2, datamunge_text_of("yes"), labels, probabilities, 2},
      {samples, 4, spec, 2, ms, 2, datamunge_text_of("no"), labels, probabilities, 2}};
  const datamunge_plot_AudioPanelsOptions options = {4, .5, 30, 2};
  check_panels(clips, &options);
  check_allocation_failures(&state, clips[0], &options);
  datamunge_plot_RPlot* owned[3];
  datamunge_plot_PlotBuilder panels[3];
  create_panels(owned, panels);
  CHECK_OK(datamunge_plot_audio_panels(clips, 1, NULL, panels));
  datamunge_plot_PlotView spectrum;
  datamunge_plot_RPlot_view(owned[1], &spectrum);
  CHECK_STR(spectrum.subtitle.data, "power in dB, top 80 dB shown");
  for (size_t i = 0; i < 3; ++i) datamunge_plot_RPlot_free(owned[i]);
  CHECK(state.live == 0);
  datamunge_set_allocator(NULL);
  return check_finish();
}
