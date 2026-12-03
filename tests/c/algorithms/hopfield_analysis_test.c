/* C tests for algorithms/hopfield_analysis.h. */
#include <datamunge/algorithms/hopfield_analysis.h>

#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_HopfieldExperiment e;
  CHECK_OK(datamunge_algorithms_hopfield_original_experiment(2, 20240730, 10000, 0, &e));
  CHECK(e.n == 100 && e.trial_count == 22);
  int signs_ok = 1, diag_ok = 1;
  for (int k = 0; k < 3; ++k)
    for (int i = 0; i < 100; ++i) signs_ok &= (e.memories[k][i] == 1 || e.memories[k][i] == -1);
  for (int i = 0; i < 100; ++i) diag_ok &= e.weights[i * 100 + i] == 0;
  CHECK(signs_ok && diag_ok);
  /* The probe is memory 0 after ten toggles: at most ten differences. */
  int diff = 0;
  for (int i = 0; i < 100; ++i) diff += e.probe[i] != e.memories[0][i];
  CHECK(diff <= 10 && diff % 2 == 0);
  CHECK(e.probe_trace.run.n == 100 && e.probe_trace.sweep_count >= 1);
  /* Level 0 adds no noise: the probe is memory 0 and recall starts at distance 0. */
  CHECK(e.trials[0].noise_percent == 0 && e.trials[0].recall_seed == 1 && e.trials[1].recall_seed == 2);
  CHECK(e.trials[0].initial_distance == 0 && memcmp(e.trials[0].probe, e.memories[0], sizeof e.trials[0].probe) == 0);
  CHECK(e.summaries[0].mean_initial_distance == 0);
  CHECK(e.summaries[10].noise_percent == 50 && e.summaries[10].trials == 2);
  CHECK(e.trials[21].noise_percent == 50);
  for (int l = 0; l < 11; ++l)
    CHECK(e.summaries[l].exact_recovery_fraction == (double)e.summaries[l].exact_recoveries / 2.);
  datamunge_algorithms_HopfieldExperiment again;
  CHECK_OK(datamunge_algorithms_hopfield_original_experiment(2, 20240730, 0, 0, &again));
  CHECK(memcmp(again.memories, e.memories, sizeof e.memories) == 0); /* deterministic */
  CHECK(memcmp(again.trials[13].probe, e.trials[13].probe, sizeof e.trials[13].probe) == 0);
  datamunge_algorithms_HopfieldExperiment_free(&again);
  datamunge_algorithms_HopfieldExperiment_free(&e);
  CHECK(e.trials == NULL && e.weights == NULL);

  CHECK_STATUS(datamunge_algorithms_hopfield_original_experiment(0, 1, 0, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield study requires positive repeats");
  CHECK_STATUS(datamunge_algorithms_hopfield_original_experiment(SIZE_MAX, 1, 0, 0, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopfield study count overflow");
  CHECK_STATUS(datamunge_algorithms_hopfield_original_experiment(1, 1, 10, 0, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopfield study complete trial cap");
  CHECK_STATUS(datamunge_algorithms_hopfield_original_experiment(2, 1, 0, 21, &e), DATAMUNGE_LENGTH_ERROR);

  const int s0[3] = {1, -1, 1}, s1[3] = {-1, -1, 1};
  const int* states[2] = {s0, s1};
  const size_t sizes[2] = {3, 3};
  datamunge_plot_RPlot* rp = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_hopfield_states_plot(&b, states, sizes, 2, datamunge_text_of("S"), 16384));
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series > 0 && v.settings->hide_axes && v.title.size == 1);
  datamunge_plot_RPlot_free(rp);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_algorithms_hopfield_states_plot(&b, states, sizes, 2, datamunge_text_of("S"), 5),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Hopfield state view complete cap");
  CHECK_STATUS(datamunge_algorithms_hopfield_states_plot(&b, states, sizes, 1, datamunge_text_of("S"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield state view needs at least2x2");
  const size_t ragged[2] = {3, 2};
  CHECK_STATUS(datamunge_algorithms_hopfield_states_plot(&b, states, ragged, 2, datamunge_text_of("S"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hopfield state view row lengths");
  const int bad[3] = {1, 0, 1};
  const int* bad_states[2] = {s0, bad};
  CHECK_STATUS(datamunge_algorithms_hopfield_states_plot(&b, bad_states, sizes, 2, datamunge_text_of("S"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
