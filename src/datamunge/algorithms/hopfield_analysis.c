/** @file hopfield_analysis.c
 *  @brief Hopfield noise study and state image plot (see hopfield_analysis.h). */
#include <datamunge/algorithms/hopfield_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>

#include <stdint.h>
#include <string.h>

#define HF_N DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS

void datamunge_algorithms_HopfieldExperiment_free(datamunge_algorithms_HopfieldExperiment* e) {
  if (!e) return;
  datamunge_free(e->weights);
  datamunge_algorithms_HopfieldRecallTrace_free(&e->probe_trace);
  for (size_t i = 0; i < e->trial_count; ++i) datamunge_algorithms_HopfieldRecallRun_free(&e->trials[i].recall);
  datamunge_free(e->trials);
  memset(e, 0, sizeof *e);
}

/** @brief Fills @p v with bernoulli(0.5) signs (true -> +1). */
static void hf_signs(datamunge_random_Source* src, int* v) {
  for (size_t i = 0; i < HF_N; ++i) {
    int bit = 0;
    (void)datamunge_random_bernoulli(src, .5, &bit); /* valid probability, infallible engine */
    v[i] = bit ? 1 : -1;
  }
}

/** @brief One position in 0..99. */
static size_t hf_position(datamunge_random_Source* src) {
  uint64_t v = 0;
  (void)datamunge_random_uniform_u64(src, 0, 99, &v);
  return (size_t)v;
}

datamunge_status datamunge_algorithms_hopfield_original_experiment(size_t trials_per_level, uint64_t data_seed,
                                                                   size_t max_trials, size_t max_storage,
                                                                   datamunge_algorithms_HopfieldExperiment* out) {
  memset(out, 0, sizeof *out);
  if (trials_per_level == 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield study requires positive repeats");
  if (trials_per_level > SIZE_MAX / 11) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield study count overflow");
  const size_t total = 11 * trials_per_level;
  if ((max_trials && total > max_trials) || (max_storage && total > max_storage) ||
      total > (size_t)PTRDIFF_MAX / sizeof(datamunge_algorithms_HopfieldNoiseTrial))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield study complete trial cap");

  const datamunge_algorithms_HopfieldOptions defaults = {10000, 1000000, 1000000};
  datamunge_algorithms_HopfieldExperiment e;
  memset(&e, 0, sizeof e);
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, data_seed);
  datamunge_random_Source src = datamunge_random_MersenneTwister64_source(&engine);
  for (int k = 0; k < 3; ++k) hf_signs(&src, e.memories[k]);
  const int* mem[3] = {e.memories[0], e.memories[1], e.memories[2]};
  const size_t mem_sizes[3] = {HF_N, HF_N, HF_N};
  datamunge_status s = datamunge_algorithms_hopfield_train(mem, mem_sizes, 3, defaults, &e.weights, &e.n);
  const double* rows[HF_N];
  size_t row_sizes[HF_N];
  if (s == DATAMUNGE_OK) {
    for (size_t i = 0; i < HF_N; ++i) {
      rows[i] = e.weights + i * HF_N;
      row_sizes[i] = HF_N;
    }
    for (int k = 0; k < 3; ++k) hf_signs(&src, e.random_states[k]);
    memcpy(e.probe, e.memories[0], sizeof e.probe);
    for (unsigned i = 0; i < 10; ++i) e.probe[hf_position(&src)] *= -1;
    s = datamunge_algorithms_hopfield_recall_trace(rows, row_sizes, HF_N, e.probe, HF_N, 100, 1, defaults,
                                                   &e.probe_trace);
  }
  if (s == DATAMUNGE_OK) {
    e.trials = (datamunge_algorithms_HopfieldNoiseTrial*)datamunge_alloc(total * sizeof *e.trials);
    if (!e.trials) s = datamunge_error(DATAMUNGE_NO_MEMORY, "Hopfield study trials");
  }
  for (int pct = 0, level = 0; s == DATAMUNGE_OK && pct <= 50; pct += 5, ++level) {
    datamunge_algorithms_HopfieldNoiseSummary* summary = &e.summaries[level];
    summary->noise_percent = pct;
    summary->trials = trials_per_level;
    double correct = 0, initial_sum = 0;
    for (size_t t = 0; t < trials_per_level && s == DATAMUNGE_OK; ++t) {
      datamunge_algorithms_HopfieldNoiseTrial* trial = &e.trials[e.trial_count];
      memset(trial, 0, sizeof *trial);
      trial->noise_percent = pct;
      trial->recall_seed = (uint64_t)(t + 1);
      memcpy(trial->probe, e.memories[0], sizeof trial->probe);
      for (size_t i = 0; i < HF_N; ++i)
        if ((int)(hf_position(&src) % 100) < pct) trial->probe[i] *= -1;
      s = datamunge_algorithms_hopfield_hamming(trial->probe, HF_N, e.memories[0], HF_N, &trial->initial_distance);
      if (s == DATAMUNGE_OK)
        s = datamunge_algorithms_hopfield_recall_run(rows, row_sizes, HF_N, trial->probe, HF_N, 100, trial->recall_seed,
                                                     defaults, &trial->recall);
      if (s != DATAMUNGE_OK) break;
      ++e.trial_count; /* owns trial->recall from here */
      s = datamunge_algorithms_hopfield_hamming(trial->recall.state, trial->recall.n, e.memories[0], HF_N,
                                                &trial->final_distance);
      if (s != DATAMUNGE_OK) break;
      initial_sum += (double)trial->initial_distance;
      correct += (double)(100 - trial->final_distance) / 100.;
      summary->exact_recoveries += trial->final_distance == 0;
      summary->no_change_stops += trial->recall.stop == DATAMUNGE_ALGORITHMS_HOPFIELD_NO_CHANGE;
    }
    summary->mean_initial_distance = initial_sum / (double)trials_per_level;
    summary->bit_agreement = correct / (double)trials_per_level;
    summary->exact_recovery_fraction = (double)summary->exact_recoveries / (double)trials_per_level;
  }
  if (s != DATAMUNGE_OK) {
    datamunge_algorithms_HopfieldExperiment_free(&e);
    return s;
  }
  *out = e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_hopfield_states_plot(datamunge_plot_PlotBuilder* p, const int* const* states,
                                                          const size_t* state_sizes, size_t count, datamunge_text title,
                                                          size_t max_cells) {
  const size_t nr = count, nc = nr ? state_sizes[0] : 0;
  for (size_t i = 0; i < nr; ++i) {
    if (state_sizes[i] != nc) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield state view row lengths");
    DATAMUNGE_TRY(datamunge_algorithms_hopfield_signs(states[i], nc));
  }
  if (nr < 2 || nc < 2) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Hopfield state view needs at least2x2");
  if (nc > SIZE_MAX / nr) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield state view count overflow");
  if (max_cells && nr * nc > max_cells) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Hopfield state view complete cap");
  double* buf = (double*)datamunge_alloc((nc + nr + nc * nr) * sizeof(double));
  datamunge_cvec_f64* z = (datamunge_cvec_f64*)datamunge_alloc(nc * sizeof(datamunge_cvec_f64));
  if (!buf || !z) {
    datamunge_free(buf);
    datamunge_free(z);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "Hopfield state view");
  }
  double *x = buf, *y = buf + nc, *cells = y + nr;
  for (size_t j = 0; j < nc; ++j) x[j] = (double)j;
  for (size_t i = 0; i < nr; ++i) y[i] = (double)i;
  for (size_t j = 0; j < nc; ++j) z[j] = datamunge_cvec_f64_of(cells + j * nr, nr);
  for (size_t i = 0; i < nr; ++i)
    for (size_t j = 0; j < nc; ++j) cells[j * nr + (nr - 1 - i)] = states[i][j];
  const datamunge_plot_RGB palette[2] = {{51, 65, 85, 1.0}, {37, 99, 235, 1.0}};
  const datamunge_status s = datamunge_plot_image(p, x, nc, y, nr, z, nc, palette, 2, -1, 1);
  datamunge_free(buf);
  datamunge_free(z);
  DATAMUNGE_TRY(s);
  DATAMUNGE_TRY(datamunge_plot_set_text(p, DATAMUNGE_PLOT_TITLE, title));
  datamunge_plot_settings(p)->hide_axes = true;
  return DATAMUNGE_OK;
}
