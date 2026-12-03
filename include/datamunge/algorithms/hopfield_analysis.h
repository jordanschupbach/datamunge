/** @file hopfield_analysis.h
 *  @brief The seeded 100-neuron, three-memory Hopfield noise study and a sign-state image plot
 *         written into a plot builder.
 *
 *  C++: datamunge/algorithms/hopfield_analysis.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_HOPFIELD_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_HOPFIELD_ANALYSIS_H

#include <datamunge/algorithms/hopfield_network.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Neurons per state in the study. */
#define DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS 100
/** @brief Noise levels (0, 5, ..., 50 percent). */
#define DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_LEVELS 11

/** @brief One noisy recall of memory 0. */
typedef struct datamunge_algorithms_HopfieldNoiseTrial {
  int noise_percent;                           /**< Per-position flip threshold (0..50). */
  uint64_t recall_seed;                        /**< Recall shuffle seed (repeat index + 1). */
  int probe[DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS]; /**< Corrupted memory 0. */
  datamunge_algorithms_HopfieldRecallRun recall; /**< The recall (owns its state). */
  size_t initial_distance;                     /**< Hamming distance to memory 0 before recall. */
  size_t final_distance;                       /**< Hamming distance to memory 0 after recall. */
} datamunge_algorithms_HopfieldNoiseTrial;

/** @brief Aggregates of one noise level. */
typedef struct datamunge_algorithms_HopfieldNoiseSummary {
  int noise_percent;              /**< Noise level. */
  size_t trials;                  /**< Recalls at this level. */
  size_t exact_recoveries;        /**< Recalls ending exactly at memory 0. */
  size_t no_change_stops;         /**< Recalls ending with an unchanged sweep. */
  double mean_initial_distance;   /**< Mean initial distance. */
  double bit_agreement;           /**< Mean (100 - final_distance) / 100, accumulated in order. */
  double exact_recovery_fraction; /**< exact_recoveries / trials. */
} datamunge_algorithms_HopfieldNoiseSummary;

/** @brief The whole study. Release with datamunge_algorithms_HopfieldExperiment_free(). */
typedef struct datamunge_algorithms_HopfieldExperiment {
  int memories[3][DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS];      /**< Bernoulli(0.5) bipolar memories. */
  double* weights;                                                  /**< 100 x 100 Hebbian weights, row-major. */
  size_t n;                                                         /**< Neuron count (100). */
  int random_states[3][DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS]; /**< Comparison states drawn next. */
  int probe[DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_NEURONS];           /**< Memory 0 after ten random toggles. */
  datamunge_algorithms_HopfieldRecallTrace probe_trace;             /**< Seed-1, 100-sweep recall of the probe. */
  datamunge_algorithms_HopfieldNoiseTrial* trials;                  /**< Trials in level-then-repeat order. */
  size_t trial_count;                                               /**< 11 * trials_per_level. */
  datamunge_algorithms_HopfieldNoiseSummary summaries[DATAMUNGE_ALGORITHMS_HOPFIELD_STUDY_LEVELS]; /**< Per level. */
} datamunge_algorithms_HopfieldExperiment;

/** @brief Releases everything @p e owns (NULL is ignored) and zeroes it. */
DATAMUNGE_C_API void datamunge_algorithms_HopfieldExperiment_free(datamunge_algorithms_HopfieldExperiment* e);

/** @brief Runs the study: an MT19937-64 seeded with @p data_seed draws the memories and comparison
 *         states (datamunge_random_bernoulli(0.5)) and the probe toggles and per-position noise
 *         (datamunge_random_uniform_u64(0, 99)); training and recall use the C++ default caps
 *         (10000, 1000000, 1000000).
 *  @param trials_per_level Positive repeats per noise level.
 *  @param data_seed Data engine seed.
 *  @param max_trials Cap on 11 * trials_per_level; 0 disables it.
 *  @param max_storage Largest trial count the caller can store; 0 for none.
 *  @param out Receives the study (zeroed first).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Hopfield study requires positive
 *          repeats"); DATAMUNGE_LENGTH_ERROR ("Hopfield study count overflow", "Hopfield study
 *          complete trial cap"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_original_experiment(
    size_t trials_per_level, uint64_t data_seed, size_t max_trials, size_t max_storage,
    datamunge_algorithms_HopfieldExperiment* out);

/** @brief Draws sign states as an image (two colours over [-1, 1], first state at the top),
 *         axes hidden.
 *  @param p Builder (normally an empty plot).
 *  @param states Row pointers.  @param state_sizes Their lengths.  @param count Number of states.
 *  @param title Plot title.  @param max_cells Cap on count * length; 0 disables it.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Hopfield state view row lengths", sign
 *          errors of datamunge_algorithms_hopfield_signs(), "Hopfield state view needs at
 *          least2x2"); DATAMUNGE_LENGTH_ERROR ("Hopfield state view count overflow", "Hopfield
 *          state view complete cap"); DATAMUNGE_NO_MEMORY; or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_hopfield_states_plot(datamunge_plot_PlotBuilder* p,
                                                                          const int* const* states,
                                                                          const size_t* state_sizes, size_t count,
                                                                          datamunge_text title, size_t max_cells);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_HOPFIELD_ANALYSIS_H */
