/** @file quality_diversity_search.h
 *  @brief Quality-diversity search over type-erased candidate states: MAP-Elites (one elite per
 *         behavior cell) and novelty search (mean distance to nearest behavioral neighbors, with
 *         optional local competition ranked by NSGA-II).
 *
 *  States and behavior descriptors are opaque objects described by a datamunge_optim_QDType
 *  (size, alignment and optional copy / destroy callbacks; NULL callbacks mean plain bytes).
 *  Each object lives in its own library allocation and is never moved. The random stream is the caller's
 *  datamunge_random_Source, or MT19937-64 seeded with the options' seed when NULL; generate and
 *  mutate callbacks draw from the same source. Parent choice uses datamunge_random_uniform_u64()
 *  and archive admission datamunge_random_bernoulli(). Tie-free orderings use stable merge sorts.
 *
 *  C++: datamunge/optim/quality_diversity_search.hpp (map_elites_search, novelty_search) wraps
 *  this API.
 */
#ifndef DATAMUNGE_OPTIM_QUALITY_DIVERSITY_SEARCH_H
#define DATAMUNGE_OPTIM_QUALITY_DIVERSITY_SEARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/object_type.h>
#include <datamunge/random/random.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Type-erased object type (states or behavior descriptors): the shared
 *         datamunge_optim_ObjectType of object_type.h. */
typedef datamunge_optim_ObjectType datamunge_optim_QDType;

/** @brief MAP-Elites budget and cell count (C++ MapElitesOptions). */
typedef struct datamunge_optim_MapElitesOptions {
  size_t evaluations;     /**< Positive budget of scored candidates. Default 1000. */
  uint64_t seed;          /**< Seed of the default stream. Default 42. */
  size_t cells;           /**< Behavior cells, at least one. Default 64. */
  size_t initial_samples; /**< Positive count of initial generated states. Default 16. */
} datamunge_optim_MapElitesOptions;

/** @brief MAP-Elites callbacks. Construction callbacks construct nothing when they fail. */
typedef struct datamunge_optim_MapElitesCallbacks {
  /** @brief Constructs a new random state in raw storage @p state. */
  datamunge_status (*generate)(void* user, datamunge_random_Source* rng, void* state);
  /** @brief Mutates @p state in place. */
  datamunge_status (*mutate)(void* user, void* state, datamunge_random_Source* rng);
  /** @brief Writes the loss (lower is better) of @p state. */
  datamunge_status (*score)(void* user, const void* state, double* loss);
  /** @brief Writes the behavior cell of @p state. */
  datamunge_status (*cell)(void* user, const void* state, size_t* index);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_MapElitesCallbacks;

/** @brief MAP-Elites archive (C++ MapElitesResult); release with datamunge_optim_MapElitesResult_free(). */
typedef struct datamunge_optim_MapElitesResult {
  void** states;        /**< Elite per cell (NULL when empty). */
  double* losses;       /**< Elite losses (cells). */
  size_t* evaluation;   /**< Zero-based evaluation index of each elite (cells). */
  size_t cells;         /**< Number of cells. */
  size_t evaluations;   /**< Score calls made. */
  size_t best_cell;     /**< Cell of the overall incumbent. */
  datamunge_optim_QDType type; /**< The state type (used to destroy the elites). */
} datamunge_optim_MapElitesResult;

/** @brief Novelty-search controls (C++ NoveltyOptions). */
typedef struct datamunge_optim_NoveltyOptions {
  size_t evaluations;         /**< Positive call budget. Default 1000. */
  uint64_t seed;              /**< Seed of the default stream. Default 42. */
  size_t population;          /**< Surviving parents, at least two. Default 24. */
  size_t neighbors;           /**< Positive number of nearest references. Default 8. */
  size_t archive_capacity;    /**< Maximum archive entries; zero disables it. Default 256. */
  double archive_probability; /**< Admission probability per trial in [0, 1]. Default 0.1. */
  int local_competition;      /**< Nonzero: Pareto rank on novelty and local wins. Default 0. */
} datamunge_optim_NoveltyOptions;

/** @brief Novelty-search callbacks (generate, mutate and score as for MAP-Elites). */
typedef struct datamunge_optim_NoveltyCallbacks {
  datamunge_status (*generate)(void* user, datamunge_random_Source* rng, void* state); /**< New state. */
  datamunge_status (*mutate)(void* user, void* state, datamunge_random_Source* rng);   /**< In-place mutation. */
  datamunge_status (*score)(void* user, const void* state, double* loss);              /**< Loss. */
  /** @brief Constructs the behavior descriptor of @p state in raw storage @p behavior. */
  datamunge_status (*describe)(void* user, const void* state, void* behavior);
  /** @brief Writes the behavioral distance between two descriptors. */
  datamunge_status (*distance)(void* user, const void* a, const void* b, double* out);
  void* user; /**< Passed to the callbacks. */
} datamunge_optim_NoveltyCallbacks;

/** @brief Novelty-search outcome (C++ NoveltyResult); release with datamunge_optim_NoveltyResult_free(). */
typedef struct datamunge_optim_NoveltyResult {
  void* best;                  /**< Earliest lowest-loss state. */
  double loss;                 /**< Its loss. */
  size_t evaluations;          /**< Score calls made. */
  size_t archive_size;         /**< Retained archive records. */
  datamunge_optim_QDType type; /**< The state type (used to destroy best). */
} datamunge_optim_NoveltyResult;

/** @brief The documented defaults {1000, 42, 64, 16}. */
DATAMUNGE_C_API datamunge_optim_MapElitesOptions datamunge_optim_MapElitesOptions_default(void);
/** @brief The documented defaults {1000, 42, 24, 8, 256, 0.1, 0}. */
DATAMUNGE_C_API datamunge_optim_NoveltyOptions datamunge_optim_NoveltyOptions_default(void);

/** @brief Destroys and releases the elites and arrays of @p result, zeroing it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_MapElitesResult_free(datamunge_optim_MapElitesResult* result);
/** @brief Destroys and releases the best state of @p result, zeroing it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_optim_NoveltyResult_free(datamunge_optim_NoveltyResult* result);

/** @brief MAP-Elites: the first initial_samples candidates are generated, later ones are mutated
 *         copies of a uniformly chosen occupied cell's elite; a candidate replaces a cell's elite
 *         when the cell is empty or its loss is strictly lower.
 *  @param type State type.  @param callbacks Callbacks.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).
 *  @param out Receives the archive.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid MAP-Elites options", "MAP-Elites
 *          behavior cell is out of range"); DATAMUNGE_DOMAIN_ERROR ("MAP-Elites loss must be
 *          finite"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_map_elites_search(const datamunge_optim_QDType* type,
                                                                   const datamunge_optim_MapElitesCallbacks* callbacks,
                                                                   const datamunge_optim_MapElitesOptions* options,
                                                                   datamunge_random_Source* rng,
                                                                   datamunge_optim_MapElitesResult* out);

/** @brief Novelty search: a population of min(population, evaluations) generated states; each
 *         generation scores the population's novelty (and local competition), breeds as many
 *         children as the budget allows from binary tournaments, and keeps the preferred
 *         population after rescoring parents and children together.
 *  @param state_type State type.  @param behavior_type Behavior descriptor type.
 *  @param callbacks Callbacks.  @param options Controls.
 *  @param rng Random source, or NULL for MT19937-64(options->seed).
 *  @param out Receives the best state.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Invalid novelty search controls");
 *          DATAMUNGE_DOMAIN_ERROR ("Novelty search loss must be finite", "Invalid behavioral
 *          distance"); the errors of datamunge_optim_nsga2_rank(); a callback's status;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_optim_novelty_search(const datamunge_optim_QDType* state_type,
                                                                const datamunge_optim_QDType* behavior_type,
                                                                const datamunge_optim_NoveltyCallbacks* callbacks,
                                                                const datamunge_optim_NoveltyOptions* options,
                                                                datamunge_random_Source* rng,
                                                                datamunge_optim_NoveltyResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_QUALITY_DIVERSITY_SEARCH_H */
