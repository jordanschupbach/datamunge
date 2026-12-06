/** @file map_elites.h
 *  @brief A regular two-dimensional MAP-Elites behavior archive. */
#ifndef DATAMUNGE_RL_MAP_ELITES_H
#define DATAMUNGE_RL_MAP_ELITES_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Shared diagnostic for invalid geometry or capacity. */
#define DATAMUNGE_RL_MAP_ELITES_GEOMETRY_ERROR "MapElites: expected positive bin counts and widths"
/** @brief Shared diagnostic for invalid descriptors or scores. */
#define DATAMUNGE_RL_MAP_ELITES_CANDIDATE_ERROR "MapElites: invalid descriptor or score"
/** @brief Shared diagnostic for ID exhaustion. */
#define DATAMUNGE_RL_MAP_ELITES_CAPACITY_ERROR "MapElites: exhausted candidate IDs"

/** @brief Test finite geometry and candidate inputs in C and C++. */
static inline bool datamunge_rl_map_elites_finite(double value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Validate grid geometry within the payload container's cell capacity. */
static inline bool datamunge_rl_map_elites_geometry_valid(
    const size_t bins[2],
    const double widths[2],
    size_t       max_cells) {
  return bins[0] && bins[1] && bins[0] <= max_cells / bins[1] && widths[0] > 0 &&
         datamunge_rl_map_elites_finite(widths[0]) && widths[1] > 0 &&
         datamunge_rl_map_elites_finite(widths[1]);
}

/** @brief Identify the cell for a valid candidate without consuming an ID. */
static inline datamunge_status datamunge_rl_map_elites_cell(
    const size_t bins[2],
    const double widths[2],
    size_t       next_id,
    const double behavior[2],
    double       score,
    size_t*      cell) {
  if (!(behavior[0] >= 0 && datamunge_rl_map_elites_finite(behavior[0]) && behavior[1] >= 0 &&
        datamunge_rl_map_elites_finite(behavior[1]) && datamunge_rl_map_elites_finite(score)))
    return DATAMUNGE_INVALID_ARGUMENT;
  if (next_id == SIZE_MAX)
    return DATAMUNGE_OVERFLOW;
  size_t coordinates[2];
  for (size_t axis = 0; axis < 2; ++axis) {
    const double index = behavior[axis] / widths[axis];
    coordinates[axis]  = index >= (double)(bins[axis] - 1) ? bins[axis] - 1 : (size_t)index;
  }
  *cell = coordinates[0] * bins[1] + coordinates[1];
  return DATAMUNGE_OK;
}

/** @brief Prefer a strictly higher score, preserving the earliest arrival on ties. */
static inline bool datamunge_rl_map_elites_replaces(bool occupied, double incumbent, double score) {
  return !occupied || incumbent < score;
}

/** @brief Record one checked arrival, including a rejected candidate. */
static inline size_t datamunge_rl_map_elites_advance(size_t* next_id) {
  return (*next_id)++;
}

/** @brief Opaque native archive owning each accepted parameter vector. */
typedef struct datamunge_rl_MapElites datamunge_rl_MapElites;

/** @brief Borrowed information for one elite. */
typedef struct datamunge_rl_MapElitesElite {
  datamunge_cvec_f64 parameters; /**< Read-only parameter vector. */
  double             score;      /**< Score to maximize. */
  size_t             id;         /**< Zero-based arrival ID. */
  bool               occupied;   /**< Whether the cell contains an elite. */
} datamunge_rl_MapElitesElite;

/** @brief Create a native archive for a regular grid.
 *  @param bins Positive bin counts for the two axes.
 *  @param widths Finite positive widths for the two axes.
 *  @param out Receives the owned archive on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const size_t bins[] = {8, 8};
 *  const double widths[] = {.25, .15};
 *  datamunge_rl_MapElites* archive = NULL;
 *  datamunge_rl_MapElites_create(bins, widths, &archive);
 *  datamunge_rl_MapElites_free(archive);
 *  @endcode
 *  @par References
 *  Mouret and Clune (2015), Illuminating search spaces by mapping elites.
 *  https://arxiv.org/abs/1504.04909
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_MapElites_create(
    const size_t             bins[2],
    const double             widths[2],
    datamunge_rl_MapElites** out);

/** @brief Release an archive and its owned parameter vectors.
 *  @param archive Owned archive, or NULL.
 *  @par Example
 *  See datamunge_rl_MapElites_create().
 */
DATAMUNGE_C_API void datamunge_rl_MapElites_free(datamunge_rl_MapElites* archive);

/** @brief Copy an archive's geometry, order and all currently retained parameters.
 *  @param source Borrowed archive to copy.
 *  @param out Receives an independent owned archive.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_MapElites* copy = NULL;
 *  datamunge_rl_MapElites_copy(archive, &copy);
 *  datamunge_rl_MapElites_free(copy);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_rl_MapElites_copy(const datamunge_rl_MapElites* source, datamunge_rl_MapElites** out);

/** @brief Consider one candidate in the cell determined by its two descriptors.
 *  @param archive Archive to update.
 *  @param behavior Two finite nonnegative descriptors. The final bin clamps large values.
 *  @param score Finite score to maximize. Earlier arrivals win ties.
 *  @param parameters Borrowed values copied only for an accepted candidate.
 *  @param cell Receives the row-major cell index.
 *  @param replaced Receives whether the candidate became its cell's elite.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_OVERFLOW or DATAMUNGE_NO_MEMORY.
 *          Failed insertions leave archive and arrival order intact.
 *  @par Example
 *  @code{.c}
 *  const double behavior[] = {.5, .15}, parameters[] = {0, 1};
 *  size_t cell;
 *  bool replaced;
 *  datamunge_rl_MapElites_insert(archive, behavior, -2, datamunge_cvec_f64_of(parameters, 2),
 *                                &cell, &replaced);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_MapElites_insert(
    datamunge_rl_MapElites* archive,
    const double            behavior[2],
    double                  score,
    datamunge_cvec_f64      parameters,
    size_t*                 cell,
    bool*                   replaced);

/** @brief Read one row-major archive cell.
 *  @param archive Borrowed archive.
 *  @param cell Cell index.
 *  @param out Receives the elite, or an unoccupied record. Any parameter view remains valid
 *             until the elite is replaced or the archive is freed.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_OUT_OF_RANGE.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_MapElitesElite elite;
 *  datamunge_rl_MapElites_get(archive, 17, &elite);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_MapElites_get(
    const datamunge_rl_MapElites* archive,
    size_t                        cell,
    datamunge_rl_MapElitesElite*  out);

DATAMUNGE_C_END
#endif
