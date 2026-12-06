/** @file tile_coding.h
 *  @brief Native two-dimensional offset tile features. */
#ifndef DATAMUNGE_RL_TILE_CODING_H
#define DATAMUNGE_RL_TILE_CODING_H

#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <math.h>
#include <stdbool.h>
#ifdef __cplusplus
#include <cmath>
#endif

DATAMUNGE_C_BEGIN

/** @brief Checked tile geometry with one disjoint feature block per action. */
typedef struct datamunge_rl_TileCoder {
  int32_t tilings; /**< Number of offset grids. */
  int32_t size;    /**< Tiles per axis. */
  int32_t actions; /**< Number of action blocks. */
  float   lo[2];   /**< Lower bounds for the two axes. */
  float   hi[2];   /**< Upper bounds for the two axes. */
} datamunge_rl_TileCoder;

/** @brief Initialize a value-type tile coder.
 *  @param out Receives checked geometry on success.
 *  @param tilings Number of grids in [1,1024].
 *  @param size Tiles per axis in [1,1024].
 *  @param actions Number of actions in [1,4096]; the total number of features fits Int32.
 *  @param lo0 Finite lower endpoint for the first coordinate.
 *  @param hi0 Finite upper endpoint with finite positive range for the first coordinate.
 *  @param lo1 Finite lower endpoint for the second coordinate.
 *  @param hi1 Finite upper endpoint with finite positive range for the second coordinate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid geometry.
 *  @par Example
 *  @code{.c}
 *  datamunge_rl_TileCoder coder;
 *  datamunge_rl_TileCoder_init(&coder, 8, 8, 3, -1.2f, .6f, -.07f, .07f);
 *  @endcode
 *  @par References
 *  Sutton and Barto (2018), Reinforcement Learning, second edition.
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_TileCoder_init(
    datamunge_rl_TileCoder* out,
    int32_t                 tilings,
    int32_t                 size,
    int32_t                 actions,
    float                   lo0,
    float                   hi0,
    float                   lo1,
    float                   hi1);

/** @brief Count the features in checked geometry.
 *  @param coder An initialized coder.
 *  @return Positive tilings * size * size * actions.
 *  @par Example
 *  @code{.c}
 *  int32_t features = datamunge_rl_TileCoder_num_features(&coder);
 *  @endcode
 */
DATAMUNGE_C_INLINE int32_t
datamunge_rl_TileCoder_num_features(const datamunge_rl_TileCoder* coder) {
  return coder->tilings * coder->size * coder->size * coder->actions;
}

/** @brief Encode one state and action with one Int64 index per tiling.
 *  @param coder Initialized geometry.
 *  @param s0 Finite first coordinate. Outside-box coordinates are clamped after offset and
 * truncation.
 *  @param s1 Finite second coordinate with the same rule.
 *  @param action Action index in [0,actions).
 *  @param indices Writable output view with one element per tiling.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid inputs or scaled coordinates.
 *  @par Example
 *  @code{.c}
 *  int64_t indices[8];
 *  datamunge_rl_TileCoder_active(&coder, -.5f, 0, 1, datamunge_vec_i64_of(indices, 8));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_rl_TileCoder_active(
    const datamunge_rl_TileCoder* coder,
    float                         s0,
    float                         s1,
    int32_t                       action,
    datamunge_vec_i64             indices);

/** @brief Diagnostic for invalid tile geometry. */
#define DATAMUNGE_RL_TILE_GEOMETRY_ERROR "tile geometry and finite increasing bounds required"
/** @brief Diagnostic for an invalid tile state or action. */
#define DATAMUNGE_RL_TILE_STATE_ERROR "finite tile state and valid action required"
/** @brief Diagnostic for scaled coordinates outside the safe conversion range. */
#define DATAMUNGE_RL_TILE_COORDINATE_ERROR "tile coordinate exceeds integer range"

/** @brief Check whether the state or a geometry intermediate is finite. */
static inline bool datamunge_rl_tile_finite(float value) {
#ifdef __cplusplus
  return std::isfinite(value);
#else
  return isfinite(value);
#endif
}

/** @brief Validate the geometry before publishing it into caller-owned storage. */
static inline bool datamunge_rl_tile_geometry_valid(
    int32_t tilings,
    int32_t size,
    int32_t actions,
    float   lo0,
    float   hi0,
    float   lo1,
    float   hi1) {
  return !(
      tilings < 1 || size < 1 || actions < 1 || tilings > 1024 || size > 1024 || actions > 4096 ||
      (int64_t)tilings * size * size * actions > INT32_MAX || !datamunge_rl_tile_finite(lo0) ||
      !datamunge_rl_tile_finite(hi0) || !datamunge_rl_tile_finite(lo1) ||
      !datamunge_rl_tile_finite(hi1) || hi0 <= lo0 || hi1 <= lo1 ||
      !datamunge_rl_tile_finite(hi0 - lo0) || !datamunge_rl_tile_finite(hi1 - lo1));
}

/** @brief Check the caller's state and action before evaluating the scale or allocating output. */
static inline bool datamunge_rl_tile_state_valid(
    const datamunge_rl_TileCoder* coder,
    float                         s0,
    float                         s1,
    int32_t                       action) {
  return datamunge_rl_tile_finite(s0) && datamunge_rl_tile_finite(s1) && action >= 0 &&
         action < coder->actions;
}

/** @brief Truncate and clamp a validated scaled coordinate. */
static inline int32_t datamunge_rl_tile_coordinate(float coordinate, int32_t size) {
  const int32_t tile        = (int32_t)coordinate;
  const int32_t nonnegative = tile < 0 ? 0 : tile;
  const int32_t last        = size - 1;
  return nonnegative < last ? nonnegative : last;
}

/** @brief Compute the C tile indices after validating geometry, state and output layout. */
static inline bool datamunge_rl_tile_encode(
    const datamunge_rl_TileCoder* coder,
    float                         s0,
    float                         s1,
    int32_t                       action,
    datamunge_vec_i64             indices) {
  const float    u0        = (s0 - coder->lo[0]) / (coder->hi[0] - coder->lo[0]) * coder->size;
  const float    u1        = (s1 - coder->lo[1]) / (coder->hi[1] - coder->lo[1]) * coder->size;
  const double   lower     = (double)INT32_MIN + 4;
  const double   upper     = (double)INT32_MAX - 4;
  /* Check both axes together so their independent divisions can overlap. */
  const unsigned in_range0 = (double)u0 >= lower && (double)u0 <= upper;
  const unsigned in_range1 = (double)u1 >= lower && (double)u1 <= upper;
  if (!(in_range0 & in_range1))
    return false;

  for (int32_t t = 0; t < coder->tilings; ++t) {
    const int32_t c0 = datamunge_rl_tile_coordinate(u0 + 1.f * t / coder->tilings, coder->size);
    const int32_t c1 = datamunge_rl_tile_coordinate(u1 + 3.f * t / coder->tilings, coder->size);
    *datamunge_vec_i64_at(indices, (size_t)t) =
        ((action * coder->tilings + t) * coder->size + c0) * coder->size + c1;
  }
  return true;
}

DATAMUNGE_C_END
#endif
