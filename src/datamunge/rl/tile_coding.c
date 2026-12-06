/** @file tile_coding.c
 *  @brief Check tile geometry and encode source Float32 offsets and Int32 coordinates. */
#include <datamunge/rl/tile_coding.h>

datamunge_status datamunge_rl_TileCoder_init(
    datamunge_rl_TileCoder* out,
    int32_t                 tilings,
    int32_t                 size,
    int32_t                 actions,
    float                   lo0,
    float                   hi0,
    float                   lo1,
    float                   hi1) {
  if (!out || !datamunge_rl_tile_geometry_valid(tilings, size, actions, lo0, hi0, lo1, hi1))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_TILE_GEOMETRY_ERROR);
  *out = (datamunge_rl_TileCoder){tilings, size, actions, {lo0, lo1}, {hi0, hi1}};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_rl_TileCoder_active(
    const datamunge_rl_TileCoder* coder,
    float                         s0,
    float                         s1,
    int32_t                       action,
    datamunge_vec_i64             indices) {
  if (!coder || !indices.data || indices.size != (size_t)coder->tilings ||
      !datamunge_rl_tile_state_valid(coder, s0, s1, action))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_TILE_STATE_ERROR);
  if (!datamunge_rl_tile_encode(coder, s0, s1, action, indices))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RL_TILE_COORDINATE_ERROR);
  return DATAMUNGE_OK;
}
