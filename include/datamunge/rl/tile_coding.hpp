#pragma once
/// @file tile_coding.hpp
/// @brief Exact source two-dimensional offset tile features, without learned weights.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include <datamunge/base/bridge.hpp>
#include <datamunge/rl/tile_coding.h>
namespace datamunge::rl::foundations {

/// @brief Encode two-dimensional state/action pairs using source offset tile grids.
///
/// The object owns only geometry; no weights, RNG, optimizer or training state. Each action has
/// a disjoint block, and every encoding returns exactly one tile per tiling. Offsets
/// are(1,3)*t/tilings, with source Float32 arithmetic, truncation toward zero, then clamping of
/// integer tile coordinates.
///
/// @par Example
/// @code
/// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
/// f::TileCoder coder(8,8,3,-1.2f,.6f,-.07f,.07f);auto ids=coder.Active(-.5f,0.f,1);
/// @endcode
/// @par References
/// - Sutton and Barto (2018), Reinforcement Learning, second edition,
/// http://incompleteideas.net/book/the-book-2nd.html .
/// @see TileCoder::Active()
class TileCoder {
 public:
  /// @brief Construct checked source two-dimensional tile geometry.
  ///
  /// @param tilings Grid count in1..1024.
  /// @param size Tiles per axis in1..1024.
  /// @param actions Action count in1..4096; total feature count must fit positive Int32.
  /// @param lo0 Finite first-coordinate lower endpoint.
  /// @param hi0 Strictly greater finite upper endpoint; difference must be finite.
  /// @param lo1 Finite second-coordinate lower endpoint.
  /// @param hi1 Strictly greater finite upper endpoint; difference must be finite.
  /// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
  /// invalid.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// f::TileCoder coder(8,8,3,-1.2f,.6f,-.07f,.07f);
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see num_features()
  TileCoder(int tilings, int size, int actions, float lo0, float hi0, float lo1, float hi1)
      : geometry_{tilings, size, actions, {lo0, lo1}, {hi0, hi1}} {
    if (!datamunge_rl_tile_geometry_valid(tilings, size, actions, lo0, hi0, lo1, hi1))
      throw std::invalid_argument(DATAMUNGE_RL_TILE_GEOMETRY_ERROR);
  }

  /// @brief Return the total number of disjoint action/tile features.
  ///
  /// @return Positive Int32 tilings*size*size*actions.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// f::TileCoder coder(8,8,3,-1.2f,.6f,-.07f,.07f);auto count=coder.num_features();
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Active()
  int num_features() const { return datamunge_rl_TileCoder_num_features(&geometry_); }

  /// @brief Return the number of active features per encoded state/action.
  ///
  /// @return Positive offset-grid count.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// f::TileCoder coder(8,8,3,-1.2f,.6f,-.07f,.07f);auto count=coder.tilings();
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see Active()
  int tilings() const { return geometry_.tilings; }

  /// @brief Return owning native indices for one state/action encoding.
  ///
  /// Coordinates whose scaled values cannot safely convert to Int32 are rejected. The encoder is
  /// not differentiable in state; gradients of gathered model weights remain ordinary native tensor
  /// paths.
  ///
  /// @param s0 Finite first coordinate; finite outside-box values follow source post-offset integer
  /// clamping.
  /// @param s1 Finite second coordinate, with the same rule.
  /// @param action Action index in0..actions-1.
  /// @return Owning Int64 vector of tilings distinct indices in0..num_features()-1.
  /// @throws std::invalid_argument Nonfinite values, incompatible geometry or explicit bounds are
  /// invalid.
  /// @par Example
  /// @code
  /// namespace n=dm::nn;namespace f=dm::rl::foundations;namespace e=dm::rl::environments;
  /// f::TileCoder coder(8,8,3,-1.2f,.6f,-.07f,.07f);auto ids=coder.Active(-.5f,0.f,2);
  /// @endcode
  /// @par References
  /// - Sutton and Barto (2018), Reinforcement Learning, second edition,
  /// http://incompleteideas.net/book/the-book-2nd.html .
  /// @see nn::gather()
  std::vector<int64_t> Active(float s0, float s1, int action) const {
    if (!datamunge_rl_tile_state_valid(&geometry_, s0, s1, action))
      throw std::invalid_argument(DATAMUNGE_RL_TILE_STATE_ERROR);
    std::vector<int64_t> indices(geometry_.tilings);
    if (!datamunge_rl_tile_encode(&geometry_, s0, s1, action, base::view(indices)))
      throw std::invalid_argument(DATAMUNGE_RL_TILE_COORDINATE_ERROR);
    return indices;
  }

 private:
  datamunge_rl_TileCoder geometry_; ///< Checked native geometry.

};

} // namespace datamunge::rl::foundations
