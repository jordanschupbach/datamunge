/// @file clock.cpp
/// @brief Fixed-step accumulation: thin wrapper over the C API in datamunge/game/clock.h.
#include <datamunge/base/bridge.hpp>
#include <datamunge/game/clock.h>
#include <datamunge/game/clock.hpp>
namespace datamunge::game {
FixedClock::FixedClock(double step, std::size_t max_steps)
    : step_(step), max_steps_(max_steps) {
  datamunge_game_FixedClock clock;
  base::check(datamunge_game_FixedClock_init(&clock, step, max_steps));
}
TickBatch FixedClock::advance(double elapsed) {
  datamunge_game_FixedClock clock{step_, max_steps_, remainder_};
  datamunge_game_TickBatch batch;
  base::check(datamunge_game_FixedClock_advance(&clock, elapsed, &batch));
  remainder_ = clock.remainder;
  return {batch.steps, batch.alpha, batch.dropped_seconds};
}
}  // namespace datamunge::game
