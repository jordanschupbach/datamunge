/** @file clock.c
 *  @brief Validated fixed-step accumulation with bounded catch-up. */
#include <datamunge/game/clock.h>

#include <math.h>

datamunge_status datamunge_game_FixedClock_init(datamunge_game_FixedClock* clock, double step, size_t max_steps) {
  if (!isfinite(step) || step < 1e-6 || step > 1 || !max_steps || max_steps > 10000)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid fixed clock configuration");
  clock->step = step;
  clock->max_steps = max_steps;
  clock->remainder = 0;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_game_FixedClock_advance(datamunge_game_FixedClock* clock, double elapsed,
                                                   datamunge_game_TickBatch* out) {
  if (!isfinite(elapsed) || elapsed < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "elapsed seconds must be finite and nonnegative");
  const double step = clock->step;
  const size_t max_steps = clock->max_steps;
  const double cap = step * (double)max_steps;
  const double accepted = cap < elapsed ? cap : elapsed;
  const double total = clock->remainder + accepted;
  const size_t whole = (size_t)(total / step);
  size_t count = whole < max_steps ? whole : max_steps;
  double remainder = total - (double)count * step;
  if (remainder >= step) {
    if (count < max_steps) {
      ++count;
      remainder -= step;
    } else
      remainder = nextafter(step, 0.);
  }
  clock->remainder = remainder;
  out->steps = count;
  out->alpha = remainder / step;
  out->dropped_seconds = elapsed - accepted;
  return DATAMUNGE_OK;
}

void datamunge_game_FixedClock_reset(datamunge_game_FixedClock* clock) { clock->remainder = 0; }
