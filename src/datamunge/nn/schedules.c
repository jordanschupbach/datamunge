/** @file schedules.c
 *  @brief Validation and arithmetic for learning-rate schedules. */
#include <datamunge/nn/schedules.h>
#include <math.h>
#include <stdbool.h>

/** @brief Check the common step, rate and output constraints. */
static datamunge_status validate(int64_t step, double rate, const double* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "schedule needs an output");
  if (step < 0 || !isfinite(rate) || rate < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "schedule needs a nonnegative step and finite nonnegative rate");
  return DATAMUNGE_OK;
}

/** @brief Check a finite multiplier that can only preserve or reduce the rate. */
static bool decay_factor(double factor) {
  return isfinite(factor) && factor > 0 && factor <= 1;
}

/** @brief Half-cosine on validated inputs, with phase clamped at one. */
static double cosine_rate(double initial, double final_rate, int64_t duration, int64_t step) {
  const double phase = (double)(step < duration ? step : duration) / (double)duration;
  return final_rate + (initial - final_rate) * (1 + cos(acos(-1.0) * phase)) / 2;
}

/** @brief Linear ramp on validated inputs, with an immediate peak for zero duration. */
static double warmup_rate(double peak, int64_t duration, int64_t step) {
  return duration ? peak * (double)(step < duration ? step : duration) / (double)duration : peak;
}

datamunge_status datamunge_nn_schedule_step_decay(
    double  initial,
    double  factor,
    int64_t interval,
    int64_t step,
    double* out) {
  DATAMUNGE_TRY(validate(step, initial, out));
  if (!decay_factor(factor) || interval <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "step decay needs factor in (0,1] and positive interval");
  *out = initial * pow(factor, (double)(step / interval));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_schedule_exponential(
    double  initial,
    double  factor,
    int64_t interval,
    int64_t step,
    double* out) {
  DATAMUNGE_TRY(validate(step, initial, out));
  if (!decay_factor(factor) || interval <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "exponential decay needs factor in (0,1] and positive interval");
  *out = initial * pow(factor, (double)step / (double)interval);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_schedule_cosine(
    double  initial,
    double  final_rate,
    int64_t duration,
    int64_t step,
    double* out) {
  DATAMUNGE_TRY(validate(step, initial, out));
  DATAMUNGE_TRY(validate(step, final_rate, out));
  if (duration <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cosine duration must be positive");
  *out = cosine_rate(initial, final_rate, duration, step);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_schedule_warmup(double peak, int64_t duration, int64_t step, double* out) {
  DATAMUNGE_TRY(validate(step, peak, out));
  if (duration < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "warmup duration must be nonnegative");
  *out = warmup_rate(peak, duration, step);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_schedule_warmup_cosine(
    double  peak,
    double  final_rate,
    int64_t warmup_steps,
    int64_t duration,
    int64_t step,
    double* out) {
  DATAMUNGE_TRY(validate(step, peak, out));
  DATAMUNGE_TRY(validate(step, final_rate, out));
  if (warmup_steps < 0 || warmup_steps >= duration)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "warmup must be shorter than total duration");
  *out = step < warmup_steps
             ? warmup_rate(peak, warmup_steps, step)
             : cosine_rate(peak, final_rate, duration - warmup_steps, step - warmup_steps);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_schedule_one_cycle(
    double  initial,
    double  peak,
    double  final_rate,
    int64_t rise,
    int64_t duration,
    int64_t step,
    double* out) {
  DATAMUNGE_TRY(validate(step, initial, out));
  DATAMUNGE_TRY(validate(step, peak, out));
  DATAMUNGE_TRY(validate(step, final_rate, out));
  if (rise <= 0 || rise >= duration || peak < initial || peak < final_rate)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "one-cycle needs a peak and two positive phases");
  *out = step < rise ? cosine_rate(initial, peak, rise, step)
                     : cosine_rate(peak, final_rate, duration - rise, step - rise);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_schedule_cyclical(
    double  floor_rate,
    double  peak,
    int64_t half_period,
    int64_t step,
    double  amplitude_decay,
    double* out) {
  DATAMUNGE_TRY(validate(step, floor_rate, out));
  DATAMUNGE_TRY(validate(step, peak, out));
  if (peak < floor_rate || half_period <= 0 || half_period > INT64_MAX / 2 ||
      !decay_factor(amplitude_decay))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "invalid cyclical schedule range, period or amplitude decay");
  const int64_t period = 2 * half_period;
  const double  phase  = (double)(step % period) / (double)half_period;
  *out                 = floor_rate + (peak - floor_rate) * (1 - fabs(phase - 1)) *
                          pow(amplitude_decay, (double)(step / period));
  return DATAMUNGE_OK;
}
