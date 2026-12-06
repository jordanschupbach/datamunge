/// @file schedules.cpp
/// @brief C++ learning-rate schedule wrappers with exception translation.

#include <datamunge/nn/schedules.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/schedules.hpp>

namespace datamunge::nn::schedule {

double step_decay(double initial, double factor, std::int64_t interval, std::int64_t step) {
  double rate;
  base::check(datamunge_nn_schedule_step_decay(initial, factor, interval, step, &rate));
  return rate;
}

double exponential(double initial, double factor, std::int64_t interval, std::int64_t step) {
  double rate;
  base::check(datamunge_nn_schedule_exponential(initial, factor, interval, step, &rate));
  return rate;
}

double cosine(double initial, double final_rate, std::int64_t duration, std::int64_t step) {
  double rate;
  base::check(datamunge_nn_schedule_cosine(initial, final_rate, duration, step, &rate));
  return rate;
}

double warmup(double peak, std::int64_t duration, std::int64_t step) {
  double rate;
  base::check(datamunge_nn_schedule_warmup(peak, duration, step, &rate));
  return rate;
}

double warmup_cosine(
    double       peak,
    double       final_rate,
    std::int64_t warmup_steps,
    std::int64_t duration,
    std::int64_t step) {
  double rate;
  base::check(
      datamunge_nn_schedule_warmup_cosine(peak, final_rate, warmup_steps, duration, step, &rate));
  return rate;
}

double one_cycle(
    double       initial,
    double       peak,
    double       final_rate,
    std::int64_t rise,
    std::int64_t duration,
    std::int64_t step) {
  double rate;
  base::check(
      datamunge_nn_schedule_one_cycle(initial, peak, final_rate, rise, duration, step, &rate));
  return rate;
}

double cyclical(
    double       floor_rate,
    double       peak,
    std::int64_t half_period,
    std::int64_t step,
    double       amplitude_decay) {
  double rate;
  base::check(
      datamunge_nn_schedule_cyclical(floor_rate, peak, half_period, step, amplitude_decay, &rate));
  return rate;
}

} // namespace datamunge::nn::schedule
