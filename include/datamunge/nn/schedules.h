/** @file schedules.h
 *  @brief Learning-rate schedules indexed by a nonnegative training step. */
#ifndef DATAMUNGE_NN_SCHEDULES_H
#define DATAMUNGE_NN_SCHEDULES_H

#include <datamunge/base/status.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Multiply the learning rate by a factor at each full interval.
 *  @param initial Finite nonnegative starting rate.
 *  @param factor Multiplier in (0, 1].
 *  @param interval Positive number of steps between changes.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_step_decay(1.0, 0.5, 10, 20, &rate); // 0.25
 *  @endcode
 *  @see datamunge_nn_schedule_exponential() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_step_decay(
    double  initial,
    double  factor,
    int64_t interval,
    int64_t step,
    double* out);

/** @brief Decay continuously between interval boundaries.
 *  @param initial Finite nonnegative starting rate.
 *  @param factor Multiplier in (0, 1] per interval.
 *  @param interval Positive interval length in steps.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_exponential(1.0, 0.25, 10, 5, &rate); // 0.5
 *  @endcode
 *  @see datamunge_nn_schedule_step_decay() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_exponential(
    double  initial,
    double  factor,
    int64_t interval,
    int64_t step,
    double* out);

/** @brief Interpolate from an initial to a final rate using a half-cosine.
 *  @param initial Finite nonnegative starting rate.
 *  @param final_rate Finite nonnegative rate, held at and after the duration.
 *  @param duration Positive number of interpolation steps.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_cosine(1.0, 0.0, 10, 10, &rate); // 0.0
 *  @endcode
 *  @see datamunge_nn_schedule_warmup_cosine() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_cosine(
    double  initial,
    double  final_rate,
    int64_t duration,
    int64_t step,
    double* out);

/** @brief Increase the rate linearly from zero and hold the peak after the ramp.
 *  @param peak Finite nonnegative rate at the end of the ramp.
 *  @param duration Nonnegative number of ramp steps. Zero selects the peak at every step.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_warmup(1.0, 10, 5, &rate); // 0.5
 *  @endcode
 *  @see datamunge_nn_schedule_warmup_cosine() */
DATAMUNGE_C_API datamunge_status
datamunge_nn_schedule_warmup(double peak, int64_t duration, int64_t step, double* out);

/** @brief Ramp up linearly, then interpolate from peak to final using a half-cosine.
 *  @param peak Finite nonnegative rate at the end of warmup.
 *  @param final_rate Finite nonnegative rate, held at and after the total duration.
 *  @param warmup_steps Nonnegative number of ramp steps, smaller than duration.
 *  @param duration Total length of both phases in steps.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_warmup_cosine(1.0, 0.0, 10, 30, 10, &rate); // 1.0
 *  @endcode
 *  @see datamunge_nn_schedule_cosine(), datamunge_nn_schedule_warmup() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_warmup_cosine(
    double  peak,
    double  final_rate,
    int64_t warmup_steps,
    int64_t duration,
    int64_t step,
    double* out);

/** @brief Rise to a peak and fall to a final rate with two half-cosines.
 *  @param initial Finite nonnegative starting rate.
 *  @param peak Finite rate at least as large as the initial and final rates.
 *  @param final_rate Finite nonnegative rate, held at and after the total duration.
 *  @param rise Positive step at the peak, smaller than duration.
 *  @param duration Total length in steps.
 *  @param step Nonnegative training step.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_one_cycle(0.25, 1.0, 0.0, 10, 30, 10, &rate); // 1.0
 *  @endcode
 *  @see datamunge_nn_schedule_cosine() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_one_cycle(
    double  initial,
    double  peak,
    double  final_rate,
    int64_t rise,
    int64_t duration,
    int64_t step,
    double* out);

/** @brief Form repeated triangular cycles whose amplitude can shrink each cycle.
 *  @param floor_rate Finite nonnegative rate at cycle boundaries.
 *  @param peak Finite maximum in the first cycle, at least the floor rate.
 *  @param half_period Positive steps from the floor to the peak, at most INT64_MAX / 2.
 *  @param step Nonnegative training step.
 *  @param amplitude_decay Amplitude multiplier in (0, 1] per full cycle.
 *  @param out Caller storage for the rate.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  double rate;
 *  datamunge_nn_schedule_cyclical(0.0, 1.0, 10, 30, 0.5, &rate); // 0.5
 *  @endcode
 *  @see datamunge_nn_schedule_one_cycle() */
DATAMUNGE_C_API datamunge_status datamunge_nn_schedule_cyclical(
    double  floor_rate,
    double  peak,
    int64_t half_period,
    int64_t step,
    double  amplitude_decay,
    double* out);

DATAMUNGE_C_END
#endif
