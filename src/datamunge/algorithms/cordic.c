/** @file cordic.c
 *  @brief One floating circular CORDIC kernel, stage recording and bounded diagnostics.
 */
#include <datamunge/algorithms/cordic.h>
#include <datamunge/base/alloc.h>

#include "../base/platform/thread.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Rounded double pi. */
#define CORDIC_PI 3.14159265358979323846

/** @brief Stage table, built once. */
static datamunge_algorithms_CordicConstant table[DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT];
/** @brief Guards the table build. */
static datamunge_once table_once = DATAMUNGE_ONCE_INIT;

/** @brief Builds every stage constant (scale halves exactly each stage). */
static void make_constants(void) {
  double scale = 1;
  for (int i = 0; i < DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT; ++i) {
    table[i].index = i;
    table[i].shift = scale;
    table[i].angle = atan(scale);
    table[i].inverse_gain_step = 1.0 / sqrt(1.0 + scale * scale);
    scale *= .5;
  }
}

/** @brief The shared stage table. */
static const datamunge_algorithms_CordicConstant* constants(void) {
  datamunge_call_once(&table_once, make_constants);
  return table;
}

/** @brief Rejects a nonfinite angle. */
static datamunge_status validate_angle(double theta) {
  if (!isfinite(theta)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CORDIC: angle must be finite");
  return DATAMUNGE_OK;
}

/** @brief Rejects a count outside [0, 1075]. */
static datamunge_status validate_count(int iterations) {
  if (iterations < 0 || iterations > DATAMUNGE_ALGORITHMS_CORDIC_ROTATION_LIMIT)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CORDIC: iterations must be in [0,1075]");
  return DATAMUNGE_OK;
}

/** @brief Rounded-period reduction of a finite angle. */
static datamunge_algorithms_CordicReduction reduce_finite(double theta) {
  datamunge_algorithms_CordicReduction r;
  const double period = 2 * CORDIC_PI, principal = remainder(theta, period);
  double reduced = principal;
  bool flip = false;
  if (reduced > CORDIC_PI / 2) {
    reduced -= CORDIC_PI;
    flip = true;
  } else if (reduced < -CORDIC_PI / 2) {
    reduced += CORDIC_PI;
    flip = true;
  }
  r.theta = theta;
  r.period = period;
  r.principal = principal;
  r.reduced = reduced;
  r.flipped = flip;
  return r;
}

/** @brief The producing recurrence; records steps into @p steps when non-NULL. */
static datamunge_status run(double theta, int iterations, datamunge_algorithms_CordicAnalysis* a,
                            datamunge_algorithms_CordicStep* steps) {
  memset(a, 0, sizeof *a);
  a->raw_x = 1;
  a->inverse_gain = 1;
  a->reduction = reduce_finite(theta);
  a->residual = a->reduction.reduced;
  a->iterations = iterations;
  a->work.range_reductions = 1;
  const datamunge_algorithms_CordicConstant* tab = iterations ? constants() : NULL;
  for (int i = 0; i < iterations; ++i) {
    const datamunge_algorithms_CordicConstant* c = &tab[i];
    const double direction = a->residual >= 0 ? 1.0 : -1.0;
    datamunge_algorithms_CordicStep step;
    if (steps) {
      memset(&step, 0, sizeof step);
      step.constant = *c;
      step.direction = (int)direction;
      step.x_before = a->raw_x;
      step.y_before = a->raw_y;
      step.z_before = a->residual;
      step.gain_before = a->inverse_gain;
    }
    const double nx = a->raw_x - direction * a->raw_y * c->shift, ny = a->raw_y + direction * a->raw_x * c->shift;
    a->raw_x = nx;
    a->raw_y = ny;
    a->residual -= direction * c->angle;
    a->inverse_gain *= c->inverse_gain_step;
    ++a->work.rotations;
    ++a->work.constant_lookups;
    ++a->work.inverse_gain_products;
    if (steps) {
      step.x = a->raw_x;
      step.y = a->raw_y;
      step.z = a->residual;
      step.inverse_gain = a->inverse_gain;
      const double norm = hypot(a->raw_x, a->raw_y);
      step.unit_x = a->raw_x / norm;
      step.unit_y = a->raw_y / norm;
      ++a->work.normalizations;
      steps[i] = step;
    }
  }
  a->result.sin = a->raw_y * a->inverse_gain;
  a->result.cos = a->raw_x * a->inverse_gain;
  a->work.final_products = 2;
  if (a->reduction.flipped) {
    a->result.sin = -a->result.sin;
    a->result.cos = -a->result.cos;
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CordicTrace_free(datamunge_algorithms_CordicTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->steps);
  memset(trace, 0, sizeof *trace);
}

datamunge_status datamunge_algorithms_cordic_reduce(double theta, datamunge_algorithms_CordicReduction* out) {
  DATAMUNGE_TRY(validate_angle(theta));
  *out = reduce_finite(theta);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cordic_stage_constants(int iterations, datamunge_algorithms_CordicConstant* out) {
  DATAMUNGE_TRY(validate_count(iterations));
  if (!iterations) return DATAMUNGE_OK;
  memcpy(out, constants(), (size_t)iterations * sizeof *out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cordic_sincos_analyze(double theta, int iterations,
                                                            datamunge_algorithms_CordicAnalysis* out) {
  DATAMUNGE_TRY(validate_angle(theta));
  DATAMUNGE_TRY(validate_count(iterations));
  return run(theta, iterations, out, NULL);
}

datamunge_status datamunge_algorithms_cordic_sincos(double theta, int iterations, datamunge_algorithms_SinCos* out) {
  datamunge_algorithms_CordicAnalysis a;
  DATAMUNGE_TRY(datamunge_algorithms_cordic_sincos_analyze(theta, iterations, &a));
  *out = a.result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cordic_sincos_trace(double theta, int iterations, size_t max_steps,
                                                          datamunge_algorithms_CordicTrace* out) {
  DATAMUNGE_TRY(validate_angle(theta));
  DATAMUNGE_TRY(validate_count(iterations));
  if (max_steps && (size_t)iterations > max_steps)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CORDIC: complete trace cap");
  datamunge_algorithms_CordicStep* steps = NULL;
  if (iterations) {
    steps = (datamunge_algorithms_CordicStep*)datamunge_alloc((size_t)iterations * sizeof *steps);
    if (!steps) return datamunge_error(DATAMUNGE_NO_MEMORY, "CORDIC: out of memory");
  }
  run(theta, iterations, &out->analysis, steps);
  out->steps = steps;
  out->step_count = (size_t)iterations;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cordic_error_sweep(const double* angles, size_t angle_count, const int* counts,
                                                         size_t count_count, size_t max_evaluations,
                                                         datamunge_algorithms_CordicErrorRow* out) {
  for (size_t i = 0; i < angle_count; ++i) DATAMUNGE_TRY(validate_angle(angles[i]));
  for (size_t i = 0; i < count_count; ++i) DATAMUNGE_TRY(validate_count(counts[i]));
  if (count_count && angle_count > SIZE_MAX / count_count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CORDIC sweep: evaluation overflow");
  if (max_evaluations && angle_count * count_count > max_evaluations)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CORDIC sweep: complete evaluation cap");
  if (!count_count) return DATAMUNGE_OK;
  datamunge_algorithms_SinCos* reference = NULL;
  if (angle_count) {
    reference = (datamunge_algorithms_SinCos*)datamunge_alloc(angle_count * sizeof *reference);
    if (!reference) return datamunge_error(DATAMUNGE_NO_MEMORY, "CORDIC sweep: out of memory");
  }
  for (size_t i = 0; i < angle_count; ++i) {
    reference[i].sin = sin(angles[i]);
    reference[i].cos = cos(angles[i]);
  }
  for (size_t k = 0; k < count_count; ++k) {
    datamunge_algorithms_CordicErrorRow row;
    memset(&row, 0, sizeof row);
    row.iterations = counts[k];
    row.samples = angle_count;
    row.has_samples = angle_count != 0;
    for (size_t i = 0; i < angle_count; ++i) {
      datamunge_algorithms_CordicAnalysis a;
      run(angles[i], counts[k], &a, NULL);
      const datamunge_algorithms_SinCos value = a.result;
      const double se = fabs(value.sin - reference[i].sin), ce = fabs(value.cos - reference[i].cos);
      const double score = se < ce ? ce : se;
      row.max_sin_error = row.max_sin_error < se ? se : row.max_sin_error;
      row.max_cos_error = row.max_cos_error < ce ? ce : row.max_cos_error;
      const double ne = fabs(hypot(value.sin, value.cos) - 1);
      row.max_norm_error = row.max_norm_error < ne ? ne : row.max_norm_error;
      if (!i || score > row.max_component_error) {
        row.max_component_error = score;
        row.worst_angle = angles[i];
      }
    }
    out[k] = row;
  }
  datamunge_free(reference);
  return DATAMUNGE_OK;
}
