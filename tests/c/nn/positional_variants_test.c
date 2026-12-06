/** @file positional_variants_test.c
 *  @brief Verify native frequency tables, grid layout, and clipped relative buckets. */

#include <datamunge/nn/positional_variants.h>
#include <math.h>

#include "../check.h"

/** @brief Verify the unchanged, interpolated, and NTK rotary frequencies. */
static void rope_modes(void) {
  double                original[4], scaled[4];
  datamunge_nn_RopePlan plan;
  CHECK_OK(datamunge_nn_rope_plan(8, 10000, DATAMUNGE_NN_ROPE_NONE, 0, &plan));
  CHECK(plan.count == 4);
  CHECK_OK(datamunge_nn_rope_frequencies(&plan, original));
  CHECK(original[0] == 1 && original[2] == 0.01);
  CHECK_OK(datamunge_nn_rope_plan(8, 10000, DATAMUNGE_NN_ROPE_POSITION_INTERPOLATION, 4, &plan));
  CHECK_OK(datamunge_nn_rope_frequencies(&plan, scaled));
  for (size_t i = 0; i < 4; ++i)
    CHECK(scaled[i] == original[i] / 4);
  CHECK_OK(datamunge_nn_rope_plan(8, 10000, DATAMUNGE_NN_ROPE_NTK, 4, &plan));
  CHECK_OK(datamunge_nn_rope_frequencies(&plan, scaled));
  CHECK(scaled[0] == 1 && fabs(scaled[3] - original[3] / 4) < 1e-16);
  CHECK_STATUS(
      datamunge_nn_rope_plan(2, 10000, DATAMUNGE_NN_ROPE_NTK, 4, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_rope_plan(7, 10000, DATAMUNGE_NN_ROPE_NONE, 0, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_rope_plan(8, NAN, DATAMUNGE_NN_ROPE_NONE, 0, &plan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_rope_plan(8, 10000, DATAMUNGE_NN_ROPE_NTK, 0.5, &plan),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Check the ordering and sign of angles at fractional and negative positions. */
static void angles(void) {
  const int64_t                dims[] = {3, 2, 4};
  const datamunge_nn_ShapeSpan shape  = {dims, 3};
  datamunge_nn_RotaryPlan      plan;
  CHECK_OK(datamunge_nn_rotary_at_plan(shape, 2, 2, &plan));
  CHECK(plan.rows == 2 && plan.pairs == 2);
  const double pos[] = {0.5, -3.0}, rate[] = {1.0, 0.25};
  double       c[4], s[4];
  CHECK_OK(datamunge_nn_rotary_at_tables(&plan, pos, rate, c, s));
  for (size_t t = 0; t < 2; ++t)
    for (size_t j = 0; j < 2; ++j) {
      CHECK(c[2 * t + j] == cos(pos[t] * rate[j]));
      CHECK(s[2 * t + j] == sin(pos[t] * rate[j]));
    }
  CHECK_STATUS(datamunge_nn_rotary_at_plan(shape, 3, 2, &plan), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_rotary_at_plan(shape, 2, 3, &plan), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_nn_RotaryPlan empty = {0, 2};
  CHECK_OK(datamunge_nn_rotary_at_tables(&empty, NULL, NULL, NULL, NULL));
  const datamunge_nn_RotaryPlan overflow = {INT64_MAX, INT64_MAX};
  CHECK_STATUS(
      datamunge_nn_rotary_at_tables(&overflow, NULL, NULL, NULL, NULL), DATAMUNGE_OVERFLOW);
}

/** @brief Check row-major grid layout and validated storage dimensions. */
static void grids(void) {
  int64_t rows;
  CHECK_OK(datamunge_nn_sinusoidal_grid_rows(2, 3, 8, 10000, &rows));
  CHECK(rows == 6);
  double output[48];
  CHECK_OK(datamunge_nn_sinusoidal_grid(2, 3, 8, 10000, output));
  for (size_t r = 0; r < 2; ++r)
    for (size_t c = 0; c < 3; ++c) {
      const size_t base = (r * 3 + c) * 8;
      CHECK(output[base] == sin((double)r) && output[base + 1] == cos((double)r));
      CHECK(output[base + 4] == sin((double)c) && output[base + 5] == cos((double)c));
    }
  CHECK_STATUS(
      datamunge_nn_sinusoidal_grid_rows(2, 3, 7, 10000, &rows), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(
      datamunge_nn_sinusoidal_grid_rows(INT64_MAX, 2, 8, 10000, &rows), DATAMUNGE_OVERFLOW);
  CHECK_STATUS(
      datamunge_nn_sinusoidal_grid_rows(2, 3, 8, INFINITY, &rows), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Check signed offsets and clipping on a rectangular attention grid. */
static void relative_lookup(void) {
  int64_t buckets;
  CHECK_OK(datamunge_nn_relative_bias_buckets(2, 2, 4, 1, &buckets));
  CHECK(buckets == 3);
  int64_t index[8];
  CHECK_OK(datamunge_nn_relative_bias_lookup(2, 4, 1, index));
  const int64_t expected[] = {1, 2, 2, 2, 0, 1, 2, 2};
  for (size_t i = 0; i < 8; ++i)
    CHECK(expected[i] == index[i]);
  CHECK_OK(datamunge_nn_relative_bias_lookup(2, 4, 0, index));
  for (size_t i = 0; i < 8; ++i)
    CHECK(index[i] == 0);
  CHECK_STATUS(
      datamunge_nn_relative_bias_buckets(1, 2, 3, INT64_MAX, &buckets), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_nn_relative_bias_buckets(INT64_MAX, 2, 3, 2, &buckets), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(
      datamunge_nn_relative_bias_buckets(2, 2, 4, -1, &buckets), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  rope_modes();
  angles();
  grids();
  relative_lookup();
  return check_finish();
}
