#include <datamunge/base/alloc.h>
#include <datamunge/cad/nurbs.h>
#include <stdlib.h>
#include <string.h>

#include "../check.h"

static void check_knots_and_basis(void) {
  double                  knots[7];
  const datamunge_vec_f64 out = datamunge_vec_f64_of(knots, 7);
  CHECK(datamunge_cad_nurbs_clamped_uniform_knots(2, 4, out) == DATAMUNGE_OK);
  const datamunge_cvec_f64 view = datamunge_vec_f64_const(out);
  CHECK(datamunge_cad_nurbs_validate_knots(view, 2, 4) == DATAMUNGE_OK);
  CHECK(datamunge_cad_nurbs_is_clamped(view, 2));
  const datamunge_cad_Interval domain = datamunge_cad_nurbs_knot_domain(view, 2, 4);
  CHECK(domain.lo == 0.0 && domain.hi == 1.0);
  datamunge_cad_KnotSpan interior;
  CHECK(datamunge_cad_nurbs_interior_knots(view, 2, 4, &interior, 1) == 1);
  CHECK(interior.value == 0.5 && interior.multiplicity == 1);
  CHECK(datamunge_cad_nurbs_find_span(2, view, 0.5, 4) == 3);
  CHECK(datamunge_cad_nurbs_find_span(2, view, 1.0, 4) == 3);
  CHECK(datamunge_cad_nurbs_find_span(2, view, 0.0, 4) == 2);

  double values[3];
  CHECK(datamunge_cad_nurbs_basis_functions(2, 0.25, 2, view, values) == DATAMUNGE_OK);
  CHECK(values[0] == 0.25 && values[1] == 0.625 && values[2] == 0.125);
  for (int i = 0; i < 3; ++i)
    CHECK(datamunge_cad_nurbs_basis_direct(i, 2, view, 0.25) == values[i]);

  double derivatives[15];
  CHECK(
      datamunge_cad_nurbs_basis_derivatives(
          2, 0.25, 2, view, datamunge_mat_f64_of(derivatives, 5, 3)) == DATAMUNGE_OK);
  CHECK(derivatives[3] == -2.0 && derivatives[4] == 1.0 && derivatives[5] == 1.0);
  for (size_t i = 9; i < 15; ++i)
    CHECK(derivatives[i] == 0.0);

  knots[3] = NAN;
  CHECK(datamunge_cad_nurbs_validate_knots(view, 2, 4) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(strstr(datamunge_last_error(), "NaN at index 3") != NULL);
  knots[3] = -0.25;
  CHECK(datamunge_cad_nurbs_validate_knots(view, 2, 4) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(strstr(datamunge_last_error(), "not non-decreasing at index 3") != NULL);

  double            high_knots[36], high_basis[18], high_derivatives[2 * 18];
  datamunge_vec_f64 high_out = datamunge_vec_f64_of(high_knots, 36);
  CHECK(datamunge_cad_nurbs_clamped_uniform_knots(17, 18, high_out) == DATAMUNGE_OK);
  const datamunge_cvec_f64 high_view = datamunge_vec_f64_const(high_out);
  CHECK(datamunge_cad_nurbs_basis_functions(17, 0.5, 17, high_view, high_basis) == DATAMUNGE_OK);
  CHECK(
      datamunge_cad_nurbs_basis_derivatives(
          17, 0.5, 17, high_view, datamunge_mat_f64_of(high_derivatives, 2, 18)) == DATAMUNGE_OK);
  double sum = 0.0, slope = 0.0;
  for (size_t i = 0; i < 18; ++i) {
    CHECK(high_derivatives[i] == high_basis[i]);
    sum += high_basis[i];
    slope += high_derivatives[18 + i];
  }
  CHECK(sum == 1.0 && slope == 0.0);
}

static void check_curves(void) {
  const double                     knots[] = {0, 31, 0, 32, 1, 33, 1};
  const datamunge_cvec_f64         view    = {knots, 4, 2};
  const datamunge_cad_Vec4d        data[]  = {{0, 0, 0, 1}, {4, 6, 0, 2}};
  const datamunge_cad_NurbsControl control = {data, 2};
  datamunge_cad_Vec4d              point;
  CHECK(datamunge_cad_nurbs_curve_point(1, view, control, 0.5, &point) == DATAMUNGE_OK);
  CHECK(point.x == 2.0 && point.y == 3.0 && point.w == 1.5);

  datamunge_cad_Vec4d derivatives[3];
  CHECK(
      datamunge_cad_nurbs_curve_derivatives(1, view, control, 0.5, derivatives, 3) == DATAMUNGE_OK);
  CHECK(derivatives[0].x == 2.0 && derivatives[1].x == 4.0 && derivatives[2].x == 0.0);
  CHECK(derivatives[0].w == 1.5 && derivatives[1].w == 1.0 && derivatives[2].w == 0.0);

  datamunge_cad_Vec3d cartesian[3];
  datamunge_cad_nurbs_rational_derivatives(
      (datamunge_cad_NurbsControl){derivatives, 3}, cartesian, 3);
  CHECK_NEAR(cartesian[0].x, 4.0 / 3, 1e-15);
  CHECK_NEAR(cartesian[1].x, 16.0 / 9, 1e-15);
  CHECK_NEAR(cartesian[2].x, -64.0 / 27, 1e-15);
}

static void check_surfaces(void) {
  const double              knots[] = {0, 0, 1, 1};
  const datamunge_cvec_f64  view    = datamunge_cvec_f64_of(knots, 4);
  const datamunge_cad_Vec4d data[]  = {{0, 0, 0, 1}, {0, 2, 0, 1}, {4, 0, 0, 1}, {4, 2, 0, 1}};
  const datamunge_cad_NurbsControl control = {data, 4};
  datamunge_cad_Vec4d              point;
  CHECK(
      datamunge_cad_nurbs_surface_point(1, 1, view, view, control, 2, 2, 0.25, 0.5, &point) ==
      DATAMUNGE_OK);
  CHECK(point.x == 1.0 && point.y == 1.0 && point.w == 1.0);
  datamunge_cad_Vec4d derivatives[9];
  CHECK(
      datamunge_cad_nurbs_surface_derivatives(
          1, 1, view, view, control, 2, 2, 0.25, 0.5, derivatives, 3) == DATAMUNGE_OK);
  CHECK(derivatives[3].x == 4.0 && derivatives[1].y == 2.0 && derivatives[4].w == 0.0);

  const datamunge_cad_NurbsControl rows[] = {
      {derivatives, 3}, {derivatives + 3, 2}, {derivatives + 6, 1}};
  datamunge_cad_Vec3d cartesian[9];
  datamunge_cad_nurbs_rational_surface_derivatives(rows, 3, cartesian, 3);
  CHECK(cartesian[0].x == 1.0 && cartesian[0].y == 1.0);
  CHECK(cartesian[1].y == 2.0 && cartesian[3].x == 4.0 && cartesian[4].x == 0.0);
  datamunge_cad_Vec4d iso[2];
  int                 found;
  CHECK(
      datamunge_cad_nurbs_surface_iso_controls(1, view, control, 2, 2, 1, 0.25, iso, &found) ==
      DATAMUNGE_OK);
  CHECK(found && iso[0].x == 1.0 && iso[1].x == 1.0 && iso[1].y == 2.0);
  CHECK(
      datamunge_cad_nurbs_surface_iso_controls(1, view, control, 2, 2, 0, 0.5, iso, &found) ==
      DATAMUNGE_OK);
  CHECK(found && iso[0].y == 1.0 && iso[1].y == 1.0 && iso[1].x == 4.0);
}

static datamunge_cad_NurbsControl edit_controls(datamunge_cad_NurbsEdit edit) {
  return (datamunge_cad_NurbsControl){edit.control, edit.control_count};
}

static datamunge_cvec_f64 edit_knots(datamunge_cad_NurbsEdit edit) {
  return datamunge_cvec_f64_of(edit.knots, edit.knot_count);
}

static void check_edits(void) {
  const double                     original_knots[] = {0, 0, 0, 1, 1, 1};
  const datamunge_cad_Vec4d        points[]         = {{0, 0, 0, 1}, {1, 2, 0, 1}, {2, 0, 0, 1}};
  const datamunge_cvec_f64         knots            = datamunge_cvec_f64_of(original_knots, 6);
  const datamunge_cad_NurbsControl controls         = {points, 3};
  datamunge_cad_NurbsEdit          inserted = {0}, refined = {0}, removed = {0}, elevated = {0};
  CHECK(datamunge_cad_nurbs_insert_knot(2, knots, controls, 0.5, 2, &inserted) == DATAMUNGE_OK);
  CHECK(inserted.knot_count == 8 && inserted.control_count == 5);
  CHECK(inserted.knots[3] == 0.5 && inserted.knots[4] == 0.5);
  const double new_knots[] = {0.75, 0.25};
  CHECK(
      datamunge_cad_nurbs_refine_knots(
          2, knots, controls, datamunge_cvec_f64_of(new_knots, 2), &refined) == DATAMUNGE_OK);
  CHECK(refined.knot_count == 8 && refined.knots[3] == 0.25 && refined.knots[4] == 0.75);
  int count = 0;
  CHECK(
      datamunge_cad_nurbs_remove_knot(
          2, edit_knots(inserted), edit_controls(inserted), 0.5, 4, 1e-12, &count, &removed) ==
      DATAMUNGE_OK);
  CHECK(count == 2 && removed.knot_count == 6 && removed.control_count == 3);
  CHECK(removed.control[1].y == 2.0);
  CHECK(datamunge_cad_nurbs_elevate_degree(2, knots, controls, 2, &elevated) == DATAMUNGE_OK);
  CHECK(elevated.control_count == 5 && elevated.knot_count == 10);
  datamunge_cad_Vec4d sample;
  CHECK(
      datamunge_cad_nurbs_curve_point(
          4, edit_knots(elevated), edit_controls(elevated), 0.5, &sample) == DATAMUNGE_OK);
  CHECK_NEAR(sample.x, 1.0, 1e-14);
  CHECK_NEAR(sample.y, 1.0, 1e-14);

  datamunge_cad_NurbsEdit left = {0}, right = {0};
  CHECK(datamunge_cad_nurbs_split_curve(2, knots, controls, 0.5, &left, &right) == DATAMUNGE_OK);
  CHECK(left.control_count == 3 && right.control_count == 3);
  CHECK(left.control[2].x == 1.0 && right.control[0].y == 1.0);
  datamunge_cad_nurbs_reverse_curve(
      datamunge_vec_f64_of(left.knots, left.knot_count), left.control, left.control_count);
  CHECK(left.knots[0] == 0 && left.knots[5] == 0.5 && left.control[0].x == 1.0);
  CHECK(
      datamunge_cad_nurbs_split_curve(2, knots, controls, 0.0, &left, &right) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(left.control[0].x == 1.0 && right.control[0].y == 1.0);
  datamunge_cad_NurbsBezier bezier = {0};
  CHECK(
      datamunge_cad_nurbs_decompose_curve(
          2, edit_knots(inserted), edit_controls(inserted), &bezier) == DATAMUNGE_OK);
  CHECK(bezier.segment_count == 2 && bezier.breakpoint_count == 3 && bezier.breakpoints[1] == 0.5);
  CHECK(bezier.controls[2].x == bezier.controls[3].x);

  datamunge_cad_nurbs_bezier_free(&bezier);
  datamunge_cad_nurbs_edit_free(&left);
  datamunge_cad_nurbs_edit_free(&right);
  datamunge_cad_nurbs_edit_free(&elevated);
  datamunge_cad_nurbs_edit_free(&removed);
  datamunge_cad_nurbs_edit_free(&refined);
  datamunge_cad_nurbs_edit_free(&inserted);
  CHECK(!inserted.knots && !inserted.control);

  const double              linear_knots[] = {0, 0, 1, 1};
  const datamunge_cad_Vec4d grid[] = {{0, 0, 0, 1}, {0, 2, 0, 1}, {4, 0, 0, 1}, {4, 2, 0, 1}};
  const datamunge_cvec_f64  linear = datamunge_cvec_f64_of(linear_knots, 4);
  CHECK(
      datamunge_cad_nurbs_insert_surface_knot(
          1, linear, (datamunge_cad_NurbsControl){grid, 4}, 2, 2, 1, 0.5, 1, &inserted) ==
      DATAMUNGE_OK);
  CHECK(
      inserted.control_count == 6 && inserted.control[2].x == 2.0 && inserted.control[3].y == 2.0);
  datamunge_cad_nurbs_edit_free(&inserted);
  CHECK(
      datamunge_cad_nurbs_insert_surface_knot(
          1, linear, (datamunge_cad_NurbsControl){grid, 4}, 2, 2, 0, 0.5, 1, &inserted) ==
      DATAMUNGE_OK);
  CHECK(
      inserted.control_count == 6 && inserted.control[1].y == 1.0 && inserted.control[4].x == 4.0);
  datamunge_cad_nurbs_edit_free(&inserted);
}

static void check_fitting(void) {
  const datamunge_cad_Vec3d points[] = {{0, 0, 0}, {1, 2, 0}, {2, 4, 0}, {3, 6, 0}, {4, 8, 0}};
  double                    parameters[5];
  const datamunge_vec_f64   out = datamunge_vec_f64_of(parameters, 5);
  CHECK(
      datamunge_cad_nurbs_parameters(points, DATAMUNGE_CAD_NURBS_CENTRIPETAL, out) == DATAMUNGE_OK);
  CHECK(parameters[0] == 0.0 && parameters[4] == 1.0);
  CHECK_NEAR(parameters[2], 0.5, 1e-15);
  datamunge_cad_NurbsEdit fit = {0};
  CHECK(
      datamunge_cad_nurbs_interpolate_curve(points, 3, datamunge_vec_f64_const(out), &fit) ==
      DATAMUNGE_OK);
  CHECK(fit.control_count == 5 && fit.knot_count == 9 && fit.control[4].w == 1.0);
  for (size_t i = 0; i < 5; ++i) {
    datamunge_cad_Vec4d evaluated;
    CHECK(
        datamunge_cad_nurbs_curve_point(
            3, edit_knots(fit), edit_controls(fit), parameters[i], &evaluated) == DATAMUNGE_OK);
    CHECK_NEAR(evaluated.y, points[i].y, 1e-14);
  }
  datamunge_cad_nurbs_edit_free(&fit);
  int fitted;
  CHECK(
      datamunge_cad_nurbs_approximate_curve(
          points, 5, 2, 3, DATAMUNGE_CAD_NURBS_UNIFORM, &fitted, &fit) == DATAMUNGE_OK);
  CHECK(fitted && fit.control_count == 3 && fit.control[0].x == 0.0 && fit.control[2].x == 4.0);
  CHECK_NEAR(fit.control[1].y, 4.0, 1e-14);
  datamunge_cad_nurbs_edit_free(&fit);
  const double duplicate_parameters[] = {0, 0.25, 0.25, 0.75, 1};
  CHECK(
      datamunge_cad_nurbs_interpolate_curve(
          points, 2, datamunge_cvec_f64_of(duplicate_parameters, 5), &fit) ==
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!fit.knots && !fit.control);
}

typedef struct {
  size_t remaining, live;
} TestAllocator;

static void* limited_allocate(size_t size, void* state) {
  TestAllocator* allocator = state;
  if (!allocator->remaining)
    return NULL;
  --allocator->remaining;
  void* data = malloc(size);
  if (data)
    ++allocator->live;
  return data;
}

static void* limited_reallocate(void* pointer, size_t size, void* state) {
  if (!pointer)
    return limited_allocate(size, state);
  TestAllocator* allocator = state;
  if (!allocator->remaining)
    return NULL;
  --allocator->remaining;
  return realloc(pointer, size);
}

static void limited_release(void* pointer, void* state) {
  TestAllocator* allocator = state;
  --allocator->live;
  free(pointer);
}

static void check_allocation_failure(void) {
  const double              knots[]   = {0, 0, 0, 1, 1, 1};
  const datamunge_cad_Vec4d points[]  = {{0, 0, 0, 1}, {1, 2, 0, 1}, {2, 0, 0, 1}};
  TestAllocator             budget    = {0};
  const datamunge_allocator allocator = {
      limited_allocate, limited_reallocate, limited_release, &budget};
  datamunge_set_allocator(&allocator);
  size_t failures = 0;
  for (size_t limit = 0; limit < 10; ++limit) {
    budget.remaining             = limit;
    datamunge_cad_NurbsEdit left = {NULL, 100, NULL, 0}, right = {NULL, 200, NULL, 0};
    const datamunge_status  status = datamunge_cad_nurbs_split_curve(
        2,
        datamunge_cvec_f64_of(knots, 6),
        (datamunge_cad_NurbsControl){points, 3},
        .5,
        &left,
        &right);
    if (status == DATAMUNGE_OK) {
      CHECK(left.control_count == 3 && right.control_count == 3);
      datamunge_cad_nurbs_edit_free(&left);
      datamunge_cad_nurbs_edit_free(&right);
      CHECK(budget.live == 0);
      break;
    }
    ++failures;
    CHECK(status == DATAMUNGE_NO_MEMORY && left.knot_count == 100 && right.knot_count == 200);
    CHECK(!left.knots && !right.knots && budget.live == 0);
  }
  datamunge_set_allocator(NULL);
  CHECK(failures == 6);
}

int main(void) {
  check_knots_and_basis();
  check_curves();
  check_surfaces();
  check_edits();
  check_fitting();
  check_allocation_failure();
  return check_finish();
}
