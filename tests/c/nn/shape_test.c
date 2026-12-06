/** @file shape_test.c
 *  @brief Verify native shape validation, broadcasting and strided layouts. */
#include <datamunge/nn/shape.h>

#include "../check.h"

/** @brief Validate resolved dimensions, reshape diagnostics, and broadcast plans. */
static void dimensions(void) {
  const datamunge_nn_ShapeSpan x = {(int64_t[]){2, 1, 6}, 3};
  const datamunge_nn_ShapeSpan y = {(int64_t[]){3, -1}, 2};
  int64_t                      out[4];
  CHECK_OK(datamunge_nn_shape_resolve_reshape(x, y, out));
  CHECK(out[0] == 3 && out[1] == 4);
  CHECK_STATUS(
      datamunge_nn_shape_resolve_reshape(x, (datamunge_nn_ShapeSpan){(int64_t[]){-1, -1}, 2}, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reshape: more than one -1 in [-1, -1]");
  CHECK_STATUS(
      datamunge_nn_shape_resolve_reshape(x, (datamunge_nn_ShapeSpan){(int64_t[]){5, -1}, 2}, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reshape: cannot infer -1 reshaping [2, 1, 6] to [5, -1]");
  CHECK_STATUS(
      datamunge_nn_shape_resolve_reshape(x, (datamunge_nn_ShapeSpan){(int64_t[]){5}, 1}, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reshape: cannot reshape [2, 1, 6] (12 elements) to [5]");
  CHECK_STATUS(
      datamunge_nn_shape_resolve_reshape(
          x, (datamunge_nn_ShapeSpan){(int64_t[]){INT64_MAX, 2}, 2}, out),
      DATAMUNGE_OVERFLOW);
  const datamunge_nn_ShapeSpan empty = {(int64_t[]){0, 4}, 2};
  CHECK_OK(datamunge_nn_shape_resolve_reshape(
      empty, (datamunge_nn_ShapeSpan){(int64_t[]){-1, INT64_MAX}, 2}, out));
  CHECK(out[0] == 0 && out[1] == INT64_MAX);
  CHECK_STATUS(
      datamunge_nn_shape_resolve_reshape(
          empty, (datamunge_nn_ShapeSpan){(int64_t[]){-1, 0}, 2}, out),
      DATAMUNGE_INVALID_ARGUMENT);

  size_t                       count;
  const datamunge_nn_ShapeSpan one = {(int64_t[]){1}, 1};
  CHECK_OK(datamunge_nn_shape_sum_axes(x, one, out, &count));
  CHECK(count == 3 && out[0] == 0 && out[1] == 1 && out[2] == 2);
  CHECK_STATUS(
      datamunge_nn_shape_sum_axes(x, (datamunge_nn_ShapeSpan){(int64_t[]){2, 6}, 2}, out, &count),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sum_to: cannot reduce [2, 1, 6] to [2, 6]");
  CHECK_OK(datamunge_nn_shape_broadcast_to(
      x, (int64_t[]){6, 50, -1}, (datamunge_nn_ShapeSpan){(int64_t[]){5, 2, 3, 6}, 4}, out));
  CHECK(out[0] == 0 && out[1] == 6 && out[2] == 0 && out[3] == -1);
  CHECK_STATUS(
      datamunge_nn_shape_broadcast_to(x, (int64_t[]){6, 50, -1}, one, out),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "broadcast_to: cannot broadcast [2, 1, 6] to [1]");
}

/** @brief Verify axis permutations and clipping across scalar and empty dimensions. */
static void axes_and_slices(void) {
  const datamunge_nn_ShapeSpan x      = {(int64_t[]){2, 1, 6}, 3};
  const datamunge_nn_ShapeSpan absent = {0};
  int64_t                      shape[4], strides[3], inverse[3];
  size_t                       count, axis;
  CHECK_OK(datamunge_nn_shape_axis(-2, 3, "test", &axis));
  CHECK(axis == 1);
  CHECK_STATUS(datamunge_nn_shape_axis(INT64_MIN, 2, "test", &axis), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_shape_expand(x, -2, shape));
  CHECK(shape[0] == 2 && shape[1] == 1 && shape[2] == 1 && shape[3] == 6);
  CHECK_OK(datamunge_nn_shape_squeeze(x, absent, shape, &count));
  CHECK(count == 2 && shape[0] == 2 && shape[1] == 6);
  CHECK_STATUS(
      datamunge_nn_shape_squeeze(x, (datamunge_nn_ShapeSpan){(int64_t[]){1, -2}, 2}, shape, &count),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "squeeze: repeated axis");
  CHECK_STATUS(
      datamunge_nn_shape_squeeze(x, (datamunge_nn_ShapeSpan){(int64_t[]){2}, 1}, shape, &count),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "squeeze: axis 2 of [2, 1, 6] is not size 1");

  CHECK_OK(datamunge_nn_shape_transpose(
      x,
      (int64_t[]){6, 6, -1},
      (datamunge_nn_ShapeSpan){(int64_t[]){-2, 2, -3}, 3},
      shape,
      strides,
      inverse));
  CHECK(shape[0] == 1 && shape[1] == 6 && shape[2] == 2);
  CHECK(strides[0] == 6 && strides[1] == -1 && strides[2] == 6);
  CHECK(inverse[0] == 2 && inverse[1] == 0 && inverse[2] == 1);
  CHECK_OK(datamunge_nn_shape_transpose(absent, NULL, absent, NULL, NULL, NULL));
  CHECK_OK(datamunge_nn_shape_swap_axes(3, -1, 0, inverse));
  CHECK(inverse[0] == 2 && inverse[1] == 1 && inverse[2] == 0);

  datamunge_nn_AxisSlice       slices[3];
  const datamunge_nn_ShapeSpan begin = {(int64_t[]){1, 0, 2}, 3}, size = {(int64_t[]){-1, 1, 2}, 3};
  CHECK_OK(datamunge_nn_shape_full_slices(x, slices));
  CHECK(slices[0].start == 0 && slices[0].count == 2 && slices[2].count == 6);
  CHECK_OK(datamunge_nn_shape_slices(x, begin, size, slices));
  CHECK(
      slices[0].start == 1 && slices[0].count == 1 && slices[2].start == 2 && slices[2].count == 2);
  CHECK_STATUS(
      datamunge_nn_shape_slices(
          x, (datamunge_nn_ShapeSpan){(int64_t[]){1, 0, INT64_MIN}, 3}, size, slices),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_nn_shape_slice_axis(x, -1, -1, -7, -2, slices));
  CHECK(slices[2].start == 5 && slices[2].step == -2 && slices[2].count == 3);
  CHECK_OK(datamunge_nn_shape_strided_slices(
      x,
      (datamunge_nn_ShapeSpan){(int64_t[]){1}, 1},
      (datamunge_nn_ShapeSpan){(int64_t[]){2}, 1},
      absent,
      slices));
  CHECK(slices[0].start == 1 && slices[0].count == 1 && slices[2].count == 6);
  CHECK_OK(datamunge_nn_shape_select(x, -1, -6, slices, &axis));
  CHECK(axis == 2 && slices[axis].start == 0 && slices[axis].count == 1);
  CHECK_STATUS(datamunge_nn_shape_select(x, 2, -7, slices, &axis), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "select: index -7 out of range for axis of size 6");
  CHECK_OK(datamunge_nn_shape_reverse(
      (datamunge_nn_ShapeSpan){(int64_t[]){2, 0, 1}, 3},
      (datamunge_nn_ShapeSpan){(int64_t[]){1, -3}, 2},
      slices));
  CHECK(
      slices[0].start == 1 && slices[0].step == -1 && slices[1].start == -1 &&
      slices[1].count == 0);
  CHECK_STATUS(
      datamunge_nn_shape_reverse(x, (datamunge_nn_ShapeSpan){(int64_t[]){0, -3, 3}, 3}, slices),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reverse: axis 3 out of range for rank 3");
}

/** @brief Check joins, splits, repetition and mirror padding plans. */
static void combined_layouts(void) {
  const datamunge_nn_ShapeSpan a = {(int64_t[]){2, 3}, 2}, b = {(int64_t[]){4, 3}, 2};
  int64_t                      extent = 2;
  CHECK_OK(datamunge_nn_shape_concat_extend(a, b, 0, &extent));
  CHECK(extent == 6);
  CHECK_STATUS(datamunge_nn_shape_concat_extend(a, b, 1, &extent), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "concat: shapes [2, 3] and [4, 3] differ off the concat axis");
  CHECK_STATUS(datamunge_nn_shape_stack_match(a, b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stack: shapes [2, 3] and [4, 3] differ");

  int64_t lengths[3], starts[3];
  CHECK_OK(datamunge_nn_shape_split(
      7, (datamunge_nn_ShapeSpan){(int64_t[]){2, -1, 2}, 3}, lengths, starts));
  CHECK(lengths[0] == 2 && lengths[1] == 3 && lengths[2] == 2);
  CHECK(starts[0] == 0 && starts[1] == 2 && starts[2] == 5);
  CHECK_STATUS(
      datamunge_nn_shape_split(7, (datamunge_nn_ShapeSpan){(int64_t[]){2, 1}, 2}, lengths, starts),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "split: sizes [2, 1] do not add up to 7");
  CHECK_OK(datamunge_nn_shape_equal_split(0, 2, &extent));
  CHECK(extent == 0);

  int64_t expanded[4], broadcast[4], result[2];
  CHECK_OK(datamunge_nn_shape_tile(
      a, (datamunge_nn_ShapeSpan){(int64_t[]){3, 0}, 2}, expanded, broadcast, result));
  CHECK(expanded[0] == 1 && expanded[1] == 2 && expanded[2] == 1 && expanded[3] == 3);
  CHECK(broadcast[0] == 3 && broadcast[1] == 2 && broadcast[2] == 0 && broadcast[3] == 3);
  CHECK(result[0] == 6 && result[1] == 0);
  CHECK_OK(datamunge_nn_shape_repeat(a, 3, 0, expanded, broadcast, result));
  CHECK(expanded[0] == 2 && expanded[1] == 1 && expanded[2] == 3);
  CHECK(
      broadcast[0] == 2 && broadcast[1] == 3 && broadcast[2] == 3 && result[0] == 6 &&
      result[1] == 3);
  CHECK_STATUS(
      datamunge_nn_shape_repeat(a, INT64_MAX, 0, expanded, broadcast, result), DATAMUNGE_OVERFLOW);

  CHECK_OK(datamunge_nn_shape_pad_axis(4, 3, 2, &extent));
  CHECK(extent == 9);
  CHECK_STATUS(datamunge_nn_shape_pad_axis(INT64_MAX, 1, 0, &extent), DATAMUNGE_OVERFLOW);
  size_t  count;
  int64_t indices[8];
  CHECK_OK(datamunge_nn_shape_mirror_indices(4, 2, 2, true, indices, &count));
  CHECK(count == 8);
  const int64_t reflected[] = {2, 1, 0, 1, 2, 3, 2, 1};
  CHECK(memcmp(indices, reflected, sizeof(reflected)) == 0);
  CHECK_OK(datamunge_nn_shape_mirror_indices(4, 2, 2, false, indices, &count));
  const int64_t symmetric[] = {1, 0, 0, 1, 2, 3, 3, 2};
  CHECK(memcmp(indices, symmetric, sizeof(symmetric)) == 0);
  CHECK_STATUS(
      datamunge_nn_shape_mirror_indices(4, 0, 4, true, NULL, &count), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  int64_t count, out[3];
  CHECK_OK(datamunge_nn_shape_numel(NULL, 0, &count));
  CHECK(count == 1);
  const int64_t empty[] = {INT64_MAX, 2, 0};
  CHECK_OK(datamunge_nn_shape_numel(empty, 3, &count));
  CHECK(count == 0);
  CHECK_STATUS(datamunge_nn_shape_numel(empty, 2, &count), DATAMUNGE_OVERFLOW);
  const int64_t negative[] = {0, -1};
  CHECK_STATUS(datamunge_nn_shape_numel(negative, 2, &count), DATAMUNGE_INVALID_ARGUMENT);
  const int64_t empty_shape[] = {2, 0, 3};
  CHECK_OK(datamunge_nn_contiguous_strides(empty_shape, 3, out));
  CHECK(out[0] == 3 && out[1] == 3 && out[2] == 1);
  CHECK(!datamunge_nn_shape_is_contiguous(empty_shape, out, 3));
  CHECK(datamunge_nn_shape_is_contiguous(empty_shape, (int64_t[]){0, 3, 1}, 3));
  CHECK(datamunge_nn_shape_is_contiguous((int64_t[]){2, 1, 3}, (int64_t[]){3, -37, 1}, 3));
  CHECK_STATUS(datamunge_nn_contiguous_strides(empty, 3, out), DATAMUNGE_OVERFLOW);

  CHECK_OK(datamunge_nn_broadcast_shapes((int64_t[]){2, 1}, 2, (int64_t[]){3}, 1, out));
  CHECK(out[0] == 2 && out[1] == 3);
  CHECK_OK(datamunge_nn_broadcast_shapes((int64_t[]){2, 0}, 2, (int64_t[]){1}, 1, out));
  CHECK(out[0] == 2 && out[1] == 0);
  CHECK_STATUS(
      datamunge_nn_broadcast_shapes((int64_t[]){3}, 1, (int64_t[]){0}, 1, out),
      DATAMUNGE_INVALID_ARGUMENT);

  const int64_t shape[] = {2, 1, 3}, flat[] = {6, 1}, dense[] = {3, 19, 1};
  bool          compatible;
  CHECK_OK(datamunge_nn_view_strides(shape, dense, 3, flat, 2, out, &compatible));
  CHECK(compatible && out[0] == 1 && out[1] == 1);
  CHECK_OK(datamunge_nn_view_strides(shape, (int64_t[]){-6, 77, -2}, 3, flat, 2, out, &compatible));
  CHECK(compatible && out[0] == -2 && out[1] == -2);
  CHECK_OK(datamunge_nn_view_strides(shape, (int64_t[]){0, 77, 0}, 3, flat, 2, out, &compatible));
  CHECK(compatible && out[0] == 0 && out[1] == 0);
  CHECK_OK(datamunge_nn_view_strides(shape, (int64_t[]){1, 77, 2}, 3, flat, 2, out, &compatible));
  CHECK(!compatible);
  CHECK_STATUS(
      datamunge_nn_view_strides(shape, dense, 3, (int64_t[]){5}, 1, out, &compatible),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_nn_view_strides(NULL, NULL, 0, (int64_t[]){1, 1}, 2, out, &compatible));
  CHECK(compatible && out[0] == 1 && out[1] == 1);

  datamunge_nn_AxisSlice slice;
  CHECK_OK(datamunge_nn_shape_slice(5, -1, -6, -2, &slice));
  CHECK(slice.start == 4 && slice.step == -2 && slice.count == 3);
  CHECK_OK(datamunge_nn_shape_slice(5, -9, 30, 3, &slice));
  CHECK(slice.start == 0 && slice.step == 3 && slice.count == 2);
  CHECK_OK(datamunge_nn_shape_slice(0, -1, -8, -1, &slice));
  CHECK(slice.start == -1 && slice.count == 0);
  CHECK_OK(datamunge_nn_shape_slice(INT64_MAX, INT64_MIN, INT64_MAX, INT64_MAX, &slice));
  CHECK(slice.start == 0 && slice.count == 1);
  CHECK_OK(datamunge_nn_shape_slice(INT64_MAX, INT64_MAX, INT64_MIN, INT64_MIN, &slice));
  CHECK(slice.start == INT64_MAX - 1 && slice.count == 1);
  CHECK_STATUS(datamunge_nn_shape_slice(4, 0, 2, 0, &slice), DATAMUNGE_INVALID_ARGUMENT);
  int64_t                      sliced_shape[] = {5, 3}, sliced_strides[] = {3, 1}, offset = 0;
  const datamunge_nn_AxisSlice slices[] = {{4, -2, 3}, {1, 1, 2}};
  CHECK_OK(datamunge_nn_slice_layout(sliced_shape, sliced_strides, slices, 2, &offset));
  CHECK(offset == 13 && sliced_strides[0] == -6 && sliced_strides[1] == 1);
  CHECK(sliced_shape[0] == 3 && sliced_shape[1] == 2);
  CHECK_OK(datamunge_nn_slice_layout(
      sliced_shape, sliced_strides, (datamunge_nn_AxisSlice[]){{0, INT64_MIN, 1}}, 1, &offset));
  CHECK(offset == 13 && sliced_shape[0] == 1 && sliced_strides[0] == -6);
  CHECK_STATUS(
      datamunge_nn_slice_layout(
          sliced_shape, sliced_strides, (datamunge_nn_AxisSlice[]){{0, 1, 2}}, 1, &offset),
      DATAMUNGE_INVALID_ARGUMENT);
  dimensions();
  axes_and_slices();
  combined_layouts();
  return check_finish();
}
