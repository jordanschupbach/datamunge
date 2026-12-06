/** @file views.c
 *  @brief Sliding-window view layout and its transpose operation. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/parallel.h>
#include <datamunge/nn/views.h>
#include <string.h>

#include "host_storage_impl.h"
#include "shape_impl.h"

/** @brief Check the axis and window parameters before forming a layout. */
static datamunge_status validate_window(
    const int64_t* shape, size_t rank, size_t axis, int64_t size, int64_t step) {
  if (!shape || axis >= rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: invalid axis or shape");
  if (size < 1 || size > shape[axis])
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: size outside the axis extent");
  if (step < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: step must be at least 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_window_layout(
    const int64_t* shape, const int64_t* strides, size_t rank, size_t axis, int64_t size,
    int64_t step, int64_t* out_shape, int64_t* out_strides) {
  DATAMUNGE_TRY(validate_window(shape, rank, axis, size, step));
  if (!strides || !out_shape || !out_strides)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: missing layout buffer");
  if (rank >= SIZE_MAX / sizeof *shape)
    return datamunge_error(DATAMUNGE_OVERFLOW, "sliding_window: rank exceeds layout capacity");
  for (size_t i = 0; i < rank; ++i)
    if (shape[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative tensor dimension");
  if (strides[axis] < INT64_MIN / step || strides[axis] > INT64_MAX / step)
    return datamunge_error(DATAMUNGE_OVERFLOW, "sliding_window: tensor stride overflow");
  memcpy(out_shape, shape, rank * sizeof *shape);
  memcpy(out_strides, strides, rank * sizeof *strides);
  out_shape[axis] = (shape[axis] - size) / step + 1;
  out_strides[axis] = strides[axis] * step;
  out_shape[rank] = size;
  out_strides[rank] = strides[axis];
  return DATAMUNGE_OK;
}

/** @brief Inverse-window schedule partitioned over distinct packed destination rows. */
typedef struct WindowGrad {
  const void* input;
  void* output;
  datamunge_nn_HostLayout source;
  const int64_t* shape;
  size_t rank, axis, axis_size, width, inner, source_inner_step;
  size_t last_start, size, step;
  datamunge_nn_HostRow add;
} WindowGrad;

/** @brief Find a constant source stride across the dimensions after the window axis. */
static bool collapsed_suffix(const WindowGrad* grad, size_t* stride) {
  size_t inner = 1;
  *stride = 1;
  for (size_t i = grad->rank; i-- > grad->axis + 1;) {
    const size_t dim = (size_t)grad->shape[i];
    if (dim == 1)
      continue;
    const size_t step = (size_t)grad->source.strides[i];
    if (inner == 1)
      *stride = step;
    else if (*stride * inner != step)
      return false;
    inner *= dim;
  }
  return true;
}

/** @brief Accumulate each output position in the original order of window offsets. */
static datamunge_status window_grad_rows(void* userdata, int64_t first, int64_t last) {
  const WindowGrad* grad = userdata;
  const size_t window_step = (size_t)grad->source.strides[grad->axis];
  const size_t offset_step = (size_t)grad->source.strides[grad->rank];
  size_t previous_outer = SIZE_MAX, source_base = 0;
  for (int64_t r = first; r < last; ++r) {
    const size_t row = (size_t)r;
    size_t outer = row / grad->axis_size;
    if (outer != previous_outer) {
      previous_outer = outer;
      source_base = (size_t)grad->source.offset;
      for (size_t j = grad->axis; j-- > 0;) {
        const size_t dim = (size_t)grad->shape[j];
        source_base += (outer % dim) * (size_t)grad->source.strides[j];
        outer /= dim;
      }
    }
    const size_t position = row % grad->axis_size;
    const size_t limit = position < grad->size ? position : grad->size - 1;
    size_t k = position > grad->last_start ? position - grad->last_start : position % grad->step;
    while (k <= limit) {
      const size_t w = (position - k) / grad->step;
      const size_t source = source_base + w * window_step + k * offset_step;
      grad->add(grad->output, grad->input, row * grad->inner * grad->width, source * grad->width,
                grad->inner, grad->width, grad->source_inner_step * grad->width);
      if (limit - k < grad->step)
        break;
      k += grad->step;
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_window_sum(
    const void* input, datamunge_nn_HostLayout source, void* output, size_t output_bytes,
    int dtype, const int64_t* shape, size_t rank, size_t axis, int64_t size, int64_t step) {
  DATAMUNGE_TRY(validate_window(shape, rank, axis, size, step));
  const size_t width = datamunge_nn_dtype_size(dtype);
  if (!width)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: unknown dtype");
  if (rank >= SIZE_MAX / (3 * sizeof(int64_t)))
    return datamunge_error(DATAMUNGE_OVERFLOW, "sliding_window: rank exceeds layout capacity");

  int64_t local[48];
  const size_t entries = 3 * (rank + 1);
  int64_t* work = entries <= sizeof local / sizeof local[0] ? local : datamunge_alloc(entries * sizeof *work);
  if (!work)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "sliding_window: gradient layout allocation");
  int64_t* windows = work;
  int64_t* target_steps = windows + rank + 1;
  int64_t* packed_source = target_steps + rank + 1;

  int64_t elements = 0;
  datamunge_status status = datamunge_nn_shape_numel_inline(shape, rank, &elements);
  if (status == DATAMUNGE_OK && elements != 0) {
    if (!input || !output)
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: missing gradient buffer");
    else if ((uint64_t)elements > output_bytes / width)
      status = datamunge_error(DATAMUNGE_OUT_OF_RANGE, "sliding_window: gradient buffer too small");
    else
      status = datamunge_nn_contiguous_strides_inline(shape, rank, target_steps);
  }
  if (status == DATAMUNGE_OK && elements != 0) {
    const int64_t axis_stride = target_steps[axis];
    if (axis_stride > INT64_MAX / step) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "sliding_window: tensor stride overflow");
    } else {
      memcpy(windows, shape, rank * sizeof *shape);
      windows[axis] = (shape[axis] - size) / step + 1;
      windows[rank] = size;
      target_steps[axis] = axis_stride * step;
      if (!source.strides) {
        status = datamunge_nn_contiguous_strides_inline(windows, rank + 1, packed_source);
        source.strides = packed_source;
      }
      size_t begin, end;
      if (status == DATAMUNGE_OK)
        status = datamunge_nn_view_interval(source, width, windows, rank + 1, &begin, &end);
      if (status == DATAMUNGE_OK && datamunge_nn_host_ranges_overlap(
          (const unsigned char*)input + begin, end - begin, output, (size_t)elements * width))
        status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sliding_window: gradient buffers overlap");
      WindowGrad grad = {
          .input = input, .output = output, .source = source, .shape = shape,
          .rank = rank, .axis = axis, .axis_size = (size_t)shape[axis],
          .width = width, .inner = (size_t)axis_stride,
          .last_start = (size_t)(windows[axis] - 1) * (size_t)step,
          .size = (size_t)size, .step = (size_t)step,
          .add = datamunge_nn_host_accumulator(dtype),
      };
      if (status == DATAMUNGE_OK && elements >= 65536 && (uint64_t)step <= SIZE_MAX && collapsed_suffix(&grad, &grad.source_inner_step)) {
        const size_t grain = 4096 / grad.inner;
        status = datamunge_nn_parallel_for(0, elements / axis_stride, grain ? (int64_t)grain : 1,
                                           window_grad_rows, &grad);
        if (work != local)
          datamunge_free(work);
        return status;
      }
      const uint64_t base = (uint64_t)source.offset;
      for (int64_t k = 0; status == DATAMUNGE_OK && k < size; ++k) {
        const uint64_t offset = base + (uint64_t)k * (uint64_t)source.strides[rank];
        if (offset > INT64_MAX) {
          status = datamunge_error(DATAMUNGE_OVERFLOW, "sliding_window: gradient offset overflow");
          break;
        }
        source.offset = (int64_t)offset;
        const datamunge_nn_HostLayout target = {output_bytes, target_steps, k * axis_stride};
        status = datamunge_nn_host_accumulate(input, source, output, target, dtype, windows, rank);
      }
    }
  }
  if (work != local)
    datamunge_free(work);
  return status;
}
