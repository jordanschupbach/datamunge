/** @file shape.c
 *  @brief Tensor shape, stride and slice calculations. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "shape_impl.h"

datamunge_status datamunge_nn_shape_numel(const int64_t* shape, size_t rank, int64_t* out) {
  if ((!shape && rank) || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shape_numel: missing shape or result");
  return datamunge_nn_shape_numel_inline(shape, rank, out);
}

datamunge_status datamunge_nn_contiguous_strides(const int64_t* shape, size_t rank, int64_t* out) {
  if (rank && (!shape || !out))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "contiguous_strides: missing shape or result");
  return datamunge_nn_contiguous_strides_inline(shape, rank, out);
}

bool datamunge_nn_shape_is_contiguous(const int64_t* shape, const int64_t* strides, size_t rank) {
  if (rank && (!shape || !strides))
    return false;
  return datamunge_nn_shape_is_contiguous_inline(shape, strides, rank, true);
}

datamunge_status datamunge_nn_broadcast_shapes(
    const int64_t* a,
    size_t         a_rank,
    const int64_t* b,
    size_t         b_rank,
    int64_t*       out) {
  const size_t rank = a_rank > b_rank ? a_rank : b_rank;
  if ((!a && a_rank) || (!b && b_rank) || (!out && rank))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "broadcast_shapes: missing input or result");
  return datamunge_nn_broadcast_shapes_inline(a, a_rank, b, b_rank, out);
}

/** @brief Multiply a signed stride by a positive axis length. */
static bool scale_stride(int64_t stride, int64_t dimension, int64_t* out) {
  if (stride > INT64_MAX / dimension || stride < INT64_MIN / dimension)
    return false;
  *out = stride * dimension;
  return true;
}

/** @brief Find the next axis whose stride affects the memory address. */
static size_t next_view_axis(const int64_t* shape, size_t rank, size_t axis) {
  while (axis < rank && shape[axis] == 1)
    ++axis;
  return axis;
}

datamunge_status datamunge_nn_view_strides(
    const int64_t* shape,
    const int64_t* strides,
    size_t         rank,
    const int64_t* new_shape,
    size_t         new_rank,
    int64_t*       out,
    bool*          compatible) {
  if ((rank && !strides) || (new_rank && !out) || !compatible)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "view_strides: missing strides or result");
  int64_t count, new_count;
  DATAMUNGE_TRY(datamunge_nn_shape_numel(shape, rank, &count));
  DATAMUNGE_TRY(datamunge_nn_shape_numel(new_shape, new_rank, &new_count));
  if (count != new_count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "view_strides: unequal element counts");
  *compatible = false;
  if (!count) {
    DATAMUNGE_TRY(datamunge_nn_contiguous_strides(new_shape, new_rank, out));
    *compatible = true;
    return DATAMUNGE_OK;
  }

  size_t old_axis = next_view_axis(shape, rank, 0), first = 0;
  while (old_axis < rank && first < new_rank) {
    size_t  last        = first;
    int64_t old_product = shape[old_axis], new_product = new_shape[last];
    while (new_product != old_product) {
      if (new_product < old_product) {
        new_product *= new_shape[++last];
      } else {
        const size_t next = next_view_axis(shape, rank, old_axis + 1);
        int64_t      contiguous;
        if (!scale_stride(strides[next], shape[next], &contiguous) ||
            strides[old_axis] != contiguous)
          return DATAMUNGE_OK;
        old_axis = next;
        old_product *= shape[old_axis];
      }
    }
    out[last] = strides[old_axis];
    for (size_t i = last; i > first; --i)
      if (!scale_stride(out[i], new_shape[i], &out[i - 1]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "view_strides: tensor stride overflow");
    old_axis = next_view_axis(shape, rank, old_axis + 1);
    first    = last + 1;
  }
  const int64_t last_stride = first ? out[first - 1] : 1;
  for (size_t i = first; i < new_rank; ++i)
    out[i] = last_stride;
  *compatible = true;
  return DATAMUNGE_OK;
}

/** @brief Convert a signed index to a clipped bound for the selected traversal direction. */
static int64_t clip(int64_t value, int64_t size, int64_t low, int64_t high) {
  if (value < 0)
    value += size;
  return value < low ? low : value > high ? high : value;
}

/** @brief Absolute magnitude of a signed index, including INT64_MIN. */
static uint64_t magnitude(int64_t value) {
  return value >= 0 ? (uint64_t)value : 0 - (uint64_t)value;
}

datamunge_status datamunge_nn_shape_slice(
    int64_t                 size,
    int64_t                 start,
    int64_t                 stop,
    int64_t                 step,
    datamunge_nn_AxisSlice* out) {
  if (!step)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: step must be nonzero");
  if (size < 0 || !out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "slice: invalid axis size or missing result");
  const int64_t  low      = step > 0 ? 0 : -1;
  const int64_t  high     = step > 0 ? size : size - 1;
  const int64_t  first    = clip(start, size, low, high);
  const int64_t  end      = clip(stop, size, low, high);
  const int64_t  distance = step > 0 ? end - first : first - end;
  const uint64_t width    = magnitude(step);
  const int64_t  count    = distance > 0 ? 1 + (int64_t)((uint64_t)(distance - 1) / width) : 0;
  *out                    = (datamunge_nn_AxisSlice){first, step, count};
  return DATAMUNGE_OK;
}

/** @brief Multiply signed strides without signed integer overflow. */
static bool multiply_strides(int64_t stride, int64_t step, int64_t* out) {
  if (step > 0)
    return scale_stride(stride, step, out);
  const bool     negative = stride > 0;
  const uint64_t limit    = (uint64_t)INT64_MAX + negative;
  const uint64_t left = magnitude(stride), right = magnitude(step);
  if (left > limit / right)
    return false;
  const uint64_t product = left * right;
  *out                   = product > (uint64_t)INT64_MAX ? INT64_MIN
                           : negative                    ? -(int64_t)product
                                                         : (int64_t)product;
  return true;
}

datamunge_status datamunge_nn_slice_layout(
    int64_t*                      shape,
    int64_t*                      strides,
    const datamunge_nn_AxisSlice* slices,
    size_t                        count,
    int64_t*                      offset) {
  if ((count && (!shape || !strides || !slices)) || !offset)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: missing layout storage");
  int64_t position = *offset;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_AxisSlice slice = slices[i];
    if (shape[i] < 0 || slice.count < 0 || !slice.step)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: invalid extent or step");
    const int64_t stride = strides[i];
    if (slice.count > 0) {
      if (slice.start < 0 || slice.start >= shape[i])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: start out of range");
      const int64_t available = slice.step > 0 ? shape[i] - 1 - slice.start : slice.start;
      if ((uint64_t)(slice.count - 1) > (uint64_t)available / magnitude(slice.step))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: end out of range");
      int64_t delta = 0;
      if ((slice.start && !scale_stride(stride, slice.start, &delta)) ||
          (delta > 0 && position > INT64_MAX - delta) ||
          (delta < 0 && position < INT64_MIN - delta))
        return datamunge_error(DATAMUNGE_OVERFLOW, "slice: tensor offset overflow");
      position += delta;
    }
    if (!multiply_strides(stride, slice.step, &strides[i]) && slice.count > 1)
      return datamunge_error(DATAMUNGE_OVERFLOW, "slice: tensor stride overflow");
    shape[i] = slice.count;
  }
  *offset = position;
  return DATAMUNGE_OK;
}

/** @brief Recognize a readable vector of signed dimensions. */
static bool shape_span_valid(datamunge_nn_ShapeSpan shape) {
  return (!shape.rank || shape.dims) && shape.rank <= SIZE_MAX / sizeof(*shape.dims);
}

/** @brief Append dimensions in the legacy shape diagnostics format. */
void datamunge_nn_shape_append_text(datamunge_text_buffer* message, datamunge_nn_ShapeSpan shape) {
  datamunge_text_append(message, datamunge_text_of("["));
  for (size_t i = 0; i < shape.rank; ++i)
    datamunge_text_appendf(message, "%s%" PRId64, i ? ", " : "", shape.dims[i]);
  datamunge_text_append(message, datamunge_text_of("]"));
}

/** @brief Publish a formatted invalid-argument diagnostic, preserving allocation errors. */
datamunge_status datamunge_nn_shape_message(datamunge_text_buffer* message) {
  char* text;
  DATAMUNGE_TRY(datamunge_text_take(message, &text));
  const datamunge_status status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", text);
  datamunge_free(text);
  return status;
}

/** @brief Report an error followed by shape text. */
static datamunge_status one_shape_error(const char* prefix, datamunge_nn_ShapeSpan shape) {
  datamunge_text_buffer message = {0};
  datamunge_text_append(&message, datamunge_text_of(prefix));
  datamunge_nn_shape_append_text(&message, shape);
  return datamunge_nn_shape_message(&message);
}

/** @brief Report a failure involving two shapes. */
static datamunge_status two_shape_error(
    const char*            prefix,
    datamunge_nn_ShapeSpan a,
    const char*            between,
    datamunge_nn_ShapeSpan b) {
  datamunge_text_buffer message = {0};
  datamunge_text_append(&message, datamunge_text_of(prefix));
  datamunge_nn_shape_append_text(&message, a);
  datamunge_text_append(&message, datamunge_text_of(between));
  datamunge_nn_shape_append_text(&message, b);
  return datamunge_nn_shape_message(&message);
}

datamunge_status
datamunge_nn_shape_axis(int64_t axis, size_t rank, const char* operation, size_t* out) {
  if (!operation || !out || rank > INT64_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "shape: invalid axis request");
  return datamunge_nn_shape_axis_inline(axis, rank, operation, out);
}

/** @brief Scan a reshape request for inference, a zero dimension, and the known product. */
static datamunge_status
reshape_request(datamunge_nn_ShapeSpan request, size_t* inferred, int64_t* known) {
  *inferred     = SIZE_MAX;
  *known        = 1;
  bool overflow = false;
  for (size_t i = 0; i < request.rank; ++i) {
    const int64_t dim = request.dims[i];
    if (dim == -1) {
      if (*inferred != SIZE_MAX)
        return one_shape_error("reshape: more than one -1 in ", request);
      *inferred = i;
    } else if (dim < 0) {
      return one_shape_error("reshape: bad dimension in ", request);
    } else if (!dim) {
      *known   = 0;
      overflow = false;
    } else if (*known > INT64_MAX / dim) {
      overflow = true;
    } else {
      *known *= dim;
    }
  }
  return overflow ? datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow")
                  : DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_resolve_reshape(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan request,
    int64_t*               out) {
  if (!shape_span_valid(source) || !shape_span_valid(request) || (request.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reshape: missing dimensions or output");
  size_t  inferred;
  int64_t known = 0, elements = 0;
  DATAMUNGE_TRY(reshape_request(request, &inferred, &known));
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(source.dims, source.rank, &elements));
  if (inferred != SIZE_MAX) {
    if (!known || elements % known)
      return two_shape_error("reshape: cannot infer -1 reshaping ", source, " to ", request);
  } else if (known != elements) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(&message, datamunge_text_of("reshape: cannot reshape "));
    datamunge_nn_shape_append_text(&message, source);
    datamunge_text_appendf(&message, " (%" PRId64 " elements) to ", elements);
    datamunge_nn_shape_append_text(&message, request);
    return datamunge_nn_shape_message(&message);
  }
  if (request.rank)
    memcpy(out, request.dims, request.rank * sizeof(*out));
  if (inferred != SIZE_MAX)
    out[inferred] = elements / known;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_sum_axes(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan target,
    int64_t*               axes,
    size_t*                count) {
  if (!shape_span_valid(source) || !shape_span_valid(target) || (source.rank && !axes) ||
      source.rank > INT64_MAX || !count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sum_to: missing dimensions or output");
  if (target.rank > source.rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sum_to: target has higher rank");
  const size_t lead    = source.rank - target.rank;
  size_t       written = 0;
  for (size_t i = 0; i < source.rank; ++i) {
    const int64_t dim = source.dims[i];
    if (i < lead || (target.dims[i - lead] == 1 && dim != 1))
      axes[written++] = (int64_t)i;
    else if (target.dims[i - lead] != dim)
      return two_shape_error("sum_to: cannot reduce ", source, " to ", target);
  }
  *count = written;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_broadcast_to(
    datamunge_nn_ShapeSpan source,
    const int64_t*         strides,
    datamunge_nn_ShapeSpan target,
    int64_t*               out) {
  if (!shape_span_valid(source) || !shape_span_valid(target) || (source.rank && !strides) ||
      (target.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "broadcast_to: missing layout buffers");
  const size_t rank        = source.rank > target.rank ? source.rank : target.rank;
  const size_t source_lead = rank - source.rank, target_lead = rank - target.rank;
  bool         exact = target_lead == 0;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t a = i < source_lead ? 1 : source.dims[i - source_lead];
    const int64_t b = i < target_lead ? 1 : target.dims[i - target_lead];
    if (a != b && a != 1 && b != 1)
      return two_shape_error("cannot broadcast shapes ", source, " and ", target);
    exact = exact && (a == 1 || a == b);
  }
  if (!exact)
    return two_shape_error("broadcast_to: cannot broadcast ", source, " to ", target);
  datamunge_nn_shape_broadcast_strides_inline(source, strides, target.rank, out);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_shape_expand(datamunge_nn_ShapeSpan source, int64_t axis, int64_t* out) {
  if (!shape_span_valid(source) || source.rank >= INT64_MAX || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expand_dims: missing dimensions or output");
  size_t position = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axis, source.rank + 1, "expand_dims", &position));
  if (position)
    memcpy(out, source.dims, position * sizeof(*out));
  out[position] = 1;
  if (position < source.rank)
    memcpy(out + position + 1, source.dims + position, (source.rank - position) * sizeof(*out));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_squeeze(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan axes,
    int64_t*               out,
    size_t*                count) {
  if (!shape_span_valid(source) || !shape_span_valid(axes) || (source.rank && !out) ||
      source.rank > INT64_MAX || !count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "squeeze: missing dimensions or output");
  size_t written = 0;
  if (!axes.rank) {
    for (size_t i = 0; i < source.rank; ++i)
      if (source.dims[i] != 1)
        out[written++] = source.dims[i];
    *count = written;
    return DATAMUNGE_OK;
  }
  if (source.rank)
    memset(out, 0, source.rank * sizeof(*out));
  bool repeated = false;
  for (size_t i = 0; i < axes.rank; ++i) {
    size_t axis = 0;
    DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axes.dims[i], source.rank, "squeeze", &axis));
    repeated  = repeated || out[axis] != 0;
    out[axis] = 1;
  }
  if (repeated)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "squeeze: repeated axis");
  for (size_t i = 0; i < source.rank; ++i) {
    if (!out[i]) {
      out[written++] = source.dims[i];
    } else if (source.dims[i] != 1) {
      datamunge_text_buffer message = {0};
      datamunge_text_appendf(&message, "squeeze: axis %zu of ", i);
      datamunge_nn_shape_append_text(&message, source);
      datamunge_text_append(&message, datamunge_text_of(" is not size 1"));
      return datamunge_nn_shape_message(&message);
    }
  }
  *count = written;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_transpose(
    datamunge_nn_ShapeSpan source,
    const int64_t*         strides,
    datamunge_nn_ShapeSpan permutation,
    int64_t*               out_shape,
    int64_t*               out_strides,
    int64_t*               inverse) {
  const size_t rank = source.rank;
  if (!shape_span_valid(source) || !shape_span_valid(permutation) || rank > INT64_MAX ||
      (rank && (!strides || !out_shape || !out_strides || !inverse)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "transpose: missing layout buffers");
  if (permutation.rank && permutation.rank != rank)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "transpose: permutation has %zu axes for rank %zu",
        permutation.rank,
        rank);
  if (permutation.rank)
    for (size_t i = 0; i < rank; ++i)
      inverse[i] = -1;
  for (size_t i = 0; i < rank; ++i) {
    size_t axis = rank - i - 1;
    if (permutation.rank) {
      DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(permutation.dims[i], rank, "transpose", &axis));
      if (inverse[axis] != -1)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "transpose: repeated axis");
    }
    inverse[axis]  = (int64_t)i;
    out_shape[i]   = source.dims[axis];
    out_strides[i] = strides[axis];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_swap_axes(size_t rank, int64_t a, int64_t b, int64_t* out) {
  if (rank > INT64_MAX || (rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "swapaxes: invalid rank or missing result");
  size_t first = 0, second = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(b, rank, "swapaxes", &second));
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(a, rank, "swapaxes", &first));
  for (size_t i = 0; i < rank; ++i)
    out[i] = (int64_t)i;
  out[first]  = (int64_t)second;
  out[second] = (int64_t)first;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_full_slices(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_AxisSlice* out) {
  if (!shape_span_valid(source) || (source.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: missing dimensions or result");
  datamunge_nn_shape_full_slices_inline(source, out);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_slices(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  begin,
    datamunge_nn_ShapeSpan  size,
    datamunge_nn_AxisSlice* out) {
  if (!shape_span_valid(source) || !shape_span_valid(begin) || !shape_span_valid(size) ||
      (source.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: missing dimensions or result");
  if (source.rank != begin.rank || begin.rank != size.rank)
    return one_shape_error("slice: begin and size need one entry per axis of ", source);
  for (size_t i = 0; i < source.rank; ++i) {
    const int64_t n = source.dims[i], start = begin.dims[i], length = size.dims[i];
    if (start < 0 || start > n || length < -1 || (length >= 0 && length > n - start)) {
      datamunge_text_buffer message = {0};
      datamunge_text_append(&message, datamunge_text_of("slice: begin "));
      datamunge_nn_shape_append_text(&message, begin);
      datamunge_text_append(&message, datamunge_text_of(" size "));
      datamunge_nn_shape_append_text(&message, size);
      datamunge_text_append(&message, datamunge_text_of(" out of range for "));
      datamunge_nn_shape_append_text(&message, source);
      return datamunge_nn_shape_message(&message);
    }
    out[i] = (datamunge_nn_AxisSlice){start, 1, length == -1 ? n - start : length};
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_slice_axis(
    datamunge_nn_ShapeSpan  source,
    int64_t                 axis,
    int64_t                 start,
    int64_t                 stop,
    int64_t                 step,
    datamunge_nn_AxisSlice* out) {
  if (!shape_span_valid(source) || source.rank > INT64_MAX || (source.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice_axis: missing dimensions or result");
  size_t position = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axis, source.rank, "slice_axis", &position));
  datamunge_nn_shape_full_slices_inline(source, out);
  return datamunge_nn_shape_slice(source.dims[position], start, stop, step, &out[position]);
}

datamunge_status datamunge_nn_shape_strided_slices(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  begin,
    datamunge_nn_ShapeSpan  end,
    datamunge_nn_ShapeSpan  steps,
    datamunge_nn_AxisSlice* out) {
  if (!shape_span_valid(source) || !shape_span_valid(begin) || !shape_span_valid(end) ||
      !shape_span_valid(steps) || (source.rank && !out))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "strided_slice: missing dimensions or result");
  if (begin.rank != end.rank || (steps.rank && steps.rank != begin.rank) ||
      begin.rank > source.rank)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "strided_slice: begin/end/strides lengths do not match");
  for (size_t i = 0; i < begin.rank; ++i) {
    const int64_t step = steps.rank ? steps.dims[i] : 1;
    DATAMUNGE_TRY(
        datamunge_nn_shape_slice(source.dims[i], begin.dims[i], end.dims[i], step, &out[i]));
  }
  for (size_t i = begin.rank; i < source.rank; ++i)
    out[i] = (datamunge_nn_AxisSlice){0, 1, source.dims[i]};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_select(
    datamunge_nn_ShapeSpan  source,
    int64_t                 axis,
    int64_t                 index,
    datamunge_nn_AxisSlice* out,
    size_t*                 normalized) {
  if (!shape_span_valid(source) || source.rank > INT64_MAX || (source.rank && !out) || !normalized)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "select: missing dimensions or result");
  size_t position = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axis, source.rank, "select", &position));
  const int64_t size = source.dims[position];
  if (size < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "select: negative axis size");
  const int64_t i = index < 0 ? index + size : index;
  if (i < 0 || i >= size)
    return datamunge_error(
        DATAMUNGE_OUT_OF_RANGE,
        "select: index %" PRId64 " out of range for axis of size %" PRId64,
        index,
        size);
  datamunge_nn_shape_full_slices_inline(source, out);
  out[position] = (datamunge_nn_AxisSlice){i, 1, 1};
  *normalized   = position;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_reverse(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_ShapeSpan  axes,
    datamunge_nn_AxisSlice* out) {
  if (!shape_span_valid(source) || !shape_span_valid(axes) || source.rank > INT64_MAX ||
      (source.rank && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reverse: missing dimensions or result");
  datamunge_nn_shape_full_slices_inline(source, out);
  bool repeated = false;
  for (size_t i = 0; i < axes.rank; ++i) {
    size_t axis = 0;
    DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axes.dims[i], source.rank, "reverse", &axis));
    const int64_t n = source.dims[axis];
    if (n < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reverse: negative axis size");
    repeated  = repeated || out[axis].step == -1;
    out[axis] = (datamunge_nn_AxisSlice){n - 1, -1, n};
  }
  return repeated ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reverse: repeated axis")
                  : DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_concat_extend(
    datamunge_nn_ShapeSpan first,
    datamunge_nn_ShapeSpan next,
    size_t                 axis,
    int64_t*               extent) {
  if (!shape_span_valid(first) || !shape_span_valid(next) || axis >= first.rank || !extent)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "concat: invalid dimensions or axis");
  if (first.rank != next.rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "concat: rank mismatch");
  for (size_t i = 0; i < first.rank; ++i)
    if (i != axis && first.dims[i] != next.dims[i]) {
      datamunge_text_buffer message = {0};
      datamunge_text_append(&message, datamunge_text_of("concat: shapes "));
      datamunge_nn_shape_append_text(&message, first);
      datamunge_text_append(&message, datamunge_text_of(" and "));
      datamunge_nn_shape_append_text(&message, next);
      datamunge_text_append(&message, datamunge_text_of(" differ off the concat axis"));
      return datamunge_nn_shape_message(&message);
    }
  const int64_t more = next.dims[axis];
  if (more < 0 || *extent < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "concat: negative axis extent");
  if (*extent > INT64_MAX - more)
    return datamunge_error(DATAMUNGE_OVERFLOW, "concat: axis extent overflow");
  *extent += more;
  return DATAMUNGE_OK;
}

/** @brief Report a split request whose specified lengths do not match the input. */
static datamunge_status split_size_error(datamunge_nn_ShapeSpan requested, int64_t extent) {
  datamunge_text_buffer message = {0};
  datamunge_text_append(&message, datamunge_text_of("split: sizes "));
  datamunge_nn_shape_append_text(&message, requested);
  datamunge_text_appendf(&message, " do not add up to %" PRId64, extent);
  return datamunge_nn_shape_message(&message);
}

datamunge_status datamunge_nn_shape_split(
    int64_t                extent,
    datamunge_nn_ShapeSpan requested,
    int64_t*               lengths,
    int64_t*               starts) {
  if (!shape_span_valid(requested) || extent < 0 || (requested.rank && !lengths))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "split: invalid extent or buffers");
  int64_t known = 0;
  size_t  infer = SIZE_MAX;
  for (size_t i = 0; i < requested.rank; ++i) {
    const int64_t n = requested.dims[i];
    if (n == -1) {
      if (infer != SIZE_MAX)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "split: more than one -1 size");
      infer = i;
      continue;
    }
    if ((n > 0 && known > INT64_MAX - n) || (n < 0 && known < INT64_MIN - n))
      return datamunge_error(DATAMUNGE_OVERFLOW, "split: sum of sizes overflow");
    known += n;
  }
  if (infer == SIZE_MAX && known != extent)
    return split_size_error(requested, extent);
  if (infer != SIZE_MAX && (known < 0 && extent > INT64_MAX + known))
    return datamunge_error(DATAMUNGE_OVERFLOW, "split: inferred size overflow");
  int64_t at = 0;
  for (size_t i = 0; i < requested.rank; ++i) {
    const int64_t length = i == infer ? extent - known : requested.dims[i];
    if (length < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "slice: invalid extent or step");
    if (length > extent - at)
      return split_size_error(requested, extent);
    lengths[i] = length;
    if (starts)
      starts[i] = at;
    at += length;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_equal_split(int64_t extent, int64_t count, int64_t* out) {
  if (extent < 0 || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "split: invalid extent or missing result");
  if (count <= 0 || extent % count)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "split: axis of size %" PRId64 " does not split into %" PRId64 " equal parts",
        extent,
        count);
  *out = extent / count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_stack_match(
    datamunge_nn_ShapeSpan first,
    datamunge_nn_ShapeSpan next) {
  if (!shape_span_valid(first) || !shape_span_valid(next))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "stack: missing dimensions");
  if (first.rank != next.rank ||
      (first.rank && memcmp(first.dims, next.dims, first.rank * sizeof(*first.dims)))) {
    datamunge_text_buffer message = {0};
    datamunge_text_append(&message, datamunge_text_of("stack: shapes "));
    datamunge_nn_shape_append_text(&message, first);
    datamunge_text_append(&message, datamunge_text_of(" and "));
    datamunge_nn_shape_append_text(&message, next);
    datamunge_text_append(&message, datamunge_text_of(" differ"));
    return datamunge_nn_shape_message(&message);
  }
  return DATAMUNGE_OK;
}

/** @brief Multiply an axis size by a repeat count, including zero and invalid signed requests. */
static bool repeated_extent(int64_t size, int64_t repeats, int64_t* out) {
  if (repeats)
    return multiply_strides(size, repeats, out);
  *out = 0;
  return true;
}

datamunge_status datamunge_nn_shape_tile(
    datamunge_nn_ShapeSpan source,
    datamunge_nn_ShapeSpan multiples,
    int64_t*               expanded,
    int64_t*               broadcast,
    int64_t*               result) {
  if (!shape_span_valid(source) || !shape_span_valid(multiples) ||
      (source.rank && (!expanded || !broadcast || !result)) || source.rank > SIZE_MAX / 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tile: missing dimensions or output");
  if (source.rank != multiples.rank)
    return one_shape_error("tile: need one multiple per axis of ", source);
  for (size_t i = 0; i < source.rank; ++i) {
    const int64_t size = source.dims[i], copies = multiples.dims[i];
    if (!repeated_extent(size, copies, &result[i]))
      return datamunge_error(DATAMUNGE_OVERFLOW, "tile: axis extent overflow");
    expanded[2 * i]     = 1;
    broadcast[2 * i]    = copies;
    expanded[2 * i + 1] = broadcast[2 * i + 1] = size;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_repeat(
    datamunge_nn_ShapeSpan source,
    int64_t                repeats,
    int64_t                axis,
    int64_t*               expanded,
    int64_t*               broadcast,
    int64_t*               result) {
  if (!shape_span_valid(source) || source.rank > INT64_MAX || !expanded || !broadcast ||
      (source.rank && !result))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "repeat: missing dimensions or output");
  size_t position = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axis, source.rank, "repeat", &position));
  for (size_t i = 0, j = 0; i < source.rank; ++i) {
    expanded[j] = broadcast[j] = result[i] = source.dims[i];
    ++j;
    if (i == position) {
      expanded[j]    = 1;
      broadcast[j++] = repeats;
      if (!repeated_extent(source.dims[i], repeats, &result[i]))
        return datamunge_error(DATAMUNGE_OVERFLOW, "repeat: axis extent overflow");
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_shape_pad_axis(int64_t extent, int64_t before, int64_t after, int64_t* out) {
  if (before < 0 || after < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pad: negative padding");
  if (extent < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pad: negative axis extent");
  if (out) {
    if (before > INT64_MAX - extent || after > INT64_MAX - extent - before)
      return datamunge_error(DATAMUNGE_OVERFLOW, "pad: axis extent overflow");
    *out = extent + before + after;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_shape_mirror_indices(
    int64_t  extent,
    int64_t  before,
    int64_t  after,
    bool     reflect,
    int64_t* indices,
    size_t*  count) {
  if (!count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "pad: missing mirror result size");
  int64_t padded = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_pad_axis(extent, before, after, &padded));
  const int64_t limit = reflect ? extent - 1 : extent;
  if ((before || after) && (before > limit || after > limit))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "pad: mirror padding larger than the axis allows");
  if ((uint64_t)padded > SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "pad: mirror index count overflow");
  if (indices)
    for (int64_t i = 0; i < padded; ++i) {
      const int64_t k = i - before;
      if (k < 0)
        indices[i] = reflect ? -k : -k - 1;
      else if (k >= extent)
        indices[i] = extent - (k - extent) - (reflect ? 2 : 1);
      else
        indices[i] = k;
    }
  *count = (size_t)padded;
  return DATAMUNGE_OK;
}
