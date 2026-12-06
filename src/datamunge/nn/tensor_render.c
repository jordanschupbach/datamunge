/** @file tensor_render.c
 *  @brief Render logical tensor values from native storage. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/tensor.h>

#include <stdio.h>
#include <string.h>

#include "../base/text_impl.h"

#include "dtype_impl.h"
#include "shape_impl.h"
#include "tensor_impl.h"

/** @brief Traversal state for one open list. */
typedef struct RenderAxis {
  size_t offset;
  int64_t next;
} RenderAxis;

/** @brief Append an integer in decimal using at most 20 characters. */
static void append_integer(datamunge_text_buffer* text, int64_t value) {
  char buffer[20];
  char* end = buffer + sizeof buffer;
  char* digit = end;
  uint64_t magnitude = value < 0 ? 0 - (uint64_t)value : (uint64_t)value;
  do {
    *--digit = (char)('0' + magnitude % 10);
    magnitude /= 10;
  } while (magnitude);
  if (value < 0)
    *--digit = '-';
  datamunge_text_append(text, datamunge_text_n(digit, (size_t)(end - digit)));
}

/** @brief Append the scalar text shared by rank-zero and nested values. */
static datamunge_status render_scalar(
    datamunge_text_buffer* text, const unsigned char* element, int dtype,
    datamunge_nn_TensorFloatFormatter format_float, void* userdata) {
  const double value = datamunge_nn_dtype_read_f64_inline(element, dtype);
  if (dtype == DATAMUNGE_NN_BOOL) {
    datamunge_text_append(text, value != 0 ? datamunge_text_n("true", 4) : datamunge_text_n("false", 5));
  } else if (dtype == DATAMUNGE_NN_INT32 || dtype == DATAMUNGE_NN_INT64) {
    append_integer(text, datamunge_nn_i64_from_f64_inline(value));
  } else {
    if (format_float)
      return format_float(userdata, value, text);
    char buffer[64];
    const int count = snprintf(buffer, sizeof buffer, "%.6g", value);
    if (count < 0 || (size_t)count >= sizeof buffer)
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "tensor rendering: floating point format failed");
    const size_t size = datamunge_classic_radix(buffer, (size_t)count);
    datamunge_text_append(text, datamunge_text_n(buffer, size));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_tensor_values_string(
    const void* storage, datamunge_nn_TensorLayout layout, int64_t max_elements,
    datamunge_nn_TensorFloatFormatter format_float, void* userdata, char** out, size_t* length) {
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  if (!out || !width || (layout.rank && (!layout.shape || !layout.strides)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor rendering: invalid layout or output");
  int64_t elements = 0;
  DATAMUNGE_TRY(datamunge_nn_shape_numel_inline(layout.shape, layout.rank, &elements));
  if (!elements) {
    const char* literal = datamunge_nn_tensor_empty_text(layout.shape, layout.rank, max_elements);
    if (literal) {
      const size_t size = strlen(literal);
      DATAMUNGE_TRY(datamunge_text_dup(datamunge_text_n(literal, size), out));
      if (length)
        *length = size;
      return DATAMUNGE_OK;
    }
  }
  if (elements) {
    if (!storage)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "tensor rendering: missing storage");
    size_t begin = 0, end = 0;
    const datamunge_nn_HostLayout host = {layout.storage_bytes, layout.strides, layout.offset};
    DATAMUNGE_TRY(datamunge_nn_view_interval(host, width, layout.shape, layout.rank, &begin, &end));
  }
  datamunge_text_buffer text = {0};
  datamunge_status status = DATAMUNGE_OK;
  const unsigned char* base = storage;
  if (!layout.rank) {
    status = render_scalar(&text, base + (size_t)layout.offset * width, layout.dtype, format_float, userdata);
  } else {
    RenderAxis local[8];
    RenderAxis* axes = layout.rank <= sizeof local / sizeof *local ? local :
        datamunge_calloc(layout.rank, sizeof *axes);
    if (!axes)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "tensor rendering: traversal workspace");

    const bool elide = elements > max_elements;
    size_t axis = 0;
    axes[0] = (RenderAxis){elements ? (size_t)layout.offset : 0, 0};
    datamunge_text_append(&text, datamunge_text_n("[", 1));
    while (status == DATAMUNGE_OK && !text.failed) {
      RenderAxis* current = &axes[axis];
      const int64_t axis_length = layout.shape[axis];
      int64_t index = current->next;
      if (index == axis_length) {
        datamunge_text_append(&text, datamunge_text_n("]", 1));
        if (!axis)
          break;
        --axis;
        continue;
      }
      if (index)
        datamunge_text_append(&text, datamunge_text_n(", ", 2));
      if (elide && axis_length > 6 && index == 3) {
        datamunge_text_append(&text, datamunge_text_n("..., ", 5));
        index = axis_length - 3;
      }
      current->next = index + 1;
      /* View bounds are checked above, including negative strides. Unsigned
       * arithmetic also avoids an intermediate signed overflow for wide views. */
      const size_t offset = elements ? current->offset + (size_t)index * (size_t)layout.strides[axis] : 0;
      if (axis + 1 == layout.rank) {
        status = render_scalar(&text, base + offset * width, layout.dtype, format_float, userdata);
      } else {
        axes[++axis] = (RenderAxis){offset, 0};
        datamunge_text_append(&text, datamunge_text_n("[", 1));
      }
    }
    if (axes != local)
      datamunge_free(axes);
  }
  if (status != DATAMUNGE_OK) {
    datamunge_text_buffer_free(&text);
    return status;
  }
  const size_t size = text.size;
  DATAMUNGE_TRY(datamunge_text_take(&text, out));
  if (length)
    *length = size;
  return DATAMUNGE_OK;
}
