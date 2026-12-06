/** @file tensor_render_test.c
 *  @brief Strided tensor display, elision, and formatting callbacks. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/tensor.h>
#include "../check.h"

static datamunge_status custom_format(void* userdata, double value, datamunge_text_buffer* text) {
  double* seen = userdata;
  *seen = value;
  datamunge_text_append(text, datamunge_text_n("3\0x", 3));
  return DATAMUNGE_OK;
}

static datamunge_status failing_format(void* userdata, double value, datamunge_text_buffer* text) {
  (void)userdata;
  (void)value;
  datamunge_text_append(text, datamunge_text_n("discard", 7));
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "formatter failed");
}

int main(void) {
  const float data[] = {0, 1, 2, 3, 4, 5, 6, 7};
  const datamunge_nn_TensorLayout reverse = {
      (int64_t[]){2, 8}, (int64_t[]){0, -1}, 2, 7, sizeof data, DATAMUNGE_NN_FLOAT32};
  char* text = NULL;
  size_t length = 0;
  CHECK_OK(datamunge_nn_tensor_values_string(data, reverse, 8, NULL, NULL, &text, &length));
  CHECK(strcmp(text, "[[7, 6, 5, ..., 2, 1, 0], [7, 6, 5, ..., 2, 1, 0]]") == 0);
  CHECK(length == strlen(text));
  datamunge_free(text);

  const datamunge_nn_TensorLayout empty = {
      (int64_t[]){2, 0, 3}, (int64_t[]){3, 3, 1}, 3, 3, 0, DATAMUNGE_NN_INT32};
  CHECK_OK(datamunge_nn_tensor_values_string(NULL, empty, 0, NULL, NULL, &text, NULL));
  CHECK(strcmp(text, "[[], []]") == 0);
  datamunge_free(text);

  const float scalar = 3.5f;
  const datamunge_nn_TensorLayout scalar_layout = {NULL, NULL, 0, 0, sizeof scalar, DATAMUNGE_NN_FLOAT32};
  double seen = -1;
  CHECK_OK(datamunge_nn_tensor_values_string(&scalar, scalar_layout, 0, custom_format, &seen, &text, &length));
  CHECK(seen == 3.5 && length == 3 && memcmp(text, "3\0x", 4) == 0);
  datamunge_free(text);
  text = NULL;
  CHECK_STATUS(datamunge_nn_tensor_values_string(&scalar, scalar_layout, 0, failing_format, NULL, &text, NULL),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(text == NULL);

  const size_t depth = 2048;
  int64_t* axes = datamunge_alloc(depth * sizeof *axes);
  CHECK(axes != NULL);
  if (!axes)
    return check_finish();
  for (size_t i = 0; i < depth; ++i) axes[i] = 1;
  const uint8_t flag = 1;
  const datamunge_nn_TensorLayout deep = {axes, axes, depth, 0, sizeof flag, DATAMUNGE_NN_BOOL};
  CHECK_OK(datamunge_nn_tensor_values_string(&flag, deep, 64, NULL, NULL, &text, &length));
  CHECK(length == 2 * depth + 4 && memcmp(text + depth, "true", 4) == 0);
  datamunge_free(text);
  datamunge_free(axes);
  return check_finish();
}
