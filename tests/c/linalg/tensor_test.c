/* C tests for datamunge/linalg/tensor.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/linalg/tensor.h>

#include <math.h>

static datamunge_status twice(double x, double* result, void* userdata) {
  (void)userdata;
  *result = 2 * x;
  return DATAMUNGE_OK;
}

static datamunge_status fail_on_three(double x, double* result, void* userdata) {
  (void)userdata;
  if (x == 3) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "three");
  *result = x;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_linalg_Tensor *a = NULL, *b = NULL, *c = NULL, *d = NULL;
  const size_t shape[2] = {2, 3};
  const double values[6] = {1, 2, 3, 4, 5, 6};
  CHECK_OK(datamunge_linalg_Tensor_from_values(shape, 2, values, 6, &a));
  CHECK(datamunge_linalg_Tensor_ndim(a) == 2 && datamunge_linalg_Tensor_size(a) == 6);
  CHECK_STR(datamunge_linalg_Tensor_dtype_name(a), "float64");

  /* broadcasting [2,3] + [3] */
  const size_t row_shape[1] = {3};
  const double row[3] = {10, 20, 30};
  CHECK_OK(datamunge_linalg_Tensor_from_values(row_shape, 1, row, 3, &b));
  CHECK_OK(datamunge_linalg_Tensor_binary(a, b, DATAMUNGE_LINALG_TENSOR_ADD, &c));
  double v = 0;
  const size_t ix[2] = {1, 2};
  CHECK_OK(datamunge_linalg_Tensor_at(c, ix, 2, &v));
  CHECK_NEAR(v, 36, 0);
  datamunge_linalg_Tensor_free(c);

  CHECK_OK(datamunge_linalg_Tensor_binary(a, b, DATAMUNGE_LINALG_TENSOR_LESS, &c));
  CHECK(datamunge_linalg_Tensor_dtype(c) == DATAMUNGE_LINALG_TENSOR_BOOL);
  double all = 0;
  CHECK_OK(datamunge_linalg_Tensor_reduce(c, DATAMUNGE_LINALG_TENSOR_ALL, &all));
  CHECK(all == 1);
  datamunge_linalg_Tensor_free(c);

  /* transpose, axis reductions */
  CHECK_OK(datamunge_linalg_Tensor_transpose(a, NULL, 0, &c));
  CHECK(datamunge_linalg_Tensor_shape(c)[0] == 3);
  CHECK_OK(datamunge_linalg_Tensor_at_flat(c, 1, &v));
  CHECK_NEAR(v, 4, 0);
  CHECK_OK(datamunge_linalg_Tensor_reduce_axis(a, DATAMUNGE_LINALG_TENSOR_SUM, 1, 0, &d));
  CHECK_OK(datamunge_linalg_Tensor_at_flat(d, 1, &v));
  CHECK_NEAR(v, 15, 0);
  datamunge_linalg_Tensor_free(c);
  datamunge_linalg_Tensor_free(d);

  /* apply and its error propagation */
  CHECK_OK(datamunge_linalg_Tensor_apply(a, twice, NULL, &c));
  CHECK_OK(datamunge_linalg_Tensor_reduce(c, DATAMUNGE_LINALG_TENSOR_SUM, &v));
  CHECK_NEAR(v, 42, 0);
  datamunge_linalg_Tensor_free(c);
  CHECK_STATUS(datamunge_linalg_Tensor_apply(a, fail_on_three, NULL, &c), DATAMUNGE_RUNTIME_ERROR);
  CHECK(c == NULL);

  /* errors keep the C++ messages */
  CHECK_STATUS(datamunge_linalg_Tensor_at_flat(a, 6, &v), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Tensor::at_flat: index out of range");
  CHECK_STATUS(datamunge_linalg_Tensor_reshape(a, row_shape, 1, &c), DATAMUNGE_INVALID_ARGUMENT);

  /* strings */
  datamunge_linalg_Tensor* s = NULL;
  const datamunge_text texts[2] = {datamunge_text_of("b"), datamunge_text_of("a")};
  const size_t two[1] = {2};
  CHECK_OK(datamunge_linalg_Tensor_from_string_values(two, 1, texts, 2, &s));
  datamunge_text t = {0};
  CHECK_OK(datamunge_linalg_Tensor_string_at_flat(s, 1, &t));
  CHECK(t.size == 1 && t.data[0] == 'a');
  CHECK_STATUS(datamunge_linalg_Tensor_reduce(s, DATAMUNGE_LINALG_TENSOR_SUM, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_linalg_Tensor_at_flat(s, 0, &v), DATAMUNGE_LOGIC_ERROR);
  char* text = NULL;
  CHECK_OK(datamunge_linalg_Tensor_to_string(s, 1, &text));
  CHECK_STR(text, "Tensor(shape=[2], dtype=string)\n\"b\", ... (1 more)");
  datamunge_free(text);
  datamunge_linalg_Tensor_free(s);

  datamunge_linalg_Tensor_free(a);
  datamunge_linalg_Tensor_free(b);
  return check_finish();
}
