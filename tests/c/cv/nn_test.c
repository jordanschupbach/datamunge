/** @file nn_test.c
 *  @brief C tests for the CNN building blocks. */
#include <datamunge/cv/nn.h>
#include <datamunge/image/image.h>
#include <math.h>
#include "../check.h"

static datamunge_linalg_Tensor* make(const size_t* shape, size_t ndim, const double* values) {
  datamunge_linalg_Tensor* t = NULL;
  size_t n = 1;
  for (size_t i = 0; i < ndim; ++i) n *= shape[i];
  CHECK_OK(datamunge_linalg_Tensor_from_values(shape, ndim, values, n, &t));
  return t;
}

int main(void) {
  /* image: 2x1 RGB */
  const uint8_t px[6] = {255, 0, 51, 0, 255, 102};
  datamunge_linalg_Tensor* t = NULL;
  CHECK_OK(datamunge_cv_image_to_tensor(px, 2, 1, DATAMUNGE_IMAGE_RGB, &t));
  CHECK(datamunge_linalg_Tensor_ndim(t) == 3 && datamunge_linalg_Tensor_shape(t)[0] == 3);
  const double* v = datamunge_linalg_Tensor_f64_data(t);
  CHECK(v[0] == 1.0 && v[1] == 0.0 && v[4] == 51 / 255.0 && v[5] == 102 / 255.0);
  datamunge_linalg_Tensor_free(t);

  const size_t s4[1] = {4};
  const double x4[4] = {-1, 0, 2, -3};
  datamunge_linalg_Tensor* x = make(s4, 1, x4);
  CHECK_OK(datamunge_cv_relu(x, &t));
  v = datamunge_linalg_Tensor_f64_data(t);
  CHECK(v[0] == 0 && v[2] == 2 && v[3] == 0);
  datamunge_linalg_Tensor_free(t);
  CHECK_OK(datamunge_cv_sigmoid(x, &t));
  CHECK_NEAR(datamunge_linalg_Tensor_f64_data(t)[1], 0.5, 0);
  datamunge_linalg_Tensor_free(t);
  CHECK_OK(datamunge_cv_softmax(x, &t));
  v = datamunge_linalg_Tensor_f64_data(t);
  CHECK_NEAR(v[0] + v[1] + v[2] + v[3], 1, 1e-15);
  CHECK(v[2] > v[1] && v[1] > v[0] && v[0] > v[3]);
  datamunge_linalg_Tensor_free(t);

  /* conv: 1x3x3 ones, 1x1x2x2 ones, bias 0.5 -> 2x2 of 4.5; padding 1 -> 4x4 corners 1.5 */
  const size_t si[3] = {1, 3, 3}, sk[4] = {1, 1, 2, 2}, sb[1] = {1};
  const double ones[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1}, half[1] = {0.5};
  datamunge_linalg_Tensor *in = make(si, 3, ones), *k = make(sk, 4, ones), *b = make(sb, 1, half);
  CHECK_OK(datamunge_cv_conv2d(in, k, b, 1, 0, &t));
  CHECK(datamunge_linalg_Tensor_size(t) == 4 && datamunge_linalg_Tensor_f64_data(t)[3] == 4.5);
  datamunge_linalg_Tensor_free(t);
  CHECK_OK(datamunge_cv_conv2d(in, k, b, 1, 1, &t));
  CHECK(datamunge_linalg_Tensor_size(t) == 16 && datamunge_linalg_Tensor_f64_data(t)[0] == 1.5 &&
        datamunge_linalg_Tensor_f64_data(t)[5] == 4.5);
  datamunge_linalg_Tensor_free(t);
  CHECK_STATUS(datamunge_cv_conv2d(in, k, b, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "conv2d: stride must be positive");
  CHECK_STATUS(datamunge_cv_conv2d(x, k, b, 1, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cv_conv2d(in, k, b, 1, -2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "conv2d: output too large");

  /* pooling on 1x2x2 {1,2,3,4} */
  const size_t sp[3] = {1, 2, 2};
  const double p4[4] = {1, 2, 3, 4};
  datamunge_linalg_Tensor* p = make(sp, 3, p4);
  CHECK_OK(datamunge_cv_pool2d(p, 2, -1, DATAMUNGE_CV_POOL_MAX, &t));
  CHECK(datamunge_linalg_Tensor_size(t) == 1 && datamunge_linalg_Tensor_f64_data(t)[0] == 4);
  datamunge_linalg_Tensor_free(t);
  CHECK_OK(datamunge_cv_pool2d(p, 1, 1, DATAMUNGE_CV_POOL_AVERAGE, &t));
  CHECK(datamunge_linalg_Tensor_size(t) == 4 && datamunge_linalg_Tensor_f64_data(t)[2] == 3);
  datamunge_linalg_Tensor_free(t);
  CHECK_OK(datamunge_cv_pool2d(p, 2, 1, DATAMUNGE_CV_POOL_AVERAGE, &t));
  CHECK(datamunge_linalg_Tensor_f64_data(t)[0] == 2.5);
  datamunge_linalg_Tensor_free(t);
  CHECK_STATUS(datamunge_cv_pool2d(p, 3, 1, DATAMUNGE_CV_POOL_MAX, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pool2d: pool_size is larger than the input");
  CHECK_STATUS(datamunge_cv_pool2d(x, 1, 1, DATAMUNGE_CV_POOL_MAX, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cv_softmax(p, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "softmax: expected a 1D tensor (flatten() first)");
  datamunge_linalg_Tensor_free(p);
  datamunge_linalg_Tensor_free(in);
  datamunge_linalg_Tensor_free(k);
  datamunge_linalg_Tensor_free(b);
  datamunge_linalg_Tensor_free(x);
  return check_finish();
}
