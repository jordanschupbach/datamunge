/** @file cifar_test.c
 *  @brief Raw CIFAR channel order, label bounds and callback sequencing. */
#include <datamunge/nn/cifar.h>

#include "../check.h"

/** @brief Fixed output capable of receiving two native images. */
typedef struct CifarOutput {
  int32_t images[6144];               /**< Packed NHWC output. */
  int32_t labels[2], coarse[2];       /**< Fine and coarse labels. */
  size_t calls, rows;                 /**< Callback count and requested rows. */
  datamunge_nn_Cifar kind;            /**< Requested format. */
} CifarOutput;

/** @brief Supply fixed storage for an already validated batch. */
static datamunge_status output_buffers(void* context, size_t count,
                                       datamunge_nn_Cifar kind, datamunge_nn_CifarDataset* out) {
  CifarOutput* result = context;
  ++result->calls;
  result->rows = count;
  result->kind = kind;
  if (count > 2) return DATAMUNGE_INVALID_ARGUMENT;
  *out = (datamunge_nn_CifarDataset){
      result->images, result->labels, kind == DATAMUNGE_NN_CIFAR_100 ? result->coarse : NULL};
  return DATAMUNGE_OK;
}

/** @brief Simulate a failed output allocation. */
static datamunge_status reject_buffers(void* context, size_t count,
                                       datamunge_nn_Cifar kind, datamunge_nn_CifarDataset* out) {
  (void)context;
  (void)count;
  (void)kind;
  (void)out;
  return datamunge_error(DATAMUNGE_NO_MEMORY, "test allocation failed");
}

int main(void) {
  CifarOutput result = {0};
  uint8_t image_a[3074] = {19, 99}, image_b[3074] = {7, 80};
  for (size_t pixel = 0; pixel < 1024; ++pixel) {
    for (size_t channel = 0; channel < 3; ++channel) {
      image_a[2 + 1024 * channel + pixel] = (uint8_t)((81 * channel + pixel * 13) % 256);
      image_b[2 + 1024 * channel + pixel] = (uint8_t)((27 * channel + pixel * 17) % 256);
    }
  }
  const datamunge_nn_CifarFile input[] = {{image_b, sizeof image_b}, {image_a, sizeof image_a}};
  CHECK_OK(datamunge_nn_cifar_parse(input, 2, DATAMUNGE_NN_CIFAR_100, output_buffers, &result));
  CHECK(result.calls == 1 && result.rows == 2 && result.kind == DATAMUNGE_NN_CIFAR_100);
  CHECK(result.labels[0] == 80 && result.labels[1] == 99);
  CHECK(result.coarse[0] == 7 && result.coarse[1] == 19);
  for (size_t channel = 0; channel < 3; ++channel)
    for (size_t pixel = 0; pixel < 1024; ++pixel) {
      CHECK(result.images[3 * pixel + channel] == image_b[2 + 1024 * channel + pixel]);
      CHECK(result.images[3072 + 3 * pixel + channel] == image_a[2 + 1024 * channel + pixel]);
    }
  image_a[0] = 20;
  CHECK_STATUS(datamunge_nn_cifar_parse(input, 2, DATAMUNGE_NN_CIFAR_100, output_buffers, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CIFAR label out of range");
  image_a[0] = 19;
  image_a[1] = 100;
  CHECK_STATUS(datamunge_nn_cifar_parse(input, 2, DATAMUNGE_NN_CIFAR_100, output_buffers, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CIFAR label out of range");
  CHECK_STATUS(datamunge_nn_cifar_parse(input, 2, DATAMUNGE_NN_CIFAR_10, output_buffers, &result),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "incomplete or empty CIFAR records");
  CHECK_STATUS(datamunge_nn_cifar_parse(input, 2, 9, output_buffers, &result), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(result.calls == 1);

  image_a[1] = 9;
  const datamunge_nn_CifarFile one[] = {{image_a + 1, sizeof image_a - 1}};
  CHECK_OK(datamunge_nn_cifar_parse(one, 1, DATAMUNGE_NN_CIFAR_10, output_buffers, &result));
  CHECK(result.rows == 1 && result.labels[0] == 9 && result.kind == DATAMUNGE_NN_CIFAR_10);
  CHECK_STATUS(datamunge_nn_cifar_parse(one, 1, DATAMUNGE_NN_CIFAR_10, reject_buffers, NULL), DATAMUNGE_NO_MEMORY);
  CHECK_STR(datamunge_last_error(), "test allocation failed");
  return check_finish();
}
