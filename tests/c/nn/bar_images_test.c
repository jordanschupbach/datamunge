/** @file bar_images_test.c
 *  @brief Test native bar geometry, callback order, clipping and output sizes. */

#include <datamunge/nn/bar_images.h>
#include <string.h>

#include "../check.h"

typedef struct random_fixture {
  char   sequence[8];
  size_t count;
  bool   fail_noise;
} random_fixture;

static datamunge_status position(void* user, int64_t first, int64_t last, int64_t* out) {
  random_fixture* f       = user;
  f->sequence[f->count++] = 'p';
  CHECK(first == 1 && last == 2);
  *out = first;
  return DATAMUNGE_OK;
}

static datamunge_status noise(void* user, double stddev, double* out, size_t count) {
  random_fixture* f       = user;
  f->sequence[f->count++] = 'n';
  CHECK(stddev == .25 && count == 9);
  if (f->fail_noise)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "fixture noise failed");
  for (size_t i = 0; i < count; ++i)
    out[i] = i % 3 == 0 ? -2 : i % 3 == 1 ? .25 : 2;
  return DATAMUNGE_OK;
}

static datamunge_status shuffle(void* user, int64_t* rows, size_t count) {
  random_fixture* f       = user;
  f->sequence[f->count++] = 's';
  CHECK(count == 2 && rows[0] == 0 && rows[1] == 1);
  rows[0] = 1;
  rows[1] = 0;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_nn_BarImageOptions options = {3, 1, 1, -1, .25, DATAMUNGE_NN_FLOAT32};
  datamunge_nn_BarImagePlan    plan;
  CHECK_OK(datamunge_nn_bar_image_plan(1, options, &plan));
  CHECK(plan.rows == 2 && plan.elements == 18 && plan.pixels == 9 && plan.last_position == 2);
  CHECK(datamunge_nn_bar_image_plan(INT64_MAX, options, &plan) == DATAMUNGE_LENGTH_ERROR);

  float                              images[18], masks[18];
  int64_t                            labels[2], positions[2], order[2];
  const datamunge_nn_BarImageBuffers buffers = {images, masks, labels, positions, order};
  random_fixture                     f       = {0};
  datamunge_nn_BarImageRandom        random  = {&f, position, noise, shuffle};
  CHECK_OK(datamunge_nn_make_bar_images(1, options, &random, buffers));
  CHECK(f.count == 5 && memcmp(f.sequence, "pnpns", 5) == 0);
  CHECK(labels[0] == 0 && labels[1] == 1 && positions[0] == 1 && positions[1] == 1);
  CHECK(order[0] == 1 && order[1] == 0);
  for (size_t row = 0; row < 2; ++row)
    for (size_t y = 0; y < 3; ++y)
      for (size_t x = 0; x < 3; ++x) {
        const size_t i    = row * 9 + y * 3 + x;
        const float  mask = (row == 0 ? y : x) == 1 ? 1.f : 0.f;
        CHECK(masks[i] == mask);
        CHECK(images[i] == (x == 0 ? 0.f : x == 1 && mask == 0.f ? .25f : 1.f));
      }

  f = (random_fixture){.fail_noise = true};
  CHECK(datamunge_nn_make_bar_images(1, options, &random, buffers) == DATAMUNGE_RUNTIME_ERROR);
  CHECK(f.count == 2 && memcmp(f.sequence, "pn", 2) == 0);

  f                    = (random_fixture){0};
  options.noise_stddev = 0;
  random.noise         = NULL;
  CHECK_OK(datamunge_nn_make_bar_images(1, options, &random, buffers));
  CHECK(f.count == 3 && memcmp(f.sequence, "pps", 3) == 0);
  CHECK(memcmp(images, masks, sizeof images) == 0);
  return check_finish();
}
