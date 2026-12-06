/** @file image_loader_test.c
 *  @brief Native image formats, pixel layouts, and epoch cursor checks. */
#include <datamunge/datasets/image_loader.h>
#include "../check.h"

/** @brief Write a fixture in the test's working directory. */
static int put_file(const char* name, const unsigned char* data, size_t bytes) {
  FILE* file = fopen(name, "wb");
  if (!file) return 0;
  const int complete = fwrite(data, 1, bytes, file) == bytes;
  return fclose(file) == 0 && complete;
}

/** @brief Check ordering, batching, rewinds and limits without a C++ runtime. */
static void cursor_check(const datamunge_datasets_ImageSource* source) {
  datamunge_datasets_ImageCursor cursor = datamunge_datasets_ImageCursor_create(source);
  CHECK(cursor.batch_size == 32);
  CHECK(datamunge_datasets_ImageCursor_size(cursor) == 3);
  cursor.batch_size = 2;
  CHECK(datamunge_datasets_ImageCursor_num_batches(cursor) == 2);
  size_t begin, end;
  CHECK_OK(datamunge_datasets_ImageCursor_range(cursor, 1, &begin, &end));
  CHECK(begin == 2 && end == 3);
  cursor.drop_last = true;
  CHECK(datamunge_datasets_ImageCursor_num_batches(cursor) == 1);
  int batch;
  CHECK_OK(datamunge_datasets_ImageCursor_next(&cursor, &batch));
  CHECK(batch == 0);
  CHECK_STATUS(datamunge_datasets_ImageCursor_next(&cursor, &batch), DATAMUNGE_OUT_OF_RANGE);
  datamunge_datasets_ImageCursor_reset(&cursor);
  CHECK(cursor.epoch == 1 && cursor.position == 0);
  int order[3], again[3], seen[3] = {0};
  CHECK_OK(datamunge_datasets_ImageCursor_order(cursor, order, NULL));
  CHECK(order[0] == 0 && order[1] == 1 && order[2] == 2);
  cursor.seed = -21;
  cursor.shuffle = true;
  CHECK_OK(datamunge_datasets_ImageCursor_order(cursor, order, NULL));
  CHECK_OK(datamunge_datasets_ImageCursor_order(cursor, again, NULL));
  CHECK(memcmp(order, again, sizeof order) == 0);
  for (size_t i = 0; i < 3; ++i) {
    CHECK(order[i] >= 0 && order[i] < 3);
    if (order[i] >= 0 && order[i] < 3) ++seen[order[i]];
  }
  CHECK(seen[0] == 1 && seen[1] == 1 && seen[2] == 1);
}

/** @brief Decode IDX files, including duplicate indices and truncated input. */
static void idx_check(void) {
  const char* image = "t10k-images-idx3-ubyte";
  const char* label = "t10k-labels-idx1-ubyte";
  const unsigned char images[] = {
      0, 0, 8, 3, 0, 0, 0, 3, 0, 0, 0, 1, 0, 0, 0, 2,
      0, 255, 90, 100, 50, 1,
  };
  const unsigned char labels[] = {0, 0, 8, 1, 0, 0, 0, 3, 4, 1, 6};
  CHECK(put_file(image, images, sizeof images));
  CHECK(put_file(label, labels, sizeof labels));
  datamunge_datasets_ImageSource* source = NULL;
  CHECK_OK(datamunge_datasets_ImageSource_open(DATAMUNGE_DATASETS_MNIST, false, ".", &source));
  if (source) {
    const datamunge_datasets_ImageInfo info = datamunge_datasets_ImageSource_info(source);
    CHECK(info.rows == 3 && info.height == 1 && info.width == 2 && info.channels == 1 && info.features == 2);
    const int indices[] = {2, 0, 2};
    double pixels[6];
    int targets[3];
    datamunge_datasets_ImageReadOptions options = {DATAMUNGE_DATASETS_IMAGE_FLAT, true, false, 0};
    CHECK_OK(datamunge_datasets_ImageSource_read(source, options, indices, 3, targets, pixels));
    CHECK(targets[0] == 6 && targets[1] == 4 && targets[2] == 6);
    CHECK_NEAR(pixels[0], 50.0 / 255, 1e-15);
    CHECK(pixels[2] == 0 && pixels[3] == 1 && pixels[0] == pixels[4] && pixels[1] == pixels[5]);
    options.limit = 2;
    CHECK_STATUS(datamunge_datasets_ImageSource_read(source, options, indices, 3, targets, pixels), DATAMUNGE_OUT_OF_RANGE);
    cursor_check(source);
    CHECK(put_file(image, images, sizeof images - 1));
    options.limit = 0;
    CHECK_STATUS(datamunge_datasets_ImageSource_read(source, options, indices, 3, targets, pixels), DATAMUNGE_IO_ERROR);
    CHECK_CONTAINS(datamunge_last_error(), "truncated dataset file");
    datamunge_datasets_ImageSource_free(source);
  }
  CHECK_STATUS(datamunge_datasets_ImageSource_open(DATAMUNGE_DATASETS_MNIST, false, ".", &source),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK(source == NULL);
  remove(image);
  remove(label);
}

/** @brief Use both CIFAR label bytes and both channel arrangements. */
static void cifar_check(void) {
  unsigned char record[3074] = {3, 27};
  record[2 + 5] = 9;
  record[2 + 1024 + 5] = 31;
  record[2 + 2048 + 5] = 89;
  CHECK(put_file("test.bin", record, sizeof record));
  datamunge_datasets_ImageSource* source = NULL;
  CHECK_OK(datamunge_datasets_ImageSource_open(DATAMUNGE_DATASETS_CIFAR100, false, ".", &source));
  if (source) {
    size_t count;
    const char* const* names = datamunge_datasets_ImageSource_class_names(source, false, &count);
    CHECK(count == 100 && strcmp(names[0], "apple") == 0);
    names = datamunge_datasets_ImageSource_class_names(source, true, &count);
    CHECK(count == 20 && strcmp(names[0], "aquatic_mammals") == 0);
    const int index = 0;
    int label;
    double pixels[3072];
    datamunge_datasets_ImageReadOptions options = {DATAMUNGE_DATASETS_IMAGE_NHWC, false, false, 0};
    CHECK_OK(datamunge_datasets_ImageSource_read(source, options, &index, 1, &label, pixels));
    CHECK(label == 27 && pixels[15] == 9 && pixels[16] == 31 && pixels[17] == 89);
    options.layout = DATAMUNGE_DATASETS_IMAGE_NCHW;
    options.coarse = true;
    CHECK_OK(datamunge_datasets_ImageSource_read(source, options, &index, 1, &label, pixels));
    CHECK(label == 3 && pixels[5] == 9 && pixels[1029] == 31 && pixels[2053] == 89);
    datamunge_datasets_ImageSource_free(source);
  }
  remove("test.bin");
}

int main(void) {
  idx_check();
  cifar_check();
  return check_finish();
}
