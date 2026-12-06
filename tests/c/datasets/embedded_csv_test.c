/** @file embedded_csv_test.c
 *  @brief Compare every embedded C payload with its checked-in CSV. */
#include "../../../src/datamunge/datasets/embedded_csv.h"
#include "../check.h"

#ifndef DATAMUNGE_TEST_CSV_DIR
#define DATAMUNGE_TEST_CSV_DIR "data-raw/datasets"
#endif

/** @brief Read the next byte with the generator's universal newline handling. */
static int csv_byte(FILE* file) {
  const int byte = fgetc(file);
  if (byte != '\r')
    return byte;
  const int next = fgetc(file);
  if (next != '\n' && next != EOF)
    ungetc(next, file);
  return '\n';
}

/** @brief Return whether all borrowed chunks match the source file exactly. */
static int matches(const char* path, datamunge_datasets_EmbeddedCsv csv) {
  FILE* file = fopen(path, "rb");
  if (!file) {
    perror(path);
    return 0;
  }
  int equal = csv.count > 0;
  for (size_t i = 0; equal && i < csv.count; ++i) {
    const datamunge_text chunk = csv.chunks[i];
    for (size_t j = 0; j < chunk.size; ++j) {
      if (csv_byte(file) != (unsigned char)chunk.data[j]) {
        equal = 0;
        break;
      }
    }
  }
  equal = equal && csv_byte(file) == EOF && !ferror(file);
  fclose(file);
  if (!equal)
    fprintf(stderr, "Embedded CSV differs from %s\n", path);
  return equal;
}

int main(void) {
#define CHECK_CSV(name) \
  CHECK(matches(DATAMUNGE_TEST_CSV_DIR "/" #name ".csv", datamunge_datasets_embedded_##name()));
  DATAMUNGE_DATASETS_EMBEDDED_CSV_LIST(CHECK_CSV)
#undef CHECK_CSV
  return check_finish();
}
