/** @file csv_test.c
 *  @brief CSV grammar, locale-independent numeric fields, and fitted feature ownership. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/csv.h>

#include "../check.h"
#include <locale.h>
#include <stdlib.h>

/** @brief Compare one size-delimited CSV value to expected text. */
static void check_text(datamunge_text text, const char* expected) {
  CHECK(text.size == strlen(expected) && memcmp(text.data, expected, text.size) == 0);
}

/** @brief Decode quoted records and check failure precedence. */
static void check_parse(void) {
  datamunge_nn_CsvTable* table = NULL;
  CHECK_OK(datamunge_nn_csv_parse(
      datamunge_text_of("\xef\xbb\xbf" "a,b\r\n\"a,b\",\"say \"\"hi\"\"\"\r\n\"two\nlines\",\r\n"), ',', &table));
  const datamunge_nn_CsvView view = datamunge_nn_CsvTable_view(table);
  CHECK(view.columns == 2 && view.rows == 2);
  check_text(view.headers[0], "a");
  check_text(view.headers[1], "b");
  datamunge_text cell;
  CHECK_OK(view.cell(view.table, 0, 0, &cell));
  check_text(cell, "a,b");
  CHECK_OK(view.cell(view.table, 0, 1, &cell));
  check_text(cell, "say \"hi\"");
  CHECK_OK(view.cell(view.table, 1, 0, &cell));
  check_text(cell, "two\nlines");
  CHECK_OK(view.cell(view.table, 1, 1, &cell));
  CHECK(cell.size == 0);
  CHECK_STATUS(view.cell(view.table, 2, 0, &cell), DATAMUNGE_OUT_OF_RANGE);
  size_t col = SIZE_MAX;
  CHECK_OK(datamunge_nn_csv_column(view, datamunge_text_of("b"), &col));
  CHECK(col == 1);
  CHECK_STATUS(datamunge_nn_csv_column(view, datamunge_text_of("B"), &col), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "missing CSV column: B");
  datamunge_nn_CsvTable_free(table);
  table = NULL;

  const char* input[] = {"", "a,a\n1", "a,b\n1", "a\n\"open", "a\n\"x\"tail", "a\r1", "a,b\n1\n\"x\"x"};
  const char* errors[] = {"CSV requires a header", "empty or duplicate CSV header",
      "CSV record width mismatch at record 2", "unterminated CSV quote",
      "invalid CSV quote placement", "bare CR outside quoted field", "invalid CSV quote placement"};
  for (size_t i = 0; i < sizeof input / sizeof *input; ++i) {
    CHECK_STATUS(datamunge_nn_csv_parse(datamunge_text_of(input[i]), ',', &table), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), errors[i]);
    CHECK(table == NULL);
  }
  CHECK_STATUS(datamunge_nn_csv_parse(datamunge_text_n("a\0b", 3), ',', &table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NUL in CSV");
  CHECK_STATUS(datamunge_nn_csv_parse(datamunge_text_of("a"), '\n', &table), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid CSV delimiter");
  CHECK_OK(datamunge_nn_csv_parse(datamunge_text_of("a;b\n1;2"), ';', &table));
  CHECK(datamunge_nn_CsvTable_view(table).rows == 1);
  datamunge_nn_CsvTable_free(table);
}

/** @brief Check decimal syntax, exact diagnostics and preservation of subnormals. */
static void check_numeric(void) {
  bool present;
  double value;
  CHECK_OK(datamunge_nn_csv_numeric(datamunge_text_of(" +1.25e2 \r\n"), &value, &present));
  CHECK(present && value == 125);
  CHECK_OK(datamunge_nn_csv_numeric(datamunge_text_of(" \t\n"), &value, &present));
  CHECK(!present && value == 0);
  CHECK_OK(datamunge_nn_csv_numeric(datamunge_text_of("-4.9406564584124654e-324"), &value, &present));
  CHECK(present && value == -0x1p-1074);
  CHECK_OK(datamunge_nn_csv_numeric(datamunge_text_of("-1e-9999"), &value, &present));
  CHECK(present && value == 0.0 && signbit(value));
  CHECK_STATUS(datamunge_nn_csv_numeric(datamunge_text_of(" +-1 "), &value, &present), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid numeric sign");
  CHECK_STATUS(datamunge_nn_csv_numeric(datamunge_text_of(" +0x1p2 "), &value, &present), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid finite numeric field: 0x1p2");
  CHECK_STATUS(datamunge_nn_csv_numeric(datamunge_text_of("1e999"), &value, &present), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_csv_numeric(datamunge_text_of("1,5"), &value, &present), DATAMUNGE_INVALID_ARGUMENT);
  if (setlocale(LC_NUMERIC, "de_DE.UTF-8")) {
    CHECK_OK(datamunge_nn_csv_numeric(datamunge_text_of("1.5"), &value, &present));
    CHECK(present && value == 1.5);
    CHECK_STATUS(datamunge_nn_csv_numeric(datamunge_text_of("1,5"), &value, &present), DATAMUNGE_INVALID_ARGUMENT);
    setlocale(LC_NUMERIC, "C");
  }
}

/** @brief Fit mixed columns, release the training table, then encode reordered columns. */
static void check_features(void) {
  datamunge_nn_CsvTable* training = NULL;
  CHECK_OK(datamunge_nn_csv_parse(datamunge_text_of("x,city\n1,B\n3,A\n,\n999,C\n"), ',', &training));
  const size_t selected[] = {0, 1, 2, 0, 1};
  const datamunge_nn_FeatureSpec specs[] = {
      {datamunge_text_of("x"), DATAMUNGE_NN_FEATURE_NUMERIC},
      {datamunge_text_of("city"), DATAMUNGE_NN_FEATURE_CATEGORICAL}};
  datamunge_nn_FeatureColumns* fitted = NULL;
  const datamunge_nn_CsvView view = datamunge_nn_CsvTable_view(training);
  CHECK_STATUS(datamunge_nn_FeatureColumns_fit(view, (size_t[]){9}, 1, specs, 2, &fitted), DATAMUNGE_OUT_OF_RANGE);
  CHECK(fitted == NULL);
  CHECK_OK(datamunge_nn_FeatureColumns_fit(view, selected, 5, specs, 2, &fitted));
  datamunge_nn_CsvTable_free(training);

  size_t count;
  const datamunge_nn_FittedFeature* features = datamunge_nn_FeatureColumns_features(fitted, &count);
  CHECK(count == 2);
  CHECK_NEAR(features[0].mean, 2, 1e-15);
  CHECK_NEAR(features[0].scale, 1, 1e-15);
  CHECK(features[1].vocabulary_size == 2);
  check_text(features[1].vocabulary[0], "A");
  check_text(features[1].vocabulary[1], "B");
  const datamunge_text* names = datamunge_nn_FeatureColumns_names(fitted, &count);
  CHECK(count == 6);
  check_text(names[0], "x:value");
  check_text(names[3], "city:unknown");
  check_text(names[4], "city:category=A");

  datamunge_nn_CsvTable* validation = NULL;
  CHECK_OK(datamunge_nn_csv_parse(datamunge_text_of("city,x\nC,999\n,\nA,1\n"), ',', &validation));
  float encoded[18];
  const datamunge_nn_CsvView reordered = datamunge_nn_CsvTable_view(validation);
  CHECK_OK(datamunge_nn_FeatureColumns_transform(fitted, reordered, (size_t[]){0, 1, 2}, 3, encoded));
  const float expected[] = {997,0,0,1,0,0, 0,1,1,0,0,0, -1,0,0,0,1,0};
  CHECK(memcmp(encoded, expected, sizeof expected) == 0);
  CHECK_OK(datamunge_nn_FeatureColumns_transform(fitted, reordered, NULL, 0, NULL));
  CHECK_STATUS(datamunge_nn_FeatureColumns_transform(fitted, reordered, (size_t[]){3}, 1, encoded),
               DATAMUNGE_OUT_OF_RANGE);
  datamunge_nn_CsvTable_free(validation);
  datamunge_nn_FeatureColumns_free(fitted);
}

/** @brief Cover parser growth and categorical vocabularies greater than the local workspace. */
static void check_wide_vocabulary(void) {
  char source[1024] = "city\n";
  size_t written = 5;
  size_t rows[70];
  for (int i = 0; i < 70; ++i) {
    const int chars = snprintf(source + written, sizeof source - written, "c%03d\n", 69 - i);
    written += (size_t)chars;
    rows[i] = (size_t)i;
  }
  datamunge_nn_CsvTable* table = NULL;
  const datamunge_nn_FeatureSpec spec = {datamunge_text_of("city"), DATAMUNGE_NN_FEATURE_CATEGORICAL};
  datamunge_nn_FeatureColumns* fitted = NULL;
  CHECK_OK(datamunge_nn_csv_parse(datamunge_text_n(source, written), ',', &table));
  CHECK_OK(datamunge_nn_FeatureColumns_fit(datamunge_nn_CsvTable_view(table), rows, 70, &spec, 1, &fitted));
  datamunge_nn_CsvTable_free(table);
  size_t width;
  const datamunge_text* names = datamunge_nn_FeatureColumns_names(fitted, &width);
  CHECK(width == 72);
  check_text(names[2], "city:category=c000");
  check_text(names[71], "city:category=c069");
  datamunge_nn_FeatureColumns_free(fitted);
}

/** @brief Count live allocations and fail one allocation at the requested call. */
typedef struct AllocationProbe {
  size_t fail_at; /**< One-based allocation or reallocation call to fail. */
  size_t calls;   /**< Number of observed calls. */
  size_t active;  /**< Allocations that have yet to be released. */
} AllocationProbe;

/** @brief Inject a malloc failure on one call. */
static void* fail_malloc(size_t size, void* context) {
  AllocationProbe* probe = context;
  if (++probe->calls == probe->fail_at) return NULL;
  void* memory = malloc(size);
  if (memory) ++probe->active;
  return memory;
}

/** @brief Inject a realloc failure while respecting ownership of the old block. */
static void* fail_realloc(void* memory, size_t size, void* context) {
  AllocationProbe* probe = context;
  if (++probe->calls == probe->fail_at) return NULL;
  const bool new_block = memory == NULL;
  void* result = realloc(memory, size);
  if (result && new_block) ++probe->active;
  return result;
}

/** @brief Record a free through the matching allocator. */
static void fail_free(void* memory, void* context) {
  AllocationProbe* probe = context;
  --probe->active;
  free(memory);
}

/** @brief Check cleanup at every allocation boundary of parsing and fitting. */
static void check_allocation_failure(void) {
  bool finished = false;
  for (size_t fault = 1; fault < 100 && !finished; ++fault) {
    AllocationProbe probe = {.fail_at = fault};
    const datamunge_allocator allocator = {fail_malloc, fail_realloc, fail_free, &probe};
    datamunge_set_allocator(&allocator);
    datamunge_nn_CsvTable* table = NULL;
    datamunge_nn_FeatureColumns* fitted = NULL;
    const datamunge_nn_FeatureSpec specs[] = {
        {datamunge_text_of("x"), DATAMUNGE_NN_FEATURE_NUMERIC},
        {datamunge_text_of("city"), DATAMUNGE_NN_FEATURE_CATEGORICAL}};
    datamunge_status status = datamunge_nn_csv_parse(datamunge_text_of("x,city\n1,A\n3,B\n"), ',', &table);
    if (status == DATAMUNGE_OK)
      status = datamunge_nn_FeatureColumns_fit(
          datamunge_nn_CsvTable_view(table), (size_t[]){0,1}, 2, specs, 2, &fitted);
    CHECK(status == DATAMUNGE_OK || status == DATAMUNGE_NO_MEMORY);
    finished = status == DATAMUNGE_OK;
    CHECK(finished || fitted == NULL);
    datamunge_nn_FeatureColumns_free(fitted);
    datamunge_nn_CsvTable_free(table);
    CHECK(probe.active == 0);
    datamunge_set_allocator(NULL);
  }
  CHECK(finished);
}

int main(void) {
  check_parse();
  check_numeric();
  check_features();
  check_wide_vocabulary();
  check_allocation_failure();
  return check_finish();
}
