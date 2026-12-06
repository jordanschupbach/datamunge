/** @file catalog_test.c
 *  @brief Check the native catalog metadata and lookup rules. */
#include "../../../src/datamunge/datasets/catalog.h"
#include "../../../src/datamunge/datasets/uci_sources.h"
#include "../check.h"

/** @brief Read mixed-width Sudoku lines and report exact collection sizes. */
static void check_sudoku(void) {
  size_t count;
  const datamunge_datasets_SudokuCollection* collections = datamunge_datasets_sudoku_collections(&count);
  CHECK(count == 3);
  if (count == 3) {
    CHECK_STR(collections[0].name, "easy50");
    CHECK_STR(collections[1].name, "top95");
    CHECK_STR(collections[2].name, "hardest");
    CHECK(collections[0].count == 50 && collections[1].count == 95 && collections[2].count == 11);
  }
  const char split[] =
      "Grid 01\r\n123000000  \r\n."
      "........\n.........\n.........\n9 invalid prefix\n"
      ".........\n.........\n.........\n.........\n........9";
  const char blank[] =
      "000000000000000000000000000"
      "..........................."
      "000000000000000000000000000";
  char input[sizeof split + sizeof blank + 8];
  snprintf(input, sizeof input, "%s%s \r\n", split, blank);
  const datamunge_datasets_SudokuCollection expected = {"fixture", 2};
  datamunge_datasets_SudokuPuzzle puzzles[2];
  CHECK_OK(datamunge_datasets_sudoku_parse(datamunge_text_of(input), expected, puzzles));
  CHECK(puzzles[0].givens == 4);
  CHECK(strlen(puzzles[0].grid) == 81 && puzzles[0].grid[80] == '9');
  CHECK(memcmp(puzzles[0].grid, "123......", 9) == 0);
  CHECK(puzzles[1].givens == 0 && strspn(puzzles[1].grid, ".") == 81);
  CHECK_STATUS(datamunge_datasets_sudoku_parse(datamunge_text_of(split), expected, puzzles), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sudoku collection fixture holds 1 puzzles, expected 2");
  const datamunge_datasets_SudokuCollection one = {"fixture", 1};
  CHECK_STATUS(datamunge_datasets_sudoku_parse(datamunge_text_of(input), one, puzzles), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sudoku collection fixture holds 2 puzzles, expected 1");
  snprintf(input, sizeof input, "%s\n0", split);
  CHECK_STATUS(datamunge_datasets_sudoku_parse(datamunge_text_of(input), one, puzzles), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "sudoku collection fixture holds 1 puzzles, expected 1");
  CHECK_STATUS(datamunge_datasets_sudoku_parse(datamunge_text_of(blank), one, NULL), DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Copy pixel features in batch order, including a strided destination. */
static void check_image_column(void) {
  const double values[] = {8, 9, 10, 11, 12, 13};
  const datamunge_cvec_f64 pixels = datamunge_cvec_f64_of(values, 6);
  double copied[] = {-1, -1, -1};
  const datamunge_vec_f64 out = {copied, 2, 2};
  CHECK_OK(datamunge_datasets_image_batch_column(pixels, 3, 1, out));
  CHECK(copied[0] == 9 && copied[1] == -1 && copied[2] == 12);
  CHECK_STATUS(datamunge_datasets_image_batch_column(pixels, 3, 3, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_datasets_image_batch_column(
      datamunge_cvec_f64_of(values, 5), 3, 1, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_datasets_image_batch_column(
      datamunge_cvec_f64_of(NULL, 0), 3, 1, datamunge_vec_f64_of(NULL, 0)));
}

int main(void) {
  size_t count;
  const datamunge_datasets_CatalogEntry* entries = datamunge_datasets_catalog_entries(&count);
  CHECK(count == 92);
  size_t embedded = 0;
  for (size_t i = 0; i < count; ++i) {
    const datamunge_datasets_CatalogEntry* entry = &entries[i];
    if (i) CHECK(strcmp(entries[i - 1].name, entry->name) < 0);
    CHECK(datamunge_datasets_catalog_find(datamunge_text_of(entry->name)) == entry);
    if (entry->alias[0]) CHECK(datamunge_datasets_catalog_find(datamunge_text_of(entry->alias)) == entry);
    CHECK(entry->rows > 0 && entry->columns > 0 && entry->description[0]);
    if (entry->csv) {
      ++embedded;
      CHECK(entry->csv().count > 0);
    }
  }
  CHECK(embedded == 81);
  const datamunge_datasets_CatalogEntry* titanic = datamunge_datasets_catalog_find(datamunge_text_of("titanic"));
  const datamunge_datasets_CatalogEntry* r_titanic = datamunge_datasets_catalog_find(datamunge_text_of("Titanic"));
  CHECK(titanic && titanic->rows == 891);
  CHECK(r_titanic && r_titanic->rows == 32);
  const char name[] = {'T', 'o', 'o', 't', 'h', ' ', 'G', 'r', 'o', 'w', 't', 'h'};
  const datamunge_datasets_CatalogEntry* tooth = datamunge_datasets_catalog_find(datamunge_text_n(name, sizeof name));
  CHECK(tooth && strcmp(tooth->name, "tooth_growth") == 0);
  CHECK(datamunge_datasets_catalog_find(datamunge_text_of("missing")) == NULL);
  CHECK(datamunge_datasets_catalog_find(datamunge_text_of(NULL)) == NULL);

  const datamunge_datasets_UciSource* sources = datamunge_datasets_uci_sources(&count);
  CHECK(count == 142);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_datasets_UciSource* entry = &sources[i];
    if (i) CHECK(sources[i - 1].id < entry->id);
    CHECK(datamunge_datasets_find_uci(datamunge_text_of(entry->name)) == entry);
    CHECK(datamunge_datasets_find_uci(datamunge_text_of(entry->alias)) == entry);
    CHECK(strlen(entry->sha256) == 64 && entry->bytes > 0);
  }
  const datamunge_datasets_UciSource* iris = datamunge_datasets_find_uci(datamunge_text_of("uci_00053"));
  CHECK(iris && iris->id == 53 && iris->rows == 150 && iris->columns == 5 && iris->bytes == 4615);
  if (iris) {
    CHECK_STR(iris->name, "uci_53");
    CHECK_STR(iris->alias, "uci_iris");
    CHECK_STR(iris->doi, "10.24432/C56C76");
    CHECK_STR(iris->url, "https://archive.ics.uci.edu/static/public/53/data.csv");
  }
  CHECK(datamunge_datasets_find_uci(datamunge_text_of("uci_")) == NULL);
  CHECK(datamunge_datasets_find_uci(datamunge_text_of("uci_99999999999999999999999999")) == NULL);
  CHECK(datamunge_datasets_find_uci(datamunge_text_of("uci_Iris")) == NULL);
  CHECK(datamunge_datasets_find_uci(datamunge_text_of("uci_53more")) == NULL);
  check_sudoku();
  check_image_column();
  return check_finish();
}
