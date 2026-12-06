/** @file catalog.c
 *  @brief Dataset metadata, normalized lookup and table decoding. */
#include "catalog.h"
#include <stdbool.h>

/** @brief Non-UCI datasets, sorted by canonical name at generation time. */
static const datamunge_datasets_CatalogEntry entries[] = {
#include "catalog_entries.inc"
};

const datamunge_datasets_CatalogEntry* datamunge_datasets_catalog_entries(size_t* count) {
  if (count) *count = sizeof entries / sizeof entries[0];
  return entries;
}

/** @brief Match a complete borrowed name against a literal. */
static bool exact(datamunge_text name, const char* literal) {
  return name.size == strlen(literal) && memcmp(name.data, literal, name.size) == 0;
}

/** @brief Return the next folded name byte, or -1 after the last significant byte. */
static int normalized_byte(datamunge_text* name) {
  while (name->size) {
    const unsigned char ch = (unsigned char)*name->data++;
    --name->size;
    if (ch == '_' || ch == '-' || ch == ' ' || ch == '.') continue;
    return ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch;
  }
  return -1;
}

/** @brief Compare normalized names without temporary strings. */
static bool equal_normalized(datamunge_text left, datamunge_text right) {
  for (;;) {
    const int ch = normalized_byte(&left);
    if (ch != normalized_byte(&right)) return false;
    if (ch == -1) return true;
  }
}

const datamunge_datasets_CatalogEntry* datamunge_datasets_catalog_find(datamunge_text name) {
  if (!name.data || !name.size) return NULL;
  const size_t count = sizeof entries / sizeof entries[0];
  for (size_t i = 0; i < count; ++i)
    if (exact(name, entries[i].name)) return &entries[i];
  for (size_t i = 0; i < count; ++i)
    if (exact(name, entries[i].alias)) return &entries[i];
  for (size_t i = 0; i < count; ++i)
    if (equal_normalized(name, datamunge_text_of(entries[i].name))) return &entries[i];
  return NULL;
}

/** @brief Pinned Norvig collections in display order. */
static const datamunge_datasets_SudokuCollection sudoku_collections[] = {
    {"easy50", 50}, {"top95", 95}, {"hardest", 11},
};

const datamunge_datasets_SudokuCollection* datamunge_datasets_sudoku_collections(size_t* count) {
  if (count) *count = sizeof sudoku_collections / sizeof sudoku_collections[0];
  return sudoku_collections;
}

/** @brief Test whether a byte is a digit or blank marker in a collection grid. */
static bool sudoku_cell(char ch) {
  return (ch >= '0' && ch <= '9') || ch == '.';
}

datamunge_status datamunge_datasets_sudoku_parse(
    datamunge_text text, datamunge_datasets_SudokuCollection collection, datamunge_datasets_SudokuPuzzle* out) {
  if ((text.size && !text.data) || !collection.name || (collection.count && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing sudoku collection input or output");
  size_t count = 0;
  size_t filled = 0;
  datamunge_datasets_SudokuPuzzle puzzle = {{0}, 0};
  for (size_t start = 0; start < text.size;) {
    const char* line = text.data + start;
    const char* newline = (const char*)memchr(line, '\n', text.size - start);
    size_t length = newline ? (size_t)(newline - line) : text.size - start;
    start += length;
    if (newline) ++start;
    while (length && (line[length - 1] == '\r' || line[length - 1] == ' ')) --length;
    size_t cell = 0;
    while (cell < length && sudoku_cell(line[cell])) ++cell;
    if (cell != length) continue;
    for (cell = 0; cell < length; ++cell) {
      const char digit = line[cell] == '0' ? '.' : line[cell];
      puzzle.grid[filled++] = digit;
      puzzle.givens += digit != '.';
      if (filled == sizeof puzzle.grid - 1) {
        if (count < collection.count) out[count] = puzzle;
        ++count;
        filled = 0;
        puzzle.givens = 0;
      }
    }
  }
  if (count != collection.count || filled)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "sudoku collection %s holds %zu puzzles, expected %zu",
                           collection.name, count, collection.count);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_image_batch_column(
    datamunge_cvec_f64 pixels, size_t features, size_t column, datamunge_vec_f64 out) {
  if (column >= features || (out.size && (!pixels.data || !out.data || features > pixels.size / out.size)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid image batch column or storage");
  for (size_t row = 0; row < out.size; ++row)
    *datamunge_vec_f64_at(out, row) = datamunge_cvec_f64_get(pixels, row * features + column);
  return DATAMUNGE_OK;
}
