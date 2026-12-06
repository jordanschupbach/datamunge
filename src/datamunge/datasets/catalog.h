/** @file catalog.h
 *  @brief Native catalog lookup, Sudoku decoding and image column extraction. */
#ifndef DATAMUNGE_DATASETS_CATALOG_H
#define DATAMUNGE_DATASETS_CATALOG_H

#include "embedded_csv.h"
#include <datamunge/base/view.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable dataset metadata and its optional embedded CSV. */
typedef struct datamunge_datasets_CatalogEntry {
  const char* name;           /**< Canonical registry key. */
  size_t rows;                /**< Rows, images, or edges. */
  size_t columns;             /**< Columns, image features, or endpoints. */
  const char* storage;        /**< Storage kind used by the catalogue. */
  double size_mb;             /**< Approximate download size in MB. */
  const char* description;    /**< One-line description. */
  const char* alias;          /**< Exact R object name, or empty. */
  const char* string_columns; /**< Pipe-separated fields forced to text. */
  datamunge_datasets_EmbeddedCsv (*csv)(void); /**< Borrow an embedded CSV, when present. */
} datamunge_datasets_CatalogEntry;

/** @brief Borrow the immutable non-UCI registry in canonical name order.
 *  @param count Receives the entry count when non-NULL.
 *  @return Static entries valid for the lifetime of the library. */
DATAMUNGE_C_API const datamunge_datasets_CatalogEntry* datamunge_datasets_catalog_entries(size_t* count);

/** @brief Resolve a canonical key, exact alias, or normalized canonical name.
 *  Normalization folds ASCII uppercase and ignores spaces, underscores, dots and hyphens.
 *  @param name Borrowed dataset name.
 *  @return Static entry, or NULL for an unknown name. */
DATAMUNGE_C_API const datamunge_datasets_CatalogEntry* datamunge_datasets_catalog_find(datamunge_text name);

/** @brief Name and expected puzzle count of a pinned Sudoku file. */
typedef struct datamunge_datasets_SudokuCollection {
  const char* name; /**< File basename without the .txt suffix. */
  size_t count;     /**< Number of puzzles expected in that file. */
} datamunge_datasets_SudokuCollection;

/** @brief One decoded 9-by-9 Sudoku grid. */
typedef struct datamunge_datasets_SudokuPuzzle {
  char grid[82]; /**< Row-major digits and dots, followed by a NUL terminator. */
  size_t givens; /**< Number of nonblank cells. */
} datamunge_datasets_SudokuPuzzle;

/** @brief Borrow the pinned collections in catalog order.
 *  @param count Receives the number of collections when non-NULL.
 *  @return Immutable collection metadata valid for the lifetime of the library. */
DATAMUNGE_C_API const datamunge_datasets_SudokuCollection* datamunge_datasets_sudoku_collections(size_t* count);

/** @brief Read a collection of Sudoku grids, mapping zeroes to blanks.
 *
 *  Lines made of digits and dots contribute cells after trailing spaces and
 *  carriage returns are removed. Other lines are separators. Consecutive cells
 *  are split into grids of 81, and every grid must be complete.
 *  @param text Borrowed file contents.
 *  @param collection Name and expected number of grids.
 *  @param out Caller-owned array of collection.count grids, usable on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing input or output storage,
 *          or DATAMUNGE_RUNTIME_ERROR for an incomplete grid or wrong puzzle count. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_sudoku_parse(
    datamunge_text text, datamunge_datasets_SudokuCollection collection, datamunge_datasets_SudokuPuzzle* out);

/** @brief Copy one feature across a batch of consecutive images.
 *  @param pixels Borrowed pixels in the batch's feature order, image by image.
 *  @param features Number of values per image.
 *  @param column Zero-based feature index.
 *  @param out Destination, one value per image to copy, with no overlap with pixels.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid column or insufficient storage. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_image_batch_column(
    datamunge_cvec_f64 pixels, size_t features, size_t column, datamunge_vec_f64 out);

DATAMUNGE_C_END
#endif
