/** @file csv.h
 *  @brief Quoted text tables and fitted tabular feature encoding. C++: csv.hpp. */
#ifndef DATAMUNGE_NN_CSV_H
#define DATAMUNGE_NN_CSV_H

#include <datamunge/base/text.h>
#include <datamunge/nn/binary.h>
#include <stdbool.h>

DATAMUNGE_C_BEGIN

/** @brief Owned rectangular CSV table. Release with datamunge_nn_CsvTable_free(). */
typedef struct datamunge_nn_CsvTable datamunge_nn_CsvTable;

/** @brief Retrieve one cell from an externally stored table.
 *  @param table User-supplied table context.
 *  @param row Zero-based data row, excluding the header.
 *  @param column Zero-based column.
 *  @param out Receives a borrowed cell view valid for the duration of the calling operation.
 *  @return DATAMUNGE_OK or an error, including DATAMUNGE_OUT_OF_RANGE for an invalid index. */
typedef datamunge_status (*datamunge_nn_CsvCell)(
    const void* table, size_t row, size_t column, datamunge_text* out);

/** @brief Borrow a header and a cell reader from either a native or an external table.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvView view = {0};
 *  @endcode
 *  @see datamunge_nn_CsvTable_view() */
typedef struct datamunge_nn_CsvView {
  const datamunge_text* headers; /**< Column names in source order. */
  size_t columns;              /**< Number of headers and columns. */
  size_t rows;                 /**< Number of data rows. */
  datamunge_nn_CsvCell cell;     /**< Callback that checks both indices. */
  const void* table;           /**< Borrowed context for the reader. */
} datamunge_nn_CsvView;

/** @brief Parse a CSV with a unique, nonempty header and rectangular rows.
 *  Preserves field whitespace and embedded line endings. Supports escaped
 *  quotes, LF or CRLF row endings, and an optional UTF-8 BOM.
 *  @param text Bytes to parse, without a required trailing NUL.
 *  @param delimiter Field separator. Quote, LF, CR and NUL are invalid.
 *  @param out Receives an owned table on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvTable* table = NULL;
 *  datamunge_nn_csv_parse(datamunge_text_of("age,city\n7,\"A,B\"\n"), ',', &table);
 *  datamunge_nn_CsvTable_free(table);
 *  @endcode
 *  @par Reference
 *  Shafranovich (2005), RFC 4180, https://www.rfc-editor.org/rfc/rfc4180 . */
DATAMUNGE_C_API datamunge_status datamunge_nn_csv_parse(
    datamunge_text text, char delimiter, datamunge_nn_CsvTable** out);

/** @brief Read up to 128 MiB from a path and parse the bytes as CSV.
 *  @param path NUL-terminated native path.
 *  @param delimiter Field separator.
 *  @param out Receives an owned table on success.
 *  @return DATAMUNGE_OK or an I/O, parse, extent or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvTable* table = NULL;
 *  #if defined(_WIN32)
 *  datamunge_nn_csv_load(L"features.csv", ',', &table);
 *  #else
 *  datamunge_nn_csv_load("features.csv", ',', &table);
 *  #endif
 *  datamunge_nn_CsvTable_free(table);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_csv_load(
    const datamunge_nn_PathChar* path, char delimiter, datamunge_nn_CsvTable** out);

/** @brief Release an owned table and its cell storage.
 *  @param table Owned table, or NULL.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvTable* table = NULL;
 *  datamunge_nn_csv_parse(datamunge_text_of("age\n7"), ',', &table);
 *  datamunge_nn_CsvTable_free(table);
 *  @endcode
 *  @see datamunge_nn_csv_parse() */
DATAMUNGE_C_API void datamunge_nn_CsvTable_free(datamunge_nn_CsvTable* table);

/** @brief Borrow all table metadata and a cell reader until the table is freed.
 *  @param table Parsed table, or NULL for an empty view.
 *  @return View with the same lifetime as the table.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvTable* table = NULL;
 *  datamunge_nn_csv_parse(datamunge_text_of("age\n7"), ',', &table);
 *  datamunge_nn_CsvView view = datamunge_nn_CsvTable_view(table);
 *  datamunge_text cell;
 *  if (view.rows) view.cell(view.table, 0, 0, &cell);
 *  datamunge_nn_CsvTable_free(table);
 *  @endcode
 *  @see datamunge_nn_CsvView */
DATAMUNGE_C_API datamunge_nn_CsvView datamunge_nn_CsvTable_view(const datamunge_nn_CsvTable* table);

/** @brief Find the first exact match for a column name.
 *  @param view Table metadata. The cell reader is unused.
 *  @param name Case-sensitive header name.
 *  @param out Receives the zero-based column.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  const datamunge_text header[] = {datamunge_text_of("age"), datamunge_text_of("city")};
 *  const datamunge_nn_CsvView view = {header, 2, 0, NULL, NULL};
 *  size_t column;
 *  datamunge_nn_csv_column(view, datamunge_text_of("city"), &column);
 *  @endcode
 *  @see datamunge_nn_CsvTable_view() */
DATAMUNGE_C_API datamunge_status datamunge_nn_csv_column(
    datamunge_nn_CsvView view, datamunge_text name, size_t* out);

/** @brief Read one finite decimal number or mark a missing field.
 *  Space, tab, CR and LF are trimmed. An empty result is missing.
 *  @param text Cell bytes.
 *  @param value Receives the parsed double, or zero for a missing cell.
 *  @param present Receives true for a numeric cell.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_OVERFLOW.
 *  @par Example
 *  @code{.c}
 *  double value;
 *  bool present;
 *  datamunge_nn_csv_numeric(datamunge_text_of(" +1.25e2 "), &value, &present);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_csv_numeric(datamunge_text text, double* value, bool* present);

/** @brief Choose the encoding of an input column. */
typedef enum datamunge_nn_FeatureKind {
  DATAMUNGE_NN_FEATURE_NUMERIC,     /**< Standardized value and missing indicator. */
  DATAMUNGE_NN_FEATURE_CATEGORICAL /**< Missing, unknown and known-category indicators. */
} datamunge_nn_FeatureKind;

/** @brief Specify the input name and its encoding. */
typedef struct datamunge_nn_FeatureSpec {
  datamunge_text name;          /**< Exact input column name. */
  int kind;                     /**< A datamunge_nn_FeatureKind code. */
} datamunge_nn_FeatureSpec;

/** @brief Borrowed fitted state of one named feature. */
typedef struct datamunge_nn_FittedFeature {
  datamunge_nn_FeatureSpec spec;    /**< Input column and encoding. */
  double mean;                    /**< Observed training mean, zero if missing. */
  double scale;                   /**< Population deviation with unit fallback. */
  const datamunge_text* vocabulary; /**< Sorted nonempty training categories. */
  size_t vocabulary_size;          /**< Number of learned categories. */
} datamunge_nn_FittedFeature;

/** @brief Immutable fitted state, owned independently of the training table. */
typedef struct datamunge_nn_FeatureColumns datamunge_nn_FeatureColumns;

/** @brief Fit moments and vocabularies using only the specified training rows.
 *  A repeated row is a repeated observation. Specs remain in caller order.
 *  @param view Borrowed table.
 *  @param rows Selected training indices.
 *  @param row_count Positive number of row indices.
 *  @param specs Unique column specifications.
 *  @param spec_count Positive number of specs.
 *  @param out Receives owned fitted columns on success.
 *  @return DATAMUNGE_OK or an argument, callback, extent or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_CsvTable* table = NULL;
 *  datamunge_nn_FeatureColumns* fitted = NULL;
 *  const datamunge_nn_FeatureSpec spec = {datamunge_text_of("age"), DATAMUNGE_NN_FEATURE_NUMERIC};
 *  const size_t rows[] = {0, 1};
 *  if (datamunge_nn_csv_parse(datamunge_text_of("age\n1\n3\n"), ',', &table) == DATAMUNGE_OK)
 *    datamunge_nn_FeatureColumns_fit(datamunge_nn_CsvTable_view(table), rows, 2, &spec, 1, &fitted);
 *  if (fitted) {
 *    size_t feature_count, output_width;
 *    datamunge_nn_FeatureColumns_features(fitted, &feature_count);
 *    datamunge_nn_FeatureColumns_names(fitted, &output_width);
 *    float encoded[4];
 *    datamunge_nn_FeatureColumns_transform(fitted, datamunge_nn_CsvTable_view(table), rows, 2, encoded);
 *  }
 *  datamunge_nn_FeatureColumns_free(fitted);
 *  datamunge_nn_CsvTable_free(table);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_FeatureColumns_fit(
    datamunge_nn_CsvView view, const size_t* rows, size_t row_count,
    const datamunge_nn_FeatureSpec* specs, size_t spec_count, datamunge_nn_FeatureColumns** out);

/** @brief Release fitted columns and their metadata.
 *  @param fitted Owned fitted state, or NULL.
 *  @see datamunge_nn_FeatureColumns_fit() */
DATAMUNGE_C_API void datamunge_nn_FeatureColumns_free(datamunge_nn_FeatureColumns* fitted);

/** @brief Borrow the fitted features in specification order.
 *  @param fitted Fitted state.
 *  @param count Optional destination for the number of features.
 *  @return Array valid until the fitted state is freed. NULL for an absent state. */
DATAMUNGE_C_API const datamunge_nn_FittedFeature* datamunge_nn_FeatureColumns_features(
    const datamunge_nn_FeatureColumns* fitted, size_t* count);

/** @brief Borrow the encoded column names in output order.
 *  @param fitted Fitted state.
 *  @param count Optional destination for the output width.
 *  @return Array valid until the fitted state is freed. NULL for an absent state. */
DATAMUNGE_C_API const datamunge_text* datamunge_nn_FeatureColumns_names(
    const datamunge_nn_FeatureColumns* fitted, size_t* count);

/** @brief Encode selected rows into a packed Float32 matrix without refitting.
 *  Numeric missing values produce zero with the missing indicator set.
 *  Categorical columns have distinct missing and unknown buckets.
 *  @param fitted Fitted state.
 *  @param view Compatible table, with columns in any order.
 *  @param rows Selected row indices, in output order.
 *  @param row_count Number of requested rows. Zero is permitted.
 *  @param out Packed writable storage for row_count times output width floats.
 *  @return DATAMUNGE_OK or a state, argument, callback or extent error.
 *          Array output may be partially written on error.
 *  @see datamunge_nn_FeatureColumns_fit() */
DATAMUNGE_C_API datamunge_status datamunge_nn_FeatureColumns_transform(
    const datamunge_nn_FeatureColumns* fitted, datamunge_nn_CsvView view,
    const size_t* rows, size_t row_count, float* out);

DATAMUNGE_C_END
#endif
