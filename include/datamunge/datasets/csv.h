/** @file csv.h
 *  @brief Streaming CSV record parser for borrowed text and files. */
#ifndef DATAMUNGE_DATASETS_CSV_H
#define DATAMUNGE_DATASETS_CSV_H

#include <datamunge/base/text.h>
#include <stdbool.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Owns the position and reusable record storage for a CSV input. */
typedef struct datamunge_datasets_CsvParser datamunge_datasets_CsvParser;

/** @brief One field from a CSV record. */
typedef struct datamunge_datasets_CsvField {
  datamunge_text text;   /**< Unquoted bytes, with doubled quotes decoded. */
  bool           quoted; /**< Whether the input field was quoted. */
} datamunge_datasets_CsvField;

/** @brief Borrowed fields from one CSV record. */
typedef struct datamunge_datasets_CsvRecord {
  const datamunge_datasets_CsvField* fields; /**< Field views in input order. */
  size_t                             count;  /**< Number of fields, zero at end of input. */
  uint64_t line; /**< One-based line where the record began, zero at end. */
} datamunge_datasets_CsvRecord;

/** @brief Start parsing a borrowed CSV document.
 *  @param text Input bytes, valid until the parser is freed.
 *  @param delimiter Single-byte field separator.
 *  @param out Receives the parser on success. Release with datamunge_datasets_CsvParser_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_datasets_CsvParser* parser = NULL;
 *  const datamunge_text text = datamunge_text_of("a,b\n");
 *  if (datamunge_datasets_CsvParser_from_text(text, ',', &parser) == DATAMUNGE_OK) {
 *    datamunge_datasets_CsvRecord row;
 *    const datamunge_status status = datamunge_datasets_CsvParser_next(parser, &row);
 *    if (status == DATAMUNGE_OK) {
 *      // row.count == 2, and row.fields[0].text is "a".
 *    }
 *    datamunge_datasets_CsvParser_free(parser);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvParser_from_text(
    datamunge_text                 text,
    char                           delimiter,
    datamunge_datasets_CsvParser** out);

/** @brief Open a CSV file and read it in bounded blocks.
 *  @param path NUL-terminated filename.
 *  @param delimiter Single-byte field separator.
 *  @param out Receives the parser on success. Release with datamunge_datasets_CsvParser_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or DATAMUNGE_IO_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvParser_open(
    const char*                    path,
    char                           delimiter,
    datamunge_datasets_CsvParser** out);

/** @brief Read the next record, skipping blank lines and an initial UTF-8 BOM.
 *
 *  A quoted field can span lines, and CRLF and LF record endings are accepted.
 *  Returned fields and their text are valid until the next read or free. The
 *  parser is exhausted after a parsing, allocation, or I/O error.
 *
 *  @param parser Parser to advance.
 *  @param out Receives the borrowed record on success, with zero fields at EOF.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY,
 *          DATAMUNGE_RUNTIME_ERROR for an unterminated quote, or DATAMUNGE_IO_ERROR. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvParser_next(
    datamunge_datasets_CsvParser* parser,
    datamunge_datasets_CsvRecord* out);

/** @brief Release the parser and close its file, if any.
 *  @param parser Parser to free. NULL is accepted. */
DATAMUNGE_C_API void datamunge_datasets_CsvParser_free(datamunge_datasets_CsvParser* parser);

/** @brief Validated column names and rules shared by CSV batches. */
typedef struct datamunge_datasets_CsvSchema datamunge_datasets_CsvSchema;

/** @brief One owning batch of decoded CSV cells. */
typedef struct datamunge_datasets_CsvTable datamunge_datasets_CsvTable;

/** @brief Rules for recognizing missing cells and forcing text columns. */
typedef struct datamunge_datasets_CsvTyping {
  const datamunge_text* missing; /**< Exact missing-value spellings compared with trimmed fields. */
  size_t                missing_count;     /**< Number of missing-value spellings. */
  const datamunge_text* text_columns;      /**< Column names forced to text. */
  size_t                text_column_count; /**< Number of forced column names. */
} datamunge_datasets_CsvTyping;

/** @brief Classification of a decoded CSV cell, independent of its column type. */
typedef enum datamunge_datasets_CsvKind {
  DATAMUNGE_DATASETS_CSV_MISSING, /**< The trimmed field matches a configured missing value. */
  DATAMUNGE_DATASETS_CSV_NUMBER,  /**< An unquoted decimal or non-finite number. */
  DATAMUNGE_DATASETS_CSV_TEXT     /**< A quoted or nonnumeric field. */
} datamunge_datasets_CsvKind;

/** @brief A cell from an owning CSV table. */
typedef struct datamunge_datasets_CsvCell {
  datamunge_text             text;   /**< Original decoded bytes, including any spaces. */
  double                     number; /**< Parsed value, valid for numeric cells. */
  datamunge_datasets_CsvKind kind;   /**< Missing, numeric, or text classification. */
} datamunge_datasets_CsvCell;

/** @brief Borrowed row-major storage from a CSV table. */
typedef struct datamunge_datasets_CsvTableView {
  const datamunge_datasets_CsvCell* cells;   /**< @p rows times @p columns cells. */
  size_t                            rows;    /**< Number of complete records. */
  size_t                            columns; /**< Width of each record. */
} datamunge_datasets_CsvTableView;

/** @brief Create a schema from the first record's header or width.
 *  Duplicate names are checked after trimming spaces and tabs.
 *  @param first First record, with count zero for empty input.
 *  @param header Use the record fields as names. Otherwise synthesize V1, V2, and so on.
 *  @param typing Borrowed rules. Missing-value views and their bytes must outlive the schema.
 *                Forced column names are used during this call.
 *  @param out Receives an owning schema on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or
 *          DATAMUNGE_RUNTIME_ERROR for duplicate column names. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvSchema_create(
    datamunge_datasets_CsvRecord   first,
    bool                           header,
    datamunge_datasets_CsvTyping   typing,
    datamunge_datasets_CsvSchema** out);

/** @brief Release column names and schema storage.
 *  @param schema Schema to release. NULL is accepted. */
DATAMUNGE_C_API void datamunge_datasets_CsvSchema_free(datamunge_datasets_CsvSchema* schema);

/** @brief Borrow the names from a validated schema.
 *  @param schema Schema to inspect.
 *  @param count Receives the number of columns. May be NULL.
 *  @return Name views valid until the schema is freed. */
DATAMUNGE_C_API const datamunge_text* datamunge_datasets_CsvSchema_names(
    const datamunge_datasets_CsvSchema* schema,
    size_t*                             count);

/** @brief Create an empty batch for a schema.
 *  @param schema Borrowed schema that must outlive the table.
 *  @param out Receives an owning table on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvTable_create(
    const datamunge_datasets_CsvSchema* schema,
    datamunge_datasets_CsvTable**       out);

/** @brief Release the table and its cell storage.
 *  @param table Table to release. NULL is accepted. */
DATAMUNGE_C_API void datamunge_datasets_CsvTable_free(datamunge_datasets_CsvTable* table);

/** @brief Copy and classify one complete record.
 *  @param table Table to append to.
 *  @param record Borrowed record with one field per column.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY or
 *          DATAMUNGE_RUNTIME_ERROR for an unexpected record width. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_CsvTable_append(
    datamunge_datasets_CsvTable* table,
    datamunge_datasets_CsvRecord record);

/** @brief Borrow the table cells.
 *  @param table Table to inspect.
 *  @return Array view valid until the next append or free. */
DATAMUNGE_C_API datamunge_datasets_CsvTableView
datamunge_datasets_CsvTable_view(const datamunge_datasets_CsvTable* table);

/** @brief Infer whether a column is numeric in the current batch.
 *  @param table Sample table to inspect.
 *  @param column Zero-based column index.
 *  @return True if the column is eligible for inference, contains at least one numeric
 *          cell, and every nonmissing cell is numeric. */
DATAMUNGE_C_API bool datamunge_datasets_CsvTable_numeric(
    const datamunge_datasets_CsvTable* table,
    size_t                             column);

/** @brief Check a column in a later batch against its inferred numeric type.
 *  @param table Batch to inspect.
 *  @param column Zero-based column index.
 *  @return DATAMUNGE_OK, DATAMUNGE_OUT_OF_RANGE, or DATAMUNGE_RUNTIME_ERROR naming
 *          the first incompatible cell and its source line. */
DATAMUNGE_C_API datamunge_status
datamunge_datasets_CsvTable_check_numeric(const datamunge_datasets_CsvTable* table, size_t column);

/** @brief Append one CSV record, including its terminating LF.
 *
 *  Numeric cells use shortest round-trip decimal notation; missing cells are
 *  written as NA. Text cells containing the separator, quotes, line endings
 *  or leading/trailing spaces are quoted, and embedded quotes are doubled.
 *
 *  @param out Output buffer initialized with {0} or by a previous append.
 *  @param cells Borrowed cells whose text does not alias @p out.
 *  @param count Number of fields, including zero for a blank line.
 *  @param delimiter Single-byte field separator.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY.
 *          A failed allocation leaves the buffer marked as failed.
 *  @par Example
 *  @code
 *  datamunge_text_buffer out = {0};
 *  const datamunge_datasets_CsvCell name = {
 *      {"a,b", 3}, 0, DATAMUNGE_DATASETS_CSV_TEXT};
 *  datamunge_datasets_csv_append_row(&out, &name, 1, ',');
 *  // out.data contains "\"a,b\"\n" on success.
 *  datamunge_text_buffer_free(&out);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_datasets_csv_append_row(
    datamunge_text_buffer*            out,
    const datamunge_datasets_CsvCell* cells,
    size_t                            count,
    char                              delimiter);

DATAMUNGE_C_END
#endif
