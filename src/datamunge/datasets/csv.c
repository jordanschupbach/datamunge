/** @file csv.c
 *  @brief Shared record splitting, schema validation, and CSV column typing. */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/datasets/csv.h>
#include <errno.h>
#include <fenv.h>
#include <inttypes.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/** @brief CSV input cursor and scratch buffers retained across records. */
struct datamunge_datasets_CsvParser {
  FILE*                        file;           /**< Owned file, or NULL for borrowed text. */
  const unsigned char*         input;          /**< Text input or current file block. */
  size_t                       position;       /**< Next byte in the current block. */
  size_t                       length;         /**< Length of the current block. */
  unsigned char                block[4096];    /**< File input buffer. */
  char                         delimiter;      /**< Field separator. */
  bool                         finished;       /**< End of input or a terminal error. */
  uint64_t                     line;           /**< Number of completed physical lines. */
  char*                        bytes;          /**< All decoded field bytes, each NUL-terminated. */
  size_t                       used;           /**< Bytes written for the current record. */
  size_t                       byte_capacity;  /**< Allocated bytes. */
  datamunge_datasets_CsvField* fields;         /**< Current record's fields. */
  size_t                       count;          /**< Fields written for the current record. */
  size_t                       field_capacity; /**< Allocated field slots. */
};

/** @brief Allocate a zeroed parser and set its separator. */
static datamunge_datasets_CsvParser* create_parser(char delimiter) {
  datamunge_datasets_CsvParser* parser = datamunge_calloc(1, sizeof *parser);
  if (parser)
    parser->delimiter = delimiter;
  return parser;
}

/** @brief Populate the next block from the file. */
static void refill(datamunge_datasets_CsvParser* parser) {
  parser->position = 0;
  parser->length   = fread(parser->block, 1, sizeof parser->block, parser->file);
}

/** @brief Check the input prefix for an optional UTF-8 BOM. */
static void skip_bom(datamunge_datasets_CsvParser* parser) {
  if (parser->length >= 3 && memcmp(parser->input, "\xef\xbb\xbf", 3) == 0)
    parser->position = 3;
}

datamunge_status datamunge_datasets_CsvParser_from_text(
    datamunge_text                 text,
    char                           delimiter,
    datamunge_datasets_CsvParser** out) {
  if (!out || (!text.data && text.size != 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV input");
  datamunge_datasets_CsvParser* parser = create_parser(delimiter);
  if (!parser)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV parser");
  parser->input  = (const unsigned char*)text.data;
  parser->length = text.size;
  skip_bom(parser);
  *out = parser;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_CsvParser_open(
    const char*                    path,
    char                           delimiter,
    datamunge_datasets_CsvParser** out) {
  if (!path || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV path or output");
  datamunge_datasets_CsvParser* parser = create_parser(delimiter);
  if (!parser)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV parser");
#ifdef _MSC_VER
  (void)fopen_s(&parser->file, path, "rb");
#else
  parser->file = fopen(path, "rb");
#endif
  if (!parser->file) {
    datamunge_free(parser);
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open CSV file %s", path);
  }
  parser->input = parser->block;
  refill(parser);
  skip_bom(parser);
  *out = parser;
  return DATAMUNGE_OK;
}

void datamunge_datasets_CsvParser_free(datamunge_datasets_CsvParser* parser) {
  if (!parser)
    return;
  if (parser->file)
    fclose(parser->file);
  datamunge_free(parser->bytes);
  datamunge_free(parser->fields);
  datamunge_free(parser);
}

/** @brief Peek at the next unsigned byte or EOF. */
static int peek_byte(datamunge_datasets_CsvParser* parser) {
  if (parser->position == parser->length && parser->file && !feof(parser->file) &&
      !ferror(parser->file))
    refill(parser);
  return parser->position < parser->length ? parser->input[parser->position] : EOF;
}

/** @brief Consume one byte, leaving the position unchanged at EOF. */
static int take_byte(datamunge_datasets_CsvParser* parser) {
  const int byte = peek_byte(parser);
  if (byte != EOF)
    ++parser->position;
  return byte;
}

/** @brief Double the allocation when an append fills an array. */
static void* grow(void* data, size_t* capacity, size_t element_size) {
  const size_t maximum = SIZE_MAX / element_size;
  if (*capacity == maximum)
    return NULL;
  const size_t next    = *capacity == 0 ? 16 : *capacity > maximum / 2 ? maximum : *capacity * 2;
  void*        resized = datamunge_realloc(data, next * element_size);
  if (resized)
    *capacity = next;
  return resized;
}

/** @brief Append one byte to the decoded text storage. */
static bool append_byte(datamunge_datasets_CsvParser* parser, char byte) {
  if (parser->used == parser->byte_capacity) {
    char* bytes = grow(parser->bytes, &parser->byte_capacity, sizeof *bytes);
    if (!bytes)
      return false;
    parser->bytes = bytes;
  }
  parser->bytes[parser->used++] = byte;
  return true;
}

/** @brief Save a field length and terminate its text. */
static bool finish_field(datamunge_datasets_CsvParser* parser, size_t start, bool quoted) {
  if (parser->count == parser->field_capacity) {
    datamunge_datasets_CsvField* fields =
        grow(parser->fields, &parser->field_capacity, sizeof *fields);
    if (!fields)
      return false;
    parser->fields = fields;
  }
  const size_t length = parser->used - start;
  if (!append_byte(parser, '\0'))
    return false;
  parser->fields[parser->count++] = (datamunge_datasets_CsvField){{NULL, length}, quoted};
  return true;
}

/** @brief Publish stable field pointers after all scratch allocations have finished. */
static void finish_record(
    datamunge_datasets_CsvParser* parser,
    uint64_t                      line,
    datamunge_datasets_CsvRecord* out) {
  const char* byte = parser->bytes;
  for (size_t i = 0; i < parser->count; ++i) {
    parser->fields[i].text.data = byte;
    byte += parser->fields[i].text.size + 1;
  }
  *out = (datamunge_datasets_CsvRecord){parser->fields, parser->count, line};
}

datamunge_status datamunge_datasets_CsvParser_next(
    datamunge_datasets_CsvParser* parser,
    datamunge_datasets_CsvRecord* out) {
  if (!parser || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV parser or output");
  *out = (datamunge_datasets_CsvRecord){0};
  if (parser->finished)
    return DATAMUNGE_OK;
  parser->used  = 0;
  parser->count = 0;

  int byte = peek_byte(parser);
  while (byte == '\r' || byte == '\n') {
    ++parser->position;
    if (byte == '\n')
      ++parser->line;
    byte = peek_byte(parser);
  }
  const uint64_t line = parser->line + 1;
  if (byte == EOF) {
    parser->finished = true;
    return parser->file && ferror(parser->file)
               ? datamunge_error(DATAMUNGE_IO_ERROR, "CSV line %" PRIu64 ": cannot read file", line)
               : DATAMUNGE_OK;
  }

  size_t start  = 0;
  bool   quoted = false, in_quotes = false, after_quote = false, only_spaces = true;
  for (;;) {
    byte = take_byte(parser);
    if (byte == EOF) {
      parser->finished = true;
      if (parser->file && ferror(parser->file))
        return datamunge_error(DATAMUNGE_IO_ERROR, "CSV line %" PRIu64 ": cannot read file", line);
      if (in_quotes)
        return datamunge_error(
            DATAMUNGE_RUNTIME_ERROR, "CSV line %" PRIu64 ": unterminated quoted field", line);
      if (!finish_field(parser, start, quoted))
        break;
      finish_record(parser, line, out);
      return DATAMUNGE_OK;
    }
    const char ch = (char)byte;
    if (in_quotes) {
      if (ch == '"') {
        if (peek_byte(parser) != '"') {
          in_quotes   = false;
          after_quote = true;
          continue;
        }
        ++parser->position;
      }
      if (ch == '\n')
        ++parser->line;
      if (!append_byte(parser, ch))
        break;
    } else if (ch == parser->delimiter || ch == '\n') {
      if (!finish_field(parser, start, quoted))
        break;
      if (ch != parser->delimiter) {
        ++parser->line;
        finish_record(parser, line, out);
        return DATAMUNGE_OK;
      }
      start       = parser->used;
      quoted      = false;
      after_quote = false;
      only_spaces = true;
    } else if (ch == '"' && only_spaces && !after_quote) {
      parser->used = start;
      quoted       = true;
      in_quotes    = true;
    } else if (ch != '\r' && !(after_quote && ch == ' ')) {
      if (ch != ' ')
        only_spaces = false;
      if (!append_byte(parser, ch))
        break;
    }
  }
  parser->finished = true;
  return datamunge_error(DATAMUNGE_NO_MEMORY, "CSV line %" PRIu64 ": cannot allocate record", line);
}

/** @brief Owned names and fixed typing rules shared by all batches of one input. */
struct datamunge_datasets_CsvSchema {
  datamunge_text*       names;         /**< Owned column names. */
  bool*                 forced_text;   /**< Columns excluded from numeric inference. */
  size_t                columns;       /**< Number of names and flags. */
  const datamunge_text* missing;       /**< Borrowed missing-value spellings. */
  size_t                missing_count; /**< Number of missing-value spellings. */
};

/** @brief Decoded cells and source line numbers for one batch. */
struct datamunge_datasets_CsvTable {
  const datamunge_datasets_CsvSchema* schema;        /**< Borrowed schema. */
  datamunge_datasets_CsvCell*         cells;         /**< Owned row-major cells. */
  uint64_t*                           lines;         /**< Owned source line numbers. */
  size_t                              rows;          /**< Number of complete records. */
  size_t                              cell_capacity; /**< Allocated cell slots. */
  size_t                              line_capacity; /**< Allocated line slots. */
};

/** @brief Trim the spaces and tabs used by CSV names and missing-value rules. */
static datamunge_text trim(datamunge_text text) {
  while (text.size && (*text.data == ' ' || *text.data == '\t')) {
    ++text.data;
    --text.size;
  }
  while (text.size && (text.data[text.size - 1] == ' ' || text.data[text.size - 1] == '\t'))
    --text.size;
  return text;
}

/** @brief Check that a view supplies bytes when its length is nonzero. */
static bool readable(datamunge_text text) {
  return text.size == 0 || text.data != NULL;
}

/** @brief Compare views by length and byte contents. */
static bool equal_text(datamunge_text a, datamunge_text b) {
  return a.size == b.size && (a.size == 0 || memcmp(a.data, b.data, a.size) == 0);
}

/** @brief Compare a view to a list of exact spellings. */
static bool contains_text(const datamunge_text* list, size_t count, datamunge_text needle) {
  for (size_t i = 0; i < count; ++i)
    if (equal_text(list[i], needle))
      return true;
  return false;
}

/** @brief Limit diagnostic field precision to the printf() argument range. */
static int printable_length(datamunge_text text) {
  return text.size > INT_MAX ? INT_MAX : (int)text.size;
}

void datamunge_datasets_CsvSchema_free(datamunge_datasets_CsvSchema* schema) {
  if (!schema)
    return;
  if (schema->names)
    for (size_t i = 0; i < schema->columns; ++i)
      datamunge_free((void*)schema->names[i].data);
  datamunge_free(schema->names);
  datamunge_free(schema->forced_text);
  datamunge_free(schema);
}

/** @brief Copy or synthesize names, reporting the first duplicate in input order. */
static datamunge_status load_names(
    datamunge_datasets_CsvSchema* schema,
    datamunge_datasets_CsvRecord  first,
    bool                          header,
    datamunge_datasets_CsvTyping  typing,
    size_t*                       seen) {
  const size_t slots = first.count * 2 + 1;
  for (size_t i = 0; i < first.count; ++i) {
    char           generated[32];
    datamunge_text name;
    if (header) {
      if (!readable(first.fields[i].text))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV column name");
      name        = trim(first.fields[i].text);
      size_t slot = (size_t)(datamunge_algorithms_fnv1a_64(name) % slots);
      while (seen[slot]) {
        if (equal_text(name, schema->names[seen[slot] - 1]))
          return datamunge_error(
              DATAMUNGE_RUNTIME_ERROR,
              "CSV line %" PRIu64 ": duplicate column name \"%.*s\"",
              first.line,
              printable_length(name),
              name.data ? name.data : "");
        if (++slot == slots)
          slot = 0;
      }
      seen[slot] = i + 1;
    } else {
      const int length = datamunge_text_snprintf(generated, sizeof generated, "V%zu", i + 1);
      name             = datamunge_text_n(generated, (size_t)length);
    }
    char* copy;
    DATAMUNGE_TRY(datamunge_text_dup(name, &copy));
    schema->names[i]       = datamunge_text_n(copy, name.size);
    schema->forced_text[i] = contains_text(typing.text_columns, typing.text_column_count, name);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_CsvSchema_create(
    datamunge_datasets_CsvRecord   first,
    bool                           header,
    datamunge_datasets_CsvTyping   typing,
    datamunge_datasets_CsvSchema** out) {
  if (!out || (header && first.count && !first.fields) ||
      (typing.missing_count && !typing.missing) ||
      (typing.text_column_count && !typing.text_columns))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV schema inputs");
  for (size_t i = 0; i < typing.missing_count; ++i)
    if (!readable(typing.missing[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV missing value");
  for (size_t i = 0; i < typing.text_column_count; ++i)
    if (!readable(typing.text_columns[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV text column");

  datamunge_datasets_CsvSchema* schema = datamunge_calloc(1, sizeof *schema);
  if (!schema)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV schema");
  schema->columns       = first.count;
  schema->missing       = typing.missing;
  schema->missing_count = typing.missing_count;
  if (first.count) {
    schema->names       = datamunge_calloc(first.count, sizeof *schema->names);
    schema->forced_text = datamunge_calloc(first.count, sizeof *schema->forced_text);
    size_t* seen        = NULL;
    if (header && first.count <= (SIZE_MAX - 1) / 2)
      seen = datamunge_calloc(first.count * 2 + 1, sizeof *seen);
    const datamunge_status status =
        schema->names && schema->forced_text && (!header || seen)
            ? load_names(schema, first, header, typing, seen)
            : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV columns");
    datamunge_free(seen);
    if (status != DATAMUNGE_OK) {
      datamunge_datasets_CsvSchema_free(schema);
      return status;
    }
  }
  *out = schema;
  return DATAMUNGE_OK;
}

const datamunge_text* datamunge_datasets_CsvSchema_names(
    const datamunge_datasets_CsvSchema* schema,
    size_t*                             count) {
  if (count)
    *count = schema ? schema->columns : 0;
  return schema ? schema->names : NULL;
}

/** @brief Return whether a byte is an ASCII decimal digit. */
static bool digit(char byte) {
  return byte >= '0' && byte <= '9';
}

/** @brief Check a non-finite spelling without depending on character locale. */
static bool equal_folded(datamunge_text text, const char* lower, size_t length) {
  if (text.size != length)
    return false;
  for (size_t i = 0; i < length; ++i) {
    const char ch     = text.data[i];
    const char folded = ch >= 'A' && ch <= 'Z' ? (char)(ch - 'A' + 'a') : ch;
    if (folded != lower[i])
      return false;
  }
  return true;
}

/** @brief Recognize NaN and its optional parenthesized alphanumeric payload. */
static bool is_nan_spelling(datamunge_text text) {
  if (text.size < 3 || !equal_folded(datamunge_text_n(text.data, 3), "nan", 3))
    return false;
  if (text.size == 3)
    return true;
  if (text.size < 5 || text.data[3] != '(' || text.data[text.size - 1] != ')')
    return false;
  for (size_t i = 4; i + 1 < text.size; ++i) {
    const char ch = text.data[i];
    if (!digit(ch) && !(ch >= 'a' && ch <= 'z') && !(ch >= 'A' && ch <= 'Z') && ch != '_')
      return false;
  }
  return true;
}

/** @brief Recognize a whole decimal token using the CSV reader's original grammar. */
static bool is_decimal(datamunge_text text) {
  size_t i = 0, digits = 0;
  while (i < text.size && digit(text.data[i])) {
    ++i;
    ++digits;
  }
  if (i < text.size && text.data[i] == '.')
    ++i;
  while (i < text.size && digit(text.data[i])) {
    ++i;
    ++digits;
  }
  if (!digits)
    return false;
  if (i < text.size && (text.data[i] == 'e' || text.data[i] == 'E')) {
    ++i;
    if (i < text.size && (text.data[i] == '+' || text.data[i] == '-'))
      ++i;
    const size_t exponent = i;
    while (i < text.size && digit(text.data[i]))
      ++i;
    if (i == exponent)
      return false;
  }
  return i == text.size;
}

/** @brief Select round-to-nearest for libc conversions, returning the mode to restore. */
static int use_nearest_rounding(void) {
  const int previous = fegetround();
  if (previous != -1 && previous != FE_TONEAREST && fesetround(FE_TONEAREST) == 0)
    return previous;
  return FE_TONEAREST;
}

/** @brief Restore the caller's floating-point rounding mode after conversion. */
static void restore_rounding(int previous) {
  if (previous != FE_TONEAREST)
    fesetround(previous);
}

/** @brief Parse a trimmed view of a NUL-terminated cell as a CSV number. */
static bool parse_number(datamunge_text value, double* out) {
  if (value.size && *value.data == '+')
    value = datamunge_text_n(value.data + 1, value.size - 1);
  if (!value.size)
    return false;
  const bool           negative = *value.data == '-';
  const datamunge_text magnitude =
      negative ? datamunge_text_n(value.data + 1, value.size - 1) : value;
  if (equal_folded(magnitude, "inf", 3) || equal_folded(magnitude, "infinity", 8)) {
    *out = negative ? -INFINITY : INFINITY;
    return true;
  }
  if (is_nan_spelling(magnitude)) {
    *out = copysign(NAN, negative ? -1.0 : 1.0);
    return true;
  }
  if (!is_decimal(magnitude))
    return false;
  char*     end;
  const int saved_errno = errno;
  const int rounding    = use_nearest_rounding();
  errno                 = 0;
  const double number   = datamunge_text_strtod(value.data, &end);
  const bool   valid =
      end == value.data + value.size && isfinite(number) && !(number == 0.0 && errno == ERANGE);
  restore_rounding(rounding);
  errno = saved_errno;
  if (valid)
    *out = number;
  return valid;
}

datamunge_status datamunge_datasets_CsvTable_create(
    const datamunge_datasets_CsvSchema* schema,
    datamunge_datasets_CsvTable**       out) {
  if (!schema || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV table inputs");
  datamunge_datasets_CsvTable* table = datamunge_calloc(1, sizeof *table);
  if (!table)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV table");
  table->schema = schema;
  *out          = table;
  return DATAMUNGE_OK;
}

void datamunge_datasets_CsvTable_free(datamunge_datasets_CsvTable* table) {
  if (!table)
    return;
  for (size_t i = 0; i < table->rows * table->schema->columns; ++i)
    datamunge_free((void*)table->cells[i].text.data);
  datamunge_free(table->cells);
  datamunge_free(table->lines);
  datamunge_free(table);
}

/** @brief Reserve all slots for one next record before copying any cells. */
static bool reserve_row(datamunge_datasets_CsvTable* table, size_t used, size_t count) {
  if (count > SIZE_MAX - used)
    return false;
  while (table->cell_capacity < used + count) {
    datamunge_datasets_CsvCell* cells = grow(table->cells, &table->cell_capacity, sizeof *cells);
    if (!cells)
      return false;
    table->cells = cells;
  }
  if (table->rows == table->line_capacity) {
    uint64_t* lines = grow(table->lines, &table->line_capacity, sizeof *lines);
    if (!lines)
      return false;
    table->lines = lines;
  }
  return true;
}

datamunge_status datamunge_datasets_CsvTable_append(
    datamunge_datasets_CsvTable* table,
    datamunge_datasets_CsvRecord record) {
  if (!table || !record.count || !record.fields)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV table or record");
  const datamunge_datasets_CsvSchema* schema = table->schema;
  if (record.count != schema->columns)
    return datamunge_error(
        DATAMUNGE_RUNTIME_ERROR,
        "CSV line %" PRIu64 ": expected %zu fields but found %zu",
        record.line,
        schema->columns,
        record.count);
  for (size_t i = 0; i < record.count; ++i)
    if (!readable(record.fields[i].text))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV cell text");

  const size_t used = table->rows * schema->columns;
  if (!reserve_row(table, used, record.count))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV row");
  for (size_t i = 0; i < record.count; ++i) {
    const datamunge_datasets_CsvField field = record.fields[i];
    char*                             text;
    const datamunge_status            status = datamunge_text_dup(field.text, &text);
    if (status != DATAMUNGE_OK) {
      for (size_t j = 0; j < i; ++j)
        datamunge_free((void*)table->cells[used + j].text.data);
      return status;
    }
    datamunge_datasets_CsvCell cell = {
        datamunge_text_n(text, field.text.size), 0, DATAMUNGE_DATASETS_CSV_TEXT};
    const datamunge_text trimmed = trim(cell.text);
    if (contains_text(schema->missing, schema->missing_count, trimmed))
      cell.kind = DATAMUNGE_DATASETS_CSV_MISSING;
    else if (!schema->forced_text[i] && !field.quoted && parse_number(trimmed, &cell.number))
      cell.kind = DATAMUNGE_DATASETS_CSV_NUMBER;
    table->cells[used + i] = cell;
  }
  table->lines[table->rows++] = record.line;
  return DATAMUNGE_OK;
}

datamunge_datasets_CsvTableView datamunge_datasets_CsvTable_view(
    const datamunge_datasets_CsvTable* table) {
  if (!table)
    return (datamunge_datasets_CsvTableView){0};
  return (datamunge_datasets_CsvTableView){table->cells, table->rows, table->schema->columns};
}

bool datamunge_datasets_CsvTable_numeric(const datamunge_datasets_CsvTable* table, size_t column) {
  if (!table || column >= table->schema->columns || table->schema->forced_text[column])
    return false;
  bool any_number = false;
  for (size_t row = 0; row < table->rows; ++row) {
    const datamunge_datasets_CsvKind kind =
        table->cells[row * table->schema->columns + column].kind;
    if (kind == DATAMUNGE_DATASETS_CSV_TEXT)
      return false;
    if (kind == DATAMUNGE_DATASETS_CSV_NUMBER)
      any_number = true;
  }
  return any_number;
}

datamunge_status datamunge_datasets_CsvTable_check_numeric(
    const datamunge_datasets_CsvTable* table,
    size_t                             column) {
  if (!table || column >= table->schema->columns)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "CSV column out of range");
  const datamunge_text name = table->schema->names[column];
  for (size_t row = 0; row < table->rows; ++row) {
    const datamunge_datasets_CsvCell cell = table->cells[row * table->schema->columns + column];
    if (cell.kind == DATAMUNGE_DATASETS_CSV_TEXT)
      return datamunge_error(
          DATAMUNGE_RUNTIME_ERROR,
          "CSV line %" PRIu64
          ": column \"%.*s\" was typed numeric but holds \"%.*s\"; "
          "list it in CsvOptions::string_columns",
          table->lines[row],
          printable_length(name),
          name.data,
          printable_length(cell.text),
          cell.text.data);
  }
  return DATAMUNGE_OK;
}

/** @brief Append text with quotes and escaped embedded quotes when necessary. */
static void append_text_field(datamunge_text_buffer* out, datamunge_text text, char delimiter) {
  bool quote = text.size && (text.data[0] == ' ' || text.data[text.size - 1] == ' ');
  for (size_t i = 0; !quote && i < text.size; ++i) {
    const char ch = text.data[i];
    quote         = ch == delimiter || ch == '"' || ch == '\r' || ch == '\n';
  }
  if (!quote) {
    datamunge_text_append(out, text);
    return;
  }
  datamunge_text_append(out, datamunge_text_n("\"", 1));
  size_t start = 0;
  for (size_t i = 0; i < text.size; ++i) {
    if (text.data[i] != '"')
      continue;
    datamunge_text_append(out, datamunge_text_n(text.data + start, i - start));
    datamunge_text_append(out, datamunge_text_n("\"\"", 2));
    start = i + 1;
  }
  datamunge_text_append(out, datamunge_text_n(text.data + start, text.size - start));
  datamunge_text_append(out, datamunge_text_n("\"", 1));
}

/** @brief Emit the original CSV spelling for numeric cells, including signed NaNs. */
static void append_number_field(datamunge_text_buffer* out, double number) {
  if (!isfinite(number)) {
    const char* word = isnan(number) ? "nan" : "inf";
    if (signbit(number))
      datamunge_text_append(out, datamunge_text_n("-", 1));
    datamunge_text_append(out, datamunge_text_n(word, 3));
    return;
  }
  char         buffer[32];
  const int    saved_errno = errno;
  const int    rounding    = use_nearest_rounding();
  const size_t length      = datamunge_text_format_double(number, buffer, sizeof buffer);
  restore_rounding(rounding);
  errno = saved_errno;
  datamunge_text_append(out, datamunge_text_n(buffer, length));
}

datamunge_status datamunge_datasets_csv_append_row(
    datamunge_text_buffer*            out,
    const datamunge_datasets_CsvCell* cells,
    size_t                            count,
    char                              delimiter) {
  if (!out || (count && !cells))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV output or row");
  for (size_t i = 0; i < count; ++i) {
    const datamunge_datasets_CsvCell cell = cells[i];
    if ((cell.kind == DATAMUNGE_DATASETS_CSV_TEXT && !readable(cell.text)) ||
        (cell.kind != DATAMUNGE_DATASETS_CSV_TEXT && cell.kind != DATAMUNGE_DATASETS_CSV_NUMBER &&
         cell.kind != DATAMUNGE_DATASETS_CSV_MISSING))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV output cell");
  }
  for (size_t i = 0; i < count && !out->failed; ++i) {
    if (i)
      datamunge_text_append(out, datamunge_text_n(&delimiter, 1));
    const datamunge_datasets_CsvCell cell = cells[i];
    if (cell.kind == DATAMUNGE_DATASETS_CSV_TEXT)
      append_text_field(out, cell.text, delimiter);
    else if (cell.kind == DATAMUNGE_DATASETS_CSV_NUMBER)
      append_number_field(out, cell.number);
    else
      datamunge_text_append(out, datamunge_text_n("NA", 2));
  }
  datamunge_text_append(out, datamunge_text_n("\n", 1));
  return out->failed ? datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV output")
                     : DATAMUNGE_OK;
}
