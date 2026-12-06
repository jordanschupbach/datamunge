/** @file csv.c
 *  @brief Quoted CSV parsing, locale-independent numeric cells and fitted feature encoding. */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/csv.h>

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

/** @brief Cell views into a single decoded byte buffer, with the header first. */
struct datamunge_nn_CsvTable {
  char* bytes;            /**< Owned decoded text. */
  datamunge_text* fields; /**< Owned row-major views, starting with the headers. */
  size_t columns;         /**< Width of the header and each data record. */
  size_t rows;            /**< Number of data records. */
};

/** @brief Independent copy of the fitted state and output names. */
struct datamunge_nn_FeatureColumns {
  datamunge_text* names;              /**< One owned block for output names and text. */
  size_t feature_count;               /**< Number of input columns fitted. */
  size_t width;                       /**< Number of output columns. */
  datamunge_nn_FittedFeature features[]; /**< Fitted features, including owned vocabularies. */
};

/** @brief Compare byte strings in the same order as a string lexicographical comparison. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t length = a.size < b.size ? a.size : b.size;
  const int prefix = length ? memcmp(a.data, b.data, length) : 0;
  return prefix ? prefix : (a.size > b.size) - (a.size < b.size);
}

/** @brief Compare views indirectly for qsort(). */
static int compare_fields(const void* a, const void* b) {
  return compare_text(*(const datamunge_text*)a, *(const datamunge_text*)b);
}

/** @brief Format a view length for a bounded diagnostic. */
static int error_length(datamunge_text text) {
  return text.size > INT_MAX ? INT_MAX : (int)text.size;
}

/** @brief Whether the view represents valid accessible bytes. */
static bool readable(datamunge_text text) {
  return text.size == 0 || text.data != NULL;
}

void datamunge_nn_CsvTable_free(datamunge_nn_CsvTable* table) {
  if (!table) return;
  datamunge_free(table->fields);
  datamunge_free(table->bytes);
  datamunge_free(table);
}

/** @brief Read a cell from a native CSV table. */
static datamunge_status native_cell(const void* context, size_t row, size_t column, datamunge_text* out) {
  const datamunge_nn_CsvTable* table = context;
  if (!table || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CSV table or output");
  if (row >= table->rows || column >= table->columns)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "CSV row or column out of range");
  *out = table->fields[(row + 1) * table->columns + column];
  return DATAMUNGE_OK;
}

datamunge_nn_CsvView datamunge_nn_CsvTable_view(const datamunge_nn_CsvTable* table) {
  if (!table) return (datamunge_nn_CsvView){0};
  return (datamunge_nn_CsvView){table->fields, table->columns, table->rows, native_cell, table};
}

/** @brief Building state while decoding text, before validating the header and widths. */
typedef struct CsvParser {
  datamunge_nn_CsvTable* table; /**< In-progress table. */
  size_t capacity;             /**< Allocated slots in the field buffer. */
  size_t fields;               /**< Number of completed fields. */
  size_t row_start;            /**< Field index at the start of the current record. */
  size_t field_start;          /**< Byte offset at the start of the current field. */
  size_t records;              /**< Number of completed records including the header. */
  size_t ragged_record;        /**< First mismatched record, one-based, or zero. */
} CsvParser;

/** @brief Append a completed view of bytes already written to the table. */
static datamunge_status finish_field(CsvParser* parser, size_t written) {
  datamunge_nn_CsvTable* table = parser->table;
  if (parser->fields == parser->capacity) {
    const size_t limit = SIZE_MAX / sizeof(datamunge_text);
    if (parser->capacity == limit)
      return datamunge_error(DATAMUNGE_OVERFLOW, "CSV has too many cells");
    const size_t capacity = !parser->capacity ? 64 :
                            parser->capacity <= limit / 2 ? parser->capacity * 2 : limit;
    datamunge_text* expanded = datamunge_realloc(table->fields, capacity * sizeof *expanded);
    if (!expanded)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV cells");
    table->fields = expanded;
    parser->capacity = capacity;
  }
  table->fields[parser->fields++] = datamunge_text_n(table->bytes + parser->field_start,
                                                    written - parser->field_start);
  parser->field_start = written;
  return DATAMUNGE_OK;
}

/** @brief End a record and remember any width error without interrupting lexical parsing. */
static datamunge_status finish_record(CsvParser* parser, size_t written) {
  DATAMUNGE_TRY(finish_field(parser, written));
  const size_t width = parser->fields - parser->row_start;
  if (++parser->records == 1) parser->table->columns = width;
  else if (width != parser->table->columns && !parser->ragged_record) parser->ragged_record = parser->records;
  parser->row_start = parser->fields;
  return DATAMUNGE_OK;
}

/** @brief Decode quoting and delimiters, then check the duplicate headers and record widths. */
static datamunge_status decode_csv(datamunge_text text, char delimiter, datamunge_nn_CsvTable* table) {
  enum { FIELD_START, UNQUOTED, QUOTED, QUOTE_CLOSED } state = FIELD_START;
  CsvParser parser = {.table = table};
  size_t written = 0;
  for (size_t i = 0; i < text.size; ++i) {
    const char c = text.data[i];
    if (c == '\0')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "NUL in CSV");
    if (state == QUOTED) {
      if (c == '"') {
        if (i + 1 < text.size && text.data[i + 1] == '"') {
          table->bytes[written++] = '"';
          ++i;
        } else {
          state = QUOTE_CLOSED;
        }
      } else {
        table->bytes[written++] = c;
      }
    } else if (c == delimiter) {
      DATAMUNGE_TRY(finish_field(&parser, written));
      state = FIELD_START;
    } else if (c == '\n' || c == '\r') {
      if (c == '\r') {
        if (i + 1 == text.size || text.data[i + 1] != '\n')
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "bare CR outside quoted field");
        ++i;
      }
      DATAMUNGE_TRY(finish_record(&parser, written));
      state = FIELD_START;
    } else if (c == '"' && state == FIELD_START) {
      state = QUOTED;
    } else {
      if (c == '"' || state == QUOTE_CLOSED)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV quote placement");
      table->bytes[written++] = c;
      state = UNQUOTED;
    }
  }
  if (state == QUOTED) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unterminated CSV quote");
  if (state != FIELD_START || parser.fields != parser.row_start)
    DATAMUNGE_TRY(finish_record(&parser, written));
  if (!parser.records) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CSV requires a header");
  table->rows = parser.records - 1;

  datamunge_text small[32];
  const size_t bytes = table->columns * sizeof(datamunge_text);
  datamunge_text* names = table->columns <= 32 ? small : datamunge_alloc(bytes);
  if (!names) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot check CSV header");
  memcpy(names, table->fields, bytes);
  qsort(names, table->columns, sizeof *names, compare_fields);
  bool duplicate_or_empty = names[0].size == 0;
  for (size_t i = 1; i < table->columns && !duplicate_or_empty; ++i)
    duplicate_or_empty = compare_text(names[i - 1], names[i]) == 0;
  if (names != small) datamunge_free(names);
  if (duplicate_or_empty) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty or duplicate CSV header");
  if (parser.ragged_record)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CSV record width mismatch at record %zu", parser.ragged_record);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_csv_parse(datamunge_text text, char delimiter, datamunge_nn_CsvTable** out) {
  if (delimiter == '"' || delimiter == '\n' || delimiter == '\r' || delimiter == '\0')
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV delimiter");
  if (!out || !readable(text)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CSV input or output");
  if (text.size >= 3 && memcmp(text.data, "\xef\xbb\xbf", 3) == 0) {
    text.data += 3;
    text.size -= 3;
  }
  if (!text.size) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CSV requires a header");
  datamunge_nn_CsvTable* table = datamunge_calloc(1, sizeof *table);
  if (!table) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV table");
  table->bytes = datamunge_alloc(text.size);
  const datamunge_status status = table->bytes ? decode_csv(text, delimiter, table) :
      datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CSV text");
  if (status == DATAMUNGE_OK) *out = table;
  else datamunge_nn_CsvTable_free(table);
  return status;
}

datamunge_status datamunge_nn_csv_load(
    const datamunge_nn_PathChar* path, char delimiter, datamunge_nn_CsvTable** out) {
  uint8_t* bytes = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(datamunge_nn_binary_read(path, 128u * 1024u * 1024u, &bytes, &size));
  const datamunge_status status = datamunge_nn_csv_parse(datamunge_text_n((const char*)bytes, size), delimiter, out);
  datamunge_free(bytes);
  return status;
}

/** @brief Look up an exact header and retain the requested name in any diagnostic. */
static datamunge_status find_column(datamunge_nn_CsvView view, datamunge_text name, size_t* out) {
  if (!out || (view.columns && !view.headers) || !readable(name))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV column lookup");
  for (size_t i = 0; i < view.columns; ++i) {
    if (compare_text(view.headers[i], name) == 0) {
      *out = i;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CSV column: %.*s",
                         error_length(name), name.data ? name.data : "");
}

datamunge_status datamunge_nn_csv_column(datamunge_nn_CsvView view, datamunge_text name, size_t* out) {
  return find_column(view, name, out);
}

/** @brief Whitespace allowed around a numeric CSV cell. */
static bool trim_space(char c) {
  return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/** @brief Reject printable non-decimal spellings and embedded whitespace before invoking strtod. */
static bool decimal_bytes(datamunge_text text) {
  for (size_t i = 0; i < text.size; ++i) {
    const char c = text.data[i];
    if (!(c >= '0' && c <= '9') && c != '+' && c != '-' && c != '.' && c != 'e' && c != 'E') return false;
  }
  return true;
}

datamunge_status datamunge_nn_csv_numeric(datamunge_text text, double* out, bool* present) {
  if (!out || !present || !readable(text))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid numeric cell buffers");
  while (text.size && trim_space(text.data[0])) {
    ++text.data;
    --text.size;
  }
  while (text.size && trim_space(text.data[text.size - 1])) --text.size;
  if (!text.size) {
    *out = 0.0;
    *present = false;
    return DATAMUNGE_OK;
  }
  if (text.data[0] == '+') {
    ++text.data;
    --text.size;
    if (!text.size || text.data[0] == '+' || text.data[0] == '-')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid numeric sign");
  }
  if (text.size == SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "numeric cell length overflow");
  if (decimal_bytes(text)) {
    char small[96];
    char* buffer = text.size < sizeof small ? small : datamunge_alloc(text.size + 1);
    if (!buffer) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate numeric cell");
    memcpy(buffer, text.data, text.size);
    buffer[text.size] = '\0';
    char* end;
    errno = 0;
    const double value = datamunge_text_strtod(buffer, &end);
    const bool valid = end == buffer + text.size && isfinite(value);
#ifdef ENOMEM
    const bool no_memory = end == buffer && errno == ENOMEM;
#else
    const bool no_memory = false;
#endif
    if (buffer != small) datamunge_free(buffer);
    if (no_memory) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot parse numeric cell");
    if (valid) {
      *out = value;
      *present = true;
      return DATAMUNGE_OK;
    }
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid finite numeric field: %.*s",
                         error_length(text), text.data);
}

/** @brief Fetch a borrowed cell and propagate failures from external readers. */
static datamunge_status get_cell(datamunge_nn_CsvView view, size_t row, size_t column, datamunge_text* cell) {
  DATAMUNGE_TRY(view.cell(view.table, row, column, cell));
  if (!readable(*cell)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CSV cell text");
  return DATAMUNGE_OK;
}

void datamunge_nn_FeatureColumns_free(datamunge_nn_FeatureColumns* fitted) {
  if (!fitted) return;
  for (size_t i = 0; i < fitted->feature_count; ++i) {
    datamunge_nn_FittedFeature* feature = &fitted->features[i];
    datamunge_free((void*)feature->vocabulary);
  }
  datamunge_free(fitted->names);
  datamunge_free(fitted);
}

const datamunge_nn_FittedFeature* datamunge_nn_FeatureColumns_features(
    const datamunge_nn_FeatureColumns* fitted, size_t* count) {
  if (count) *count = fitted ? fitted->feature_count : 0;
  return fitted ? fitted->features : NULL;
}

const datamunge_text* datamunge_nn_FeatureColumns_names(const datamunge_nn_FeatureColumns* fitted, size_t* count) {
  if (count) *count = fitted ? fitted->width : 0;
  return fitted ? fitted->names : NULL;
}

/** @brief Accumulate observed-population moments in the order of the selected rows. */
static datamunge_status fit_numeric(
    datamunge_nn_CsvView view, size_t column, const size_t* rows, size_t row_count, datamunge_nn_FittedFeature* feature) {
  size_t count = 0;
  double m2 = 0.0;
  for (size_t i = 0; i < row_count; ++i) {
    datamunge_text cell;
    DATAMUNGE_TRY(get_cell(view, rows[i], column, &cell));
    bool present;
    double value;
    DATAMUNGE_TRY(datamunge_nn_csv_numeric(cell, &value, &present));
    if (present) {
      const double delta = value - feature->mean;
      feature->mean += delta / (double)++count;
      m2 += delta * (value - feature->mean);
    }
  }
  if (count && m2 > 0.0) feature->scale = sqrt(m2 / (double)count);
  if (!isfinite(feature->mean) || !isfinite(feature->scale))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "numeric statistics overflow");
  return DATAMUNGE_OK;
}

/** @brief Locate a value or its insertion position in a sorted array of unique cells. */
static size_t locate_text(const datamunge_text* sorted, size_t count, datamunge_text value, bool* found) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const int order = compare_text(sorted[mid], value);
    if (order < 0) lo = mid + 1;
    else if (order > 0) hi = mid;
    else {
      *found = true;
      return mid;
    }
  }
  *found = false;
  return lo;
}

/** @brief Allocate text views and the bytes they will borrow in one block. */
static datamunge_text* alloc_text_array(size_t count, size_t bytes) {
  if (count > (SIZE_MAX - bytes) / sizeof(datamunge_text)) return NULL;
  return datamunge_alloc(count * sizeof(datamunge_text) + bytes);
}

/** @brief Copy sorted unique values to storage owned independently of the training table. */
static datamunge_status copy_vocabulary(
    const datamunge_text* cells, size_t count, datamunge_nn_FittedFeature* feature) {
  if (!count) return DATAMUNGE_OK;
  size_t bytes = 0;
  for (size_t i = 0; i < count; ++i) {
    if (cells[i].size > SIZE_MAX - bytes)
      return datamunge_error(DATAMUNGE_OVERFLOW, "categorical vocabulary text size overflow");
    bytes += cells[i].size;
  }
  datamunge_text* vocabulary = alloc_text_array(count, bytes);
  if (!vocabulary) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate fitted vocabulary");
  char* dest = (char*)(vocabulary + count);
  for (size_t i = 0; i < count; ++i) {
    memcpy(dest, cells[i].data, cells[i].size);
    vocabulary[i] = datamunge_text_n(dest, cells[i].size);
    dest += cells[i].size;
  }
  feature->vocabulary = vocabulary;
  feature->vocabulary_size = count;
  return DATAMUNGE_OK;
}

/** @brief Remember a category in a bounded cache and report exact repeat hits.
 *  Collisions may evict entries. The final sort still removes repeated values.
 */
static bool cached_category(datamunge_text* cache, size_t mask, datamunge_text cell) {
  const uint64_t hash = datamunge_algorithms_fnv1a_64(cell);
  const size_t first = (size_t)(hash ^ (hash >> 32)) & mask;
  for (size_t i = 0; i < 4; ++i) {
    datamunge_text* slot = &cache[(first + i) & mask];
    if (!slot->size) {
      *slot = cell;
      return false;
    }
    if (compare_text(*slot, cell) == 0) return true;
  }
  cache[first] = cell;
  return false;
}

/** @brief Accumulate sorted unique categories locally, sorting a workspace for larger vocabularies. */
static datamunge_status fit_categorical(
    datamunge_nn_CsvView view, size_t column, const size_t* rows, size_t row_count, datamunge_nn_FittedFeature* feature) {
  enum { local_size = 32 };
  if (row_count > SIZE_MAX / sizeof(datamunge_text))
    return datamunge_error(DATAMUNGE_OVERFLOW, "categorical workspace size overflow");
  datamunge_text local[local_size];
  datamunge_text* cells = local;
  datamunge_text* cache = NULL;
  size_t cache_size = 0, used = 0;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < row_count; ++i) {
    datamunge_text cell;
    status = get_cell(view, rows[i], column, &cell);
    if (status != DATAMUNGE_OK) break;
    if (!cell.size) continue;
    if (cells == local) {
      bool found;
      const size_t index = locate_text(local, used, cell, &found);
      if (found) continue;
      if (used < local_size) {
        memmove(local + index + 1, local + index, (used - index) * sizeof *local);
        local[index] = cell;
        ++used;
        continue;
      }
      cells = datamunge_alloc(row_count * sizeof *cells);
      if (!cells) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate categorical workspace");
      memcpy(cells, local, sizeof local);
      cache_size = 64;
      while (cache_size < 4096 && cache_size < row_count / 2) cache_size *= 2;
      cache = datamunge_calloc(cache_size, sizeof *cache);
      if (cache) {
        for (size_t j = 0; j < used; ++j) (void)cached_category(cache, cache_size - 1, cells[j]);
      }
    }
    if (!cache || !cached_category(cache, cache_size - 1, cell)) cells[used++] = cell;
  }
  if (status == DATAMUNGE_OK) {
    if (cells != local) {
      qsort(cells, used, sizeof *cells, compare_fields);
      size_t unique = 1;
      for (size_t i = 1; i < used; ++i)
        if (compare_text(cells[i], cells[unique - 1]) != 0) cells[unique++] = cells[i];
      used = unique;
    }
    status = copy_vocabulary(cells, used, feature);
  }
  datamunge_free(cache);
  if (cells != local) datamunge_free(cells);
  return status;
}

/** @brief Fit one selected input column after validating its specification. */
static datamunge_status fit_feature(
    datamunge_nn_CsvView view, const size_t* rows, size_t row_count,
    const datamunge_nn_FeatureSpec* specs, size_t index, datamunge_nn_FittedFeature* feature, char** name_storage) {
  const datamunge_nn_FeatureSpec spec = specs[index];
  if (!readable(spec.name)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid feature column name");
  for (size_t i = 0; i < index; ++i)
    if (compare_text(specs[i].name, spec.name) == 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "duplicate feature column");
  size_t column;
  DATAMUNGE_TRY(find_column(view, spec.name, &column));
  if (spec.name.size) memcpy(*name_storage, spec.name.data, spec.name.size);
  feature->spec = (datamunge_nn_FeatureSpec){datamunge_text_n(*name_storage, spec.name.size), spec.kind};
  *name_storage += spec.name.size;
  feature->scale = 1.0;
  if (spec.kind == DATAMUNGE_NN_FEATURE_NUMERIC)
    return fit_numeric(view, column, rows, row_count, feature);
  if (spec.kind == DATAMUNGE_NN_FEATURE_CATEGORICAL)
    return fit_categorical(view, column, rows, row_count, feature);
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid feature kind");
}

/** @brief Extend a byte count, reporting overflow before allocation. */
static datamunge_status add_name_size(size_t* bytes, size_t added) {
  if (added > SIZE_MAX - *bytes) return datamunge_error(DATAMUNGE_OVERFLOW, "feature name length overflow");
  *bytes += added;
  return DATAMUNGE_OK;
}

/** @brief Write the exact output name with an optional category label. */
static void make_name(datamunge_text name, const char* suffix, datamunge_text category,
                      datamunge_text* out, char** dest) {
  const size_t suffix_size = strlen(suffix);
  const size_t size = name.size + suffix_size + category.size;
  if (name.size) memcpy(*dest, name.data, name.size);
  memcpy(*dest + name.size, suffix, suffix_size);
  if (category.size) memcpy(*dest + name.size + suffix_size, category.data, category.size);
  *out = datamunge_text_n(*dest, size);
  *dest += size;
}

/** @brief Allocate and create stable output labels in feature encoding order. */
static datamunge_status write_names(datamunge_nn_FeatureColumns* fitted) {
  size_t bytes = 0;
  for (size_t i = 0; i < fitted->feature_count; ++i) {
    const datamunge_nn_FittedFeature* feature = &fitted->features[i];
    const size_t name_size = feature->spec.name.size;
    DATAMUNGE_TRY(add_name_size(&bytes, name_size));
    DATAMUNGE_TRY(add_name_size(&bytes, name_size));
    DATAMUNGE_TRY(add_name_size(&bytes, sizeof ":missing" - 1));
    DATAMUNGE_TRY(add_name_size(&bytes,
        feature->spec.kind == DATAMUNGE_NN_FEATURE_NUMERIC ? sizeof ":value" - 1 : sizeof ":unknown" - 1));
    for (size_t j = 0; j < feature->vocabulary_size; ++j) {
      DATAMUNGE_TRY(add_name_size(&bytes, name_size));
      DATAMUNGE_TRY(add_name_size(&bytes, sizeof ":category=" - 1));
      DATAMUNGE_TRY(add_name_size(&bytes, feature->vocabulary[j].size));
    }
  }
  fitted->names = alloc_text_array(fitted->width, bytes);
  if (!fitted->names) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate output feature names");
  char* dest = (char*)(fitted->names + fitted->width);
  size_t pos = 0;
  for (size_t i = 0; i < fitted->feature_count; ++i) {
    const datamunge_nn_FittedFeature* current = &fitted->features[i];
    const datamunge_text name = current->spec.name, no_category = {0};
    if (current->spec.kind == DATAMUNGE_NN_FEATURE_NUMERIC) {
      make_name(name, ":value", no_category, &fitted->names[pos++], &dest);
      make_name(name, ":missing", no_category, &fitted->names[pos++], &dest);
    } else {
      make_name(name, ":missing", no_category, &fitted->names[pos++], &dest);
      make_name(name, ":unknown", no_category, &fitted->names[pos++], &dest);
      for (size_t j = 0; j < current->vocabulary_size; ++j)
        make_name(name, ":category=", current->vocabulary[j], &fitted->names[pos++], &dest);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_FeatureColumns_fit(
    datamunge_nn_CsvView view, const size_t* rows, size_t row_count,
    const datamunge_nn_FeatureSpec* specs, size_t spec_count, datamunge_nn_FeatureColumns** out) {
  if (!rows || !row_count || !specs || !spec_count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "feature fitting needs training rows and columns");
  if (!out || !view.cell)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CSV data or fitted feature destination");
  const size_t header = sizeof(datamunge_nn_FeatureColumns);
  if (spec_count > (SIZE_MAX - header) / sizeof(datamunge_nn_FittedFeature) || row_count > SIZE_MAX / sizeof *rows)
    return datamunge_error(DATAMUNGE_OVERFLOW, "feature input size overflow");
  size_t bytes = header + spec_count * sizeof(datamunge_nn_FittedFeature);
  for (size_t i = 0; i < spec_count; ++i) DATAMUNGE_TRY(add_name_size(&bytes, specs[i].name.size));
  datamunge_nn_FeatureColumns* fitted = datamunge_calloc(1, bytes);
  if (!fitted) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate fitted features");
  char* name_storage = (char*)(fitted->features + spec_count);
  const size_t max_width = SIZE_MAX / sizeof(datamunge_text);
  datamunge_status status = DATAMUNGE_OK;
  for (; fitted->feature_count < spec_count;) {
    const size_t i = fitted->feature_count++;
    datamunge_nn_FittedFeature* feature = &fitted->features[i];
    status = fit_feature(view, rows, row_count, specs, i, feature, &name_storage);
    if (status != DATAMUNGE_OK) break;
    const size_t added = feature->vocabulary_size + 2;
    if (added > max_width - fitted->width) {
      status = datamunge_error(DATAMUNGE_OVERFLOW, "feature output width overflow");
      break;
    }
    fitted->width += added;
  }
  if (status == DATAMUNGE_OK) status = write_names(fitted);
  if (status == DATAMUNGE_OK) *out = fitted;
  else datamunge_nn_FeatureColumns_free(fitted);
  return status;
}

/** @brief Map empty, unknown and known category values to distinct output indices. */
static size_t category_index(const datamunge_nn_FittedFeature* feature, datamunge_text cell) {
  if (!cell.size) return 0;
  bool found;
  const size_t index = locate_text(feature->vocabulary, feature->vocabulary_size, cell, &found);
  return found ? index + 2 : 1;
}

datamunge_status datamunge_nn_FeatureColumns_transform(
    const datamunge_nn_FeatureColumns* fitted, datamunge_nn_CsvView view,
    const size_t* rows, size_t row_count, float* out) {
  if (!fitted) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "feature columns are not fitted");
  if (!view.cell || (row_count && (!rows || !out)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CSV rows or output buffer");
  if (row_count > SIZE_MAX / sizeof(float) / fitted->width || row_count > SIZE_MAX / sizeof *rows)
    return datamunge_error(DATAMUNGE_OVERFLOW, "feature output size overflow");
  if (row_count) memset(out, 0, row_count * fitted->width * sizeof *out);
  size_t offset = 0;
  for (size_t i = 0; i < fitted->feature_count; ++i) {
    const datamunge_nn_FittedFeature* feature = &fitted->features[i];
    size_t column;
    DATAMUNGE_TRY(find_column(view, feature->spec.name, &column));
    for (size_t r = 0; r < row_count; ++r) {
      float* dest = out + r * fitted->width + offset;
      datamunge_text cell;
      DATAMUNGE_TRY(get_cell(view, rows[r], column, &cell));
      if (feature->spec.kind == DATAMUNGE_NN_FEATURE_NUMERIC) {
        double value;
        bool present;
        DATAMUNGE_TRY(datamunge_nn_csv_numeric(cell, &value, &present));
        const double normalized = present ? (value - feature->mean) / feature->scale : 0.0;
        if (!isfinite(normalized) || fabs(normalized) > FLT_MAX)
          return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalized feature overflows float32");
        dest[0] = (float)normalized;
        dest[1] = present ? 0.0f : 1.0f;
      } else {
        dest[category_index(feature, cell)] = 1.0f;
      }
    }
    offset += feature->vocabulary_size + 2;
  }
  return DATAMUNGE_OK;
}
