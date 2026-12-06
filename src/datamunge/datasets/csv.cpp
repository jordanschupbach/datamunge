/// @file csv.cpp
/// @brief C++ DataFrame adapters for native CSV parsing, typing, and streaming.

#include <datamunge/datasets/csv.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/csv.h>

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::datasets {

/// @brief Adapts reusable C records and batches to the C++ DataFrame interface.
namespace {

/// @brief Owns the native record parser and closes its file.
using Parser = base::Handle<datamunge_datasets_CsvParser, datamunge_datasets_CsvParser_free>;
/// @brief Owns native column names and typing flags.
using Schema = base::Handle<datamunge_datasets_CsvSchema, datamunge_datasets_CsvSchema_free>;
/// @brief Owns the native cells for one batch.
using Table = base::Handle<datamunge_datasets_CsvTable, datamunge_datasets_CsvTable_free>;

/// @brief Owns a parser and keeps one borrowed record until it is consumed.
class RecordParser {
 public:
  /// @brief Construct an empty adapter for a later file open.
  RecordParser() = default;

  /// @brief Parse a document whose bytes outlive the parser.
  explicit RecordParser(const std::string& text, char delimiter) {
    datamunge_datasets_CsvParser* parser = nullptr;
    base::check(datamunge_datasets_CsvParser_from_text(base::text(text), delimiter, &parser));
    parser_.reset(parser);
  }

  /// @brief Open a file, closing any previously owned input.
  void open(const std::string& path, char delimiter) {
    parser_.reset();
    ready_ = false;
    datamunge_datasets_CsvParser* parser = nullptr;
    base::check(datamunge_datasets_CsvParser_open(path.c_str(), delimiter, &parser));
    parser_.reset(parser);
  }

  /// @brief Borrow the current record, reading ahead when necessary.
  const datamunge_datasets_CsvRecord& peek() {
    if (!ready_) {
      base::check(datamunge_datasets_CsvParser_next(parser_.get(), &record_));
      ready_ = true;
    }
    return record_;
  }

  /// @brief Mark the current record consumed so the next peek advances.
  void consume() noexcept { ready_ = false; }

 private:
  Parser parser_;                            ///< C parser.
  datamunge_datasets_CsvRecord record_{};    ///< Borrowed lookahead.
  bool ready_ = false;                       ///< Whether lookahead is current.
};

/// @brief Adapt option strings to C views that outlive the native schema.
struct TypingRules {
  std::vector<datamunge_text> missing;       ///< Borrowed missing spellings.
  std::vector<datamunge_text> text_columns;  ///< Borrowed forced column names.

  /// @brief Bind the rules to option strings owned by the caller.
  explicit TypingRules(const CsvOptions& options) {
    for (const auto& value : options.na_values) missing.push_back(base::text(value));
    for (const auto& name : options.string_columns) text_columns.push_back(base::text(name));
  }

  /// @brief Borrow the two rule arrays.
  datamunge_datasets_CsvTyping view() const noexcept {
    return {missing.data(), missing.size(), text_columns.data(), text_columns.size()};
  }
};

/// @brief Build a schema, consuming a header record when requested.
Schema read_header(RecordParser& parser, bool header, const TypingRules& rules) {
  datamunge_datasets_CsvSchema* schema = nullptr;
  base::check(datamunge_datasets_CsvSchema_create(parser.peek(), header, rules.view(), &schema));
  if (header) parser.consume();
  return Schema(schema);
}

/// @brief Read up to limit records into a native cell batch.
Table read_batch(RecordParser& parser, const Schema& schema, std::size_t limit) {
  datamunge_datasets_CsvTable* table = nullptr;
  base::check(datamunge_datasets_CsvTable_create(schema.get(), &table));
  Table batch(table);
  for (std::size_t row = 0; row < limit; ++row) {
    const auto& record = parser.peek();
    if (record.count == 0) break;
    base::check(datamunge_datasets_CsvTable_append(batch.get(), record));
    parser.consume();
  }
  return batch;
}

/// @brief Copy semantic column names into the C++ API's owning layout.
std::vector<std::string> copy_names(const Schema& schema) {
  std::size_t count;
  const auto* names = datamunge_datasets_CsvSchema_names(schema.get(), &count);
  std::vector<std::string> copied;
  copied.reserve(count);
  for (std::size_t i = 0; i < count; ++i)
    copied.emplace_back(names[i].data, names[i].size);
  return copied;
}

/// @brief Save the inferred types for all subsequent batches.
std::vector<bool> infer_types(const Table& table) {
  const auto view = datamunge_datasets_CsvTable_view(table.get());
  std::vector<bool> numeric;
  numeric.reserve(view.columns);
  for (std::size_t column = 0; column < view.columns; ++column)
    numeric.push_back(datamunge_datasets_CsvTable_numeric(table.get(), column));
  return numeric;
}

/// @brief Copy classified native cells into the C++ DataFrame column containers.
dstruct::DataFrame build_frame(const Table& table, const std::vector<std::string>& names,
                               const std::vector<bool>& numeric) {
  const auto view = datamunge_datasets_CsvTable_view(table.get());
  dstruct::DataFrame frame;
  if (view.columns > numeric.size())
    throw std::runtime_error("CSV column count increased after inferring types");
  for (std::size_t c = 0; c < view.columns; ++c) {
    if (numeric[c]) {
      base::check(datamunge_datasets_CsvTable_check_numeric(table.get(), c));
      std::vector<std::optional<double>> values;
      values.reserve(view.rows);
      for (std::size_t r = 0; r < view.rows; ++r) {
        const auto& cell = view.cells[r * view.columns + c];
        if (cell.kind == DATAMUNGE_DATASETS_CSV_MISSING) values.emplace_back(std::nullopt);
        else values.emplace_back(cell.number);
      }
      frame.add_column(names[c], std::move(values));
    } else {
      std::vector<std::optional<std::string>> values;
      values.reserve(view.rows);
      for (std::size_t r = 0; r < view.rows; ++r) {
        const auto& cell = view.cells[r * view.columns + c];
        if (cell.kind == DATAMUNGE_DATASETS_CSV_MISSING) values.emplace_back(std::nullopt);
        else values.emplace_back(std::in_place, cell.text.data, cell.text.size);
      }
      frame.add_column(names[c], dstruct::DataFrame::string_column_type(std::move(values)));
    }
  }
  return frame;
}

/// @brief Read an entire input and adapt its typed columns to a DataFrame.
dstruct::DataFrame parse_records(RecordParser& parser, const CsvOptions& options) {
  const TypingRules rules(options);
  const auto schema = read_header(parser, options.header, rules);
  const auto table = read_batch(parser, schema, SIZE_MAX);
  return build_frame(table, copy_names(schema), infer_types(table));
}

} // namespace

dstruct::DataFrame parse_csv(const std::string& text, const CsvOptions& options) {
  RecordParser parser(text, options.delimiter);
  return parse_records(parser, options);
}

std::string to_csv(const dstruct::DataFrame& frame, const CsvOptions& options) {
  datamunge_text_buffer out{};
  const std::unique_ptr<datamunge_text_buffer, decltype(&datamunge_text_buffer_free)>
      storage(&out, &datamunge_text_buffer_free);
  const auto columns = frame.columns();
  std::vector<datamunge_datasets_CsvCell> cells(columns.size());
  if (options.header) {
    for (std::size_t c = 0; c < columns.size(); ++c)
      cells[c] = {base::text(columns[c]), 0, DATAMUNGE_DATASETS_CSV_TEXT};
    base::check(datamunge_datasets_csv_append_row(&out, cells.data(), cells.size(), options.delimiter));
  }

  std::vector<bool> numeric;
  for (const auto& column : columns)
    numeric.push_back(frame.column_type(column) == dstruct::DataFrame::ColumnType::Numeric);
  for (std::size_t r = 0; r < frame.nrows(); ++r) {
    for (std::size_t c = 0; c < columns.size(); ++c) {
      const auto& column = columns[c];
      if (frame.is_null(column, r))
        cells[c] = {{}, 0, DATAMUNGE_DATASETS_CSV_MISSING};
      else if (numeric[c])
        cells[c] = {{}, frame.double_at(column, r), DATAMUNGE_DATASETS_CSV_NUMBER};
      else
        cells[c] = {base::text(frame.string_at(column, r)), 0, DATAMUNGE_DATASETS_CSV_TEXT};
    }
    base::check(datamunge_datasets_csv_append_row(&out, cells.data(), cells.size(), options.delimiter));
  }
  return out.size ? std::string(out.data, out.size) : std::string{};
}

dstruct::DataFrame read_csv(const std::string& path, const CsvOptions& options) {
  RecordParser parser;
  parser.open(path, options.delimiter);
  return parse_records(parser, options);
}

/// @brief Everything a CsvReader owns: the input, schema, and fixed column types.
struct CsvReader::State {
  const std::string path;              ///< The file being streamed.
  const CsvOptions options;            ///< Owning parsing options.
  const TypingRules rules{options};    ///< Views over the option strings.
  int batch_size;                      ///< Rows per chunk.
  RecordParser parser;                 ///< Record splitter owning the file input.
  Schema schema;                       ///< Native schema for the current file.
  std::vector<std::string> names;       ///< Names exposed to the C++ API.
  std::vector<bool> numeric;            ///< Column types fixed at construction.
  long long rows_read = 0;             ///< Rows returned since the last rewind.

  /// @brief Set up ownership for a streaming reader.
  State(const std::string& file, int count, CsvOptions config)
      : path(file), options(std::move(config)), batch_size(count) {}

  /// @brief Open or reopen the file and read its schema.
  void open() {
    parser.open(path, options.delimiter);
    schema = read_header(parser, options.header, rules);
    names = copy_names(schema);
    rows_read = 0;
  }
};

CsvReader::CsvReader(const std::string& path, int batch_size, CsvOptions options) {
  if (batch_size <= 0) throw std::invalid_argument("CsvReader batch_size must be positive");
  if (options.infer_rows <= 0) throw std::invalid_argument("CsvOptions::infer_rows must be positive");
  state_ = std::make_unique<State>(path, batch_size, std::move(options));
  state_->open();
  state_->numeric = infer_types(read_batch(state_->parser, state_->schema, state_->options.infer_rows));
  state_->open();
}

CsvReader::CsvReader(CsvReader&&) noexcept = default;
CsvReader& CsvReader::operator=(CsvReader&&) noexcept = default;
CsvReader::~CsvReader() = default;

bool CsvReader::has_next() { return state_->parser.peek().count != 0; }

dstruct::DataFrame CsvReader::next() {
  if (!has_next()) throw std::out_of_range("CsvReader::next: no rows remain");
  const auto table = read_batch(state_->parser, state_->schema, state_->batch_size);
  state_->rows_read += static_cast<long long>(datamunge_datasets_CsvTable_view(table.get()).rows);
  return build_frame(table, state_->names, state_->numeric);
}

void CsvReader::reset() { state_->open(); }

int CsvReader::batch_size() const noexcept { return state_->batch_size; }

void CsvReader::set_batch_size(int rows) {
  if (rows <= 0) throw std::invalid_argument("CsvReader batch_size must be positive");
  state_->batch_size = rows;
}

const std::vector<std::string>& CsvReader::column_names() const noexcept { return state_->names; }

const std::vector<bool>& CsvReader::numeric_columns() const noexcept { return state_->numeric; }

long long CsvReader::rows_read() const noexcept { return state_->rows_read; }

} // namespace datamunge::datasets
