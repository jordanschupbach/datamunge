// CSV tables and fitted numeric/categorical feature columns (port of tflow's
// common/data/csv.h; Transform returns a float32 nn::Tensor).
//
// Quoting follows RFC 4180: doubled quotes, embedded delimiters and embedded
// newlines. Accept CRLF or LF records and an optional UTF-8 BOM; preserve field
// whitespace. Require a unique, nonempty header and rectangular records.
//
// Fit feature statistics and categorical vocabularies ONLY on training rows.
// Numeric columns emit a standardized value plus a missing indicator. Empty
// numeric fields (after ASCII trimming) are imputed to the training mean.
// Use population variance of observed training values; constant/all-missing
// columns use scale 1 (all-missing mean 0). Categorical columns preserve exact
// strings, with separate missing and unknown buckets followed by sorted known
// values. Transform never changes the fitted state or sees target columns
// unless the caller explicitly includes them in the feature specification.
//
// nn::read_csv (the library) reads purely numeric CSV into a float64 matrix;
// this header covers quoted text fields and categorical features.
#pragma once

/// @file csv.hpp
/// @brief Quoted CSV tables and training-only fitted feature transformations.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <datamunge/nn/csv.h>
#include <datamunge/nn/ops.hpp>
#include <limits>
#include <locale>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "datamunge/nn/binary.hpp"

namespace datamunge::nn::data {

namespace detail {

/// @brief Copy one size-delimited cell or name from native storage.
inline std::string csv_string(datamunge_text text) {
  return text.size ? std::string(text.data, text.size) : std::string{};
}

} // namespace detail

/// @brief Owned rectangular string table with a unique nonempty header.
///
/// ParseCsv validates the structure. Direct caller mutation must preserve it.
/// Row/column positions are zero-based; references expire on storage mutation.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto t = d::ParseCsv("a,b\n1,x\n");
/// const auto& x = t.At(0, t.Column("b")); // "x"
/// @endcode
/// @see ParseCsv()
struct CsvTable {
  std::vector<std::string> header; ///< Unique nonempty column names in source order.
  std::vector<std::vector<std::string>>
      rows; ///< Data cells, excluding header; every row has header width.

            /// @brief Find a column by its exact header name.
            /// @param name Case-sensitive name.
            /// @return Zero-based header index.
            /// @throws std::invalid_argument If the name is absent.
  size_t Column(const std::string& name) const;
  /// @brief Access one cell without numeric coercion.
  /// @param row Zero-based data row.
  /// @param column Zero-based column.
  /// @return Reference into rows, invalidated by mutation.
  /// @throws std::out_of_range On an invalid position.
  const std::string& At(size_t row, size_t column) const { return rows.at(row).at(column); }
};

namespace detail {

/// @brief Keep native header views alive and borrow cells from the mutable C++ table on demand.
class CsvAdapter {
 public:
  /// @brief Borrow an existing C++ CSV table.
  explicit CsvAdapter(const CsvTable& table) : table_(table) {
    if (table.header.size() > local_.size()) overflow_.resize(table.header.size());
    auto* header = overflow_.empty() ? local_.data() : overflow_.data();
    for (size_t i = 0; i < table.header.size(); ++i) header[i] = base::text(table.header[i]);
  }

  /// @brief Native header and cell reader for the duration of the adapter.
  datamunge_nn_CsvView view() const {
    return {overflow_.empty() ? local_.data() : overflow_.data(),
            table_.header.size(), table_.rows.size(), read_cell, &table_};
  }

 private:
  /// @brief Preserve the C++ table's bounds diagnostics across the native call.
  static datamunge_status read_cell(
      const void* context, size_t row, size_t column, datamunge_text* out) noexcept {
    return base::guard([&] {
      const auto& value = static_cast<const CsvTable*>(context)->At(row, column);
      *out = base::text(value);
    });
  }

  const CsvTable& table_;                ///< Original table, borrowed.
  std::array<datamunge_text, 8> local_;  ///< Header views for a small table.
  std::vector<datamunge_text> overflow_; ///< Header views for a wider table.
};

/// @brief Copy a parsed native table into the public C++ value and release native storage.
inline CsvTable own_csv(datamunge_nn_CsvTable* table) {
  base::Handle<datamunge_nn_CsvTable, datamunge_nn_CsvTable_free> handle(table);
  const auto view = datamunge_nn_CsvTable_view(handle.get());
  CsvTable result;
  result.header.reserve(view.columns);
  result.rows.reserve(view.rows);
  for (size_t c = 0; c < view.columns; ++c) result.header.push_back(csv_string(view.headers[c]));
  for (size_t r = 0; r < view.rows; ++r) {
    auto& row = result.rows.emplace_back();
    row.reserve(view.columns);
    for (size_t c = 0; c < view.columns; ++c) {
      datamunge_text cell{};
      base::check(view.cell(view.table, r, c, &cell));
      row.push_back(csv_string(cell));
    }
  }
  return result;
}

} // namespace detail

inline size_t CsvTable::Column(const std::string& name) const {
  const detail::CsvAdapter input(*this);
  size_t column = 0;
  base::check(datamunge_nn_csv_column(input.view(), base::text(name), &column));
  return column;
}

/// @brief Parse quoted CSV with preserved field whitespace.
///
/// Doubled quotes escape a quote inside a quoted field. Embedded newlines are retained.
/// This parser does not validate UTF-8 or interpret missing-value markers.
/// @param text UTF-8-compatible bytes; optional UTF-8 BOM, LF or CRLF records.
/// @param delimiter Single delimiter character, default comma.
/// @return Owned table; header-only input has zero rows.
/// @throws std::invalid_argument On bad quoting, NUL, invalid delimiter, bare CR, absent/duplicate
/// headers or ragged rows.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto t = d::ParseCsv("a,b\n1,\"x,y\"\n");
/// @endcode
///
/// @par References
/// - Shafranovich (2005), RFC 4180, https://www.rfc-editor.org/rfc/rfc4180
/// @see LoadCsv()
inline CsvTable ParseCsv(std::string_view text, char delimiter = ',') {
  datamunge_nn_CsvTable* table = nullptr;
  base::check(datamunge_nn_csv_parse(base::text(text), delimiter, &table));
  return detail::own_csv(table);
}

/// @brief Read at most 128 MiB and parse a CSV table.
/// @param path File path.
/// @param delimiter Field separator, default comma.
/// @return Parsed string table.
/// @throws std::runtime_error On file errors; std::invalid_argument on malformed CSV.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto table = d::LoadCsv("features.csv");
/// @endcode
/// @see ParseCsv()
inline CsvTable LoadCsv(const std::filesystem::path& path, char delimiter = ',') {
  datamunge_nn_CsvTable* table = nullptr;
  const auto status = datamunge_nn_csv_load(path.c_str(), delimiter, &table);
  if (status == DATAMUNGE_IO_ERROR)
    throw std::runtime_error(std::string(datamunge_last_error()) + " " + path.string());
  base::check(status);
  return detail::own_csv(table);
}

/// @brief Parse one finite number or recognise an empty numeric cell.
/// @param text Number with optional ASCII whitespace and leading plus.
/// @return Finite double, or nullopt for whitespace-only input.
/// @throws std::invalid_argument On trailing text, bad signs, nonfinite values or overflow.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto value = d::Numeric(" +1.25e2 "); // 125
/// @endcode
/// @see FeatureColumns
inline std::optional<double> Numeric(std::string_view text) {
  double value = 0;
  bool present = false;
  base::check(datamunge_nn_csv_numeric(base::text(text), &value, &present));
  return present ? std::optional<double>{value} : std::nullopt;
}

/// @brief Numeric standardisation or exact-string categorical one-hot encoding.
enum class FeatureKind {
  kNumeric,    ///< Standardised value and missingness indicator.
  kCategorical ///< Missing, unknown and sorted known-category indicators.
};
/// @brief Named input column and its encoding kind.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// d::FeatureSpec age{"age", d::FeatureKind::kNumeric};
/// @endcode
/// @see FeatureColumns
struct FeatureSpec {
  std::string name; ///< Exact input header name.
  FeatureKind kind; ///< Encoding type.
};
/// @brief Training-only moments or sorted categorical vocabulary for one column.
///
/// Numeric scale is observed population standard deviation; constant or all-missing
/// columns use scale 1 and all-missing mean 0. Vocabulary excludes empty strings.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto t = d::ParseCsv("x\n1\n3\n");
/// const auto f = d::FeatureColumns::Fit(t, {0,1}, {{"x",d::FeatureKind::kNumeric}});
/// const auto mean = f.features()[0].mean; // 2
/// @endcode
/// @see FeatureColumns
struct FittedFeature {
  FeatureSpec              spec;       ///< Input column name and encoding.
  double                   mean  = 0;  ///< Observed training mean, zero if entirely missing.
  double                   scale = 1;  ///< Population deviation, with unit fallback.
  std::vector<std::string> vocabulary; ///< Sorted nonempty training categories.
};

/// @brief Fit immutable numeric/categorical feature state on selected training rows.
///
/// Numeric features emit value then missing indicator. Categories emit missing, unknown,
/// then known categories in sorted order. No target column is inferred. Header lookup
/// makes column order irrelevant. Transform never refits the state; concurrent const calls
/// are safe when the table and fitted object are not being modified.
///
/// @par Example
/// @code
/// namespace d = dm::nn::data;
/// const auto t = d::ParseCsv("x,city\n1,A\n3,B\n9,C\n");
/// const auto f = d::FeatureColumns::Fit(t, {0,1},
/// {{"x",d::FeatureKind::kNumeric},{"city",d::FeatureKind::kCategorical}}); const auto validation =
/// f.Transform(t, {2});
/// @endcode
/// @see FeatureSpec
class FeatureColumns {
 public:
  /// @brief Estimate feature state using only explicitly selected rows.
  /// @param table Rectangular string table.
  /// @param training_rows Nonempty zero-based training indices; duplicates act as repeated
  /// observations.
  /// @param specs Nonempty unique input-column specifications in output order.
  /// @return Fitted object with fixed output names.
  /// @throws std::invalid_argument On invalid specifications, missing columns, invalid numbers or
  /// overflow; std::out_of_range on invalid rows.
  ///
  /// @par Example
  /// @code
  /// namespace d = dm::nn::data;
  /// const auto t = d::ParseCsv("x\n1\n3\n");
  /// const auto f = d::FeatureColumns::Fit(t,{0,1},{{"x",d::FeatureKind::kNumeric}});
  /// @endcode
  /// @see Transform()
  static FeatureColumns Fit(
      const CsvTable&                 table,
      const std::vector<size_t>&      training_rows,
      const std::vector<FeatureSpec>& specs) {
    const detail::CsvAdapter input(table);
    std::array<datamunge_nn_FeatureSpec, 8> local;
    std::vector<datamunge_nn_FeatureSpec> overflow;
    if (specs.size() > local.size()) overflow.resize(specs.size());
    auto* options = overflow.empty() ? local.data() : overflow.data();
    for (size_t i = 0; i < specs.size(); ++i)
      options[i] = {base::text(specs[i].name), static_cast<int>(specs[i].kind)};
    datamunge_nn_FeatureColumns* native = nullptr;
    base::check(datamunge_nn_FeatureColumns_fit(
        input.view(), training_rows.data(), training_rows.size(), options, specs.size(), &native));
    FeatureColumns result;
    NativeFitted handle(native);
    result.state_ = std::make_shared<State>(std::move(handle));
    return result;
  }
  /// @brief Apply fitted preprocessing without changing moments or vocabulary.
  /// @param table Compatible named columns; may be reordered.
  /// @param rows Zero-based rows, in desired output order; may be empty.
  /// @return Owned Float32 [rows, names().size()] tensor without gradient history.
  /// @throws std::logic_error If unfitted; std::invalid_argument on absent columns, invalid numbers
  /// or overflow; std::out_of_range on invalid rows.
  ///
  /// @par Example
  /// @code
  /// namespace d = dm::nn::data;
  /// const auto t = d::ParseCsv("x\n1\n3\n");
  /// const auto x =
  /// d::FeatureColumns::Fit(t,{0,1},{{"x",d::FeatureKind::kNumeric}}).Transform(t,{1});
  /// @endcode
  /// @see Fit()
  datamunge::nn::Tensor Transform(const CsvTable& table, const std::vector<size_t>& rows) const {
    if (!state_) throw std::logic_error("feature columns are not fitted");
    const detail::CsvAdapter input(table);
    auto result = datamunge::nn::empty(
        {static_cast<std::int64_t>(rows.size()), static_cast<std::int64_t>(state_->names.size())}, DType::Float32);
    base::check(datamunge_nn_FeatureColumns_transform(
        state_->native.get(), input.view(), rows.data(), rows.size(), rows.empty() ? nullptr : result.data_ptr<float>()));
    return result;
  }
  /// @brief Inspect fitted state without modifying it.
  /// @return Borrowed state in specification order, valid for the object lifetime.
  const std::vector<FittedFeature>& features() const {
    static const std::vector<FittedFeature> empty;
    return state_ ? state_->features : empty;
  }
  /// @brief Inspect the stable encoded output-column names.
  /// @return Borrowed state in specification order, valid for the object lifetime.
  const std::vector<std::string>& names() const {
    static const std::vector<std::string> empty;
    return state_ ? state_->names : empty;
  }

 private:
  /// @brief Owns the native fitted handle until all C++ copies are released.
  using NativeFitted = base::Handle<datamunge_nn_FeatureColumns, datamunge_nn_FeatureColumns_free>;

  /// @brief Keep the C++ metadata and native fitted state together across copies and assignments.
  struct State {
    /// @brief Materialize the C++ interface's feature and name vectors from native state.
    explicit State(NativeFitted handle) : native(std::move(handle)) {
      size_t count = 0;
      const auto* native_features = datamunge_nn_FeatureColumns_features(native.get(), &count);
      features.reserve(count);
      for (size_t i = 0; i < count; ++i) {
        const auto& feature = native_features[i];
        FittedFeature copy{{detail::csv_string(feature.spec.name), static_cast<FeatureKind>(feature.spec.kind)},
                           feature.mean, feature.scale, {}};
        copy.vocabulary.reserve(feature.vocabulary_size);
        for (size_t v = 0; v < feature.vocabulary_size; ++v)
          copy.vocabulary.push_back(detail::csv_string(feature.vocabulary[v]));
        features.push_back(std::move(copy));
      }
      const auto* native_names = datamunge_nn_FeatureColumns_names(native.get(), &count);
      names.reserve(count);
      for (size_t i = 0; i < count; ++i) names.push_back(detail::csv_string(native_names[i]));
    }

    NativeFitted native;                  ///< Canonical fitted state.
    std::vector<FittedFeature> features;  ///< Borrowable C++ feature descriptions.
    std::vector<std::string> names;       ///< Borrowable C++ output names.
  };

  std::shared_ptr<const State> state_; ///< Shared metadata and native state, absent until fitting.
};

} // namespace datamunge::nn::data
