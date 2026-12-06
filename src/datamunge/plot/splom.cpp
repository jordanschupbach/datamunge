/// @file splom.cpp
/// @brief Generalized pairs plot construction on top of RPlot panels tiled by RLayout.

#include <datamunge/plot/figure.hpp>
#include <datamunge/plot/splom.h>
#include <datamunge/plot/splom.hpp>

#include "detail/builder.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>

namespace datamunge::graphics {
/// @brief Palette, panel-layout and density helpers private to the pairs plot.
namespace {

/// @brief Copies the shared default colors when the caller leaves group_by()'s palette empty.
std::vector<RGB> default_group_palette() {
  std::size_t count;
  const auto* colors = datamunge_plot_splom_default_palette(&count);
  std::vector<RGB> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i) result.push_back(detail::cpp(colors[i]));
  return result;
}

/// @brief Native selected columns with scoped ownership of the encoded buffers.
struct Input {
  datamunge_plot_SplomData value{}; ///< Encoded matrix columns.
  ~Input() { datamunge_plot_splom_data_clear(&value); }
};

/// @brief Scoped ownership of native categorical level and code buffers.
struct Encoding {
  datamunge_plot_SplomEncoding value{}; ///< Encoding returned by the native core.
  ~Encoding() { datamunge_plot_splom_encoding_clear(&value); }
};

/// @brief Copies native text views into the vectors returned by the C++ accessors.
std::vector<std::string> copy_labels(const datamunge_text* labels, std::size_t count) {
  std::vector<std::string> result;
  result.reserve(count);
  for (std::size_t i = 0; i < count; ++i) result.push_back(detail::str(labels[i]));
  return result;
}

/// @brief Borrows a named text column for the native input helpers.
datamunge_plot_SplomSourceColumn text_column(const std::string& name, const detail::TextArray& labels,
    const std::uint8_t* valid = nullptr) {
  return {base::text(name), {1, labels.size(), nullptr, labels.data(), valid}};
}

/// @brief Checks one proposed fluent option before changing C++ storage.
template<class T>
void check_option(T datamunge_plot_SplomSpec::* field, T value) {
  auto spec = datamunge_plot_splom_defaults();
  spec.*field = value;
  base::check(datamunge_plot_splom_check_options(&spec));
}

} // namespace

Splom::Splom() {
  const auto spec = datamunge_plot_splom_defaults();
  width_ = spec.width;
  height_ = spec.height;
  dpi_ = spec.dpi;
  color_ = detail::cpp(spec.color);
  marker_size_ = spec.marker_size;
  diagonal_ = static_cast<Diagonal>(spec.diagonal);
  bins_ = spec.bins;
  span_ = spec.span;
  level_ = spec.prediction_level;
  show_grid_ = spec.show_grid;
}

Splom Splom::create(const dstruct::DataFrame& data, std::vector<std::string> columns) {
  using ColumnType = dstruct::DataFrame::ColumnType;
  Splom result;
  const auto names = data.columns();
  std::vector<detail::TextArray> labels;
  std::vector<datamunge_plot_SplomSourceColumn> input;
  labels.reserve(names.size());
  input.reserve(names.size());
  for (const auto& name : names) {
    if (data.column_type(name) == ColumnType::Numeric) {
      const auto& x = data.numeric_column(name);
      input.push_back({base::text(name), {0,x.size(),x.values().data(),nullptr,x.validity().data()}});
    } else {
      const auto& x = data.string_column(name);
      input.push_back(text_column(name,labels.emplace_back(x.values()),x.validity().data()));
    }
  }

  const detail::TextArray requests(columns);
  Input prepared;
  base::check(datamunge_plot_splom_prepare(input.data(),input.size(),data.nrows(),requests.data(),
      requests.size(),&prepared.value));
  result.rows_ = prepared.value.n_rows;
  for (std::size_t i = 0; i < prepared.value.n_columns; ++i) {
    const auto& selected = prepared.value.columns[i];
    result.names_.push_back(detail::str(selected.name));
    result.categorical_.push_back(selected.categorical);
    auto& values = result.values_.emplace_back();
    auto& codes = result.codes_.emplace_back();
    result.levels_.push_back(copy_labels(selected.levels,selected.n_levels));
    if (selected.values) values.assign(selected.values,selected.values+result.rows_);
    if (selected.codes) codes.assign(selected.codes,selected.codes+result.rows_);
  }
  for (const auto& name : names) {
    if (data.column_type(name) != ColumnType::String) continue;
    const auto& column = data.string_column(name);
    auto values = column.values();
    for (std::size_t i = 0; i < values.size(); ++i) {
      if (column.is_null(i)) values[i].clear();
    }
    result.string_names_.push_back(name);
    result.string_cols_.push_back(std::move(values));
  }
  result.group_index_.assign(result.rows_, -1);
  return result;
}

Splom& Splom::title(std::string value) {
  title_ = std::move(value);
  return *this;
}

Splom& Splom::size(std::size_t width, std::size_t height) {
  auto spec = datamunge_plot_splom_defaults();
  spec.width = width;
  spec.height = height;
  base::check(datamunge_plot_splom_check_options(&spec));
  width_ = width;
  height_ = height;
  return *this;
}

Splom& Splom::dpi(double value) {
  check_option(&datamunge_plot_SplomSpec::dpi,value);
  dpi_ = value;
  return *this;
}

Splom& Splom::color(RGB value) {
  color_ = value;
  group_by("");
  return *this;
}

Splom& Splom::group_by(const std::string& column, std::vector<RGB> palette) {
  point_colors_.clear();
  factor_codes_.clear();
  factor_palette_.clear();
  if (column.empty()) {
    group_column_.clear();
    group_names_.clear();
    palette_.clear();
    std::fill(group_index_.begin(), group_index_.end(), -1);
    return *this;
  }
  const auto it = std::find(string_names_.begin(), string_names_.end(), column);
  const bool available = it != string_names_.end();
  Encoding encoded;
  if (available) {
    const auto index = static_cast<std::size_t>(it - string_names_.begin());
    const detail::TextArray labels(string_cols_[index]);
    const auto source = text_column(*it,labels);
    base::check(datamunge_plot_splom_group(&source,1,base::text(column),&encoded.value));
    group_names_ = copy_labels(encoded.value.levels,encoded.value.n_levels);
  } else {
    base::check(datamunge_plot_splom_group(nullptr,0,base::text(column),&encoded.value));
  }
  group_column_ = column;
  if (rows_) std::copy_n(encoded.value.codes,rows_,group_index_.begin());
  palette_ = palette.empty() ? default_group_palette() : std::move(palette);
  return *this;
}

Splom& Splom::point_colors(std::vector<RGB> colors) {
  group_by("");
  point_colors_ = std::move(colors);
  return *this;
}

Splom& Splom::color_by_factor(std::vector<int> factor, std::vector<RGB> palette) {
  datamunge_plot_RGB* raw = nullptr;
  base::check(datamunge_plot_splom_factor_colors(rows_,factor.data(),factor.size(),detail::c(palette),
      palette.size(),detail::c(color_),&raw));
  const base::CBuffer<datamunge_plot_RGB> native(raw);
  std::vector<RGB> colors;
  colors.reserve(rows_);
  for (std::size_t i = 0; i < rows_; ++i) colors.push_back(detail::cpp(raw[i]));
  point_colors(std::move(colors));
  factor_codes_ = std::move(factor);
  factor_palette_ = std::move(palette);
  return *this;
}

Splom& Splom::level_palette(std::vector<RGB> colors) {
  level_palette_ = std::move(colors);
  return *this;
}

Splom& Splom::marker_size(double value) {
  check_option(&datamunge_plot_SplomSpec::marker_size,value);
  marker_size_ = value;
  return *this;
}

Splom& Splom::diagonal(Diagonal kind) {
  diagonal_ = kind;
  return *this;
}

Splom& Splom::bins(std::size_t value) {
  check_option(&datamunge_plot_SplomSpec::bins,value);
  bins_ = value;
  return *this;
}

Splom& Splom::span(double value) {
  check_option(&datamunge_plot_SplomSpec::span,value);
  span_ = value;
  return *this;
}

Splom& Splom::prediction_level(double value) {
  check_option(&datamunge_plot_SplomSpec::prediction_level,value);
  level_ = value;
  return *this;
}

Splom& Splom::show_grid(bool enabled) {
  show_grid_ = enabled;
  return *this;
}

bool Splom::is_categorical(std::size_t index) const {
  if (index >= names_.size()) throw std::out_of_range("Splom::is_categorical: index out of range");
  return categorical_[index];
}

const std::vector<std::string>& Splom::levels(std::size_t index) const {
  if (index >= names_.size()) throw std::out_of_range("Splom::levels: index out of range");
  return levels_[index];
}

/// @brief Adapts the matrix's owned columns and settings to the native engine.
class Splom::Replay {
 public:
  /// @brief Borrows data views from a matrix through the lifetime of this adapter.
  explicit Replay(const Splom& matrix) : spec_(datamunge_plot_splom_defaults()) {
    const auto n = matrix.names_.size();
    labels_.reserve(n);
    columns_.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      labels_.emplace_back(matrix.levels_[i]);
      columns_.push_back({base::text(matrix.names_[i]), matrix.values_[i].data(), matrix.codes_[i].data(),
          labels_.back().data(), labels_.back().size(), matrix.categorical_[i]});
    }
    spec_.columns = columns_.data();
    spec_.n_columns = n;
    spec_.n_rows = matrix.rows_;
    spec_.width = matrix.width_;
    spec_.height = matrix.height_;
    spec_.dpi = matrix.dpi_;
    spec_.title = base::text(matrix.title_);
    spec_.groups = matrix.group_index_.data();
    spec_.n_groups = matrix.group_names_.size();
    spec_.group_name = base::text(matrix.group_column_);
    spec_.group_colors = detail::c(matrix.palette_);
    spec_.n_group_colors = matrix.palette_.size();
    spec_.point_colors = detail::c(matrix.point_colors_);
    spec_.n_point_colors = matrix.point_colors_.size();
    spec_.factor = matrix.factor_codes_.empty() ? nullptr : matrix.factor_codes_.data();
    spec_.factor_colors = detail::c(matrix.factor_palette_);
    spec_.n_factor_colors = matrix.factor_palette_.size();
    spec_.level_colors = detail::c(matrix.level_palette_);
    spec_.n_level_colors = matrix.level_palette_.size();
    spec_.color = detail::c(matrix.color_);
    spec_.marker_size = matrix.marker_size_;
    spec_.diagonal = static_cast<datamunge_plot_SplomDiagonal>(matrix.diagonal_);
    spec_.bins = matrix.bins_;
    spec_.span = matrix.span_;
    spec_.prediction_level = matrix.level_;
    spec_.show_grid = matrix.show_grid_;
  }

  /// @brief Writes one panel into C++ scene storage.
  RPlot panel(std::size_t row, std::size_t col) const {
    RPlot plot = RPlot::create();
    detail::Builder builder(plot);
    base::check(datamunge_plot_splom_panel(&spec_, row, col, builder.c()));
    return plot;
  }

  /// @brief Replays every panel into an RLayout, preserving RLayout's SVG cache.
  RLayout layout(const std::string& title) const {
    Context state{RLayout::create(spec_.n_columns, spec_.n_columns), {}, {}};
    state.layout.size(spec_.width, spec_.height).title(title).dpi(spec_.dpi);
    base::check(datamunge_plot_splom_panels(&spec_, &begin, &finish, &state));
    return std::move(state.layout);
  }

 private:
  /// @brief Owns the layout and the panel being filled by a native callback.
  struct Context {
    RLayout layout;                         ///< Collected panels.
    std::optional<RPlot> plot;              ///< Current panel.
    std::optional<detail::Builder> builder; ///< Adapter for the current panel.
  };

  /// @brief Provides an empty plotting target for one native panel.
  static datamunge_status begin(std::size_t, std::size_t, void* user, datamunge_plot_PlotBuilder* plot) {
    auto& state = *static_cast<Context*>(user);
    return base::guard([&] {
      state.plot.emplace(RPlot::create());
      *plot = *state.builder.emplace(*state.plot).c();
    });
  }

  /// @brief Transfers the latest scene to the C++ layout and releases the temporary builder.
  static datamunge_status finish(void* user) {
    auto& state = *static_cast<Context*>(user);
    return base::guard([&] {
      state.layout.add(*state.plot);
      state.builder.reset();
      state.plot.reset();
    });
  }

  std::vector<detail::TextArray> labels_;           ///< Stable label views for each categorical column.
  std::vector<datamunge_plot_SplomColumn> columns_; ///< Views into the source matrix's columns.
  datamunge_plot_SplomSpec spec_;                   ///< Borrowed matrix and rendering options.
};

RPlot Splom::panel(std::size_t row, std::size_t col) const {
  return Replay(*this).panel(row, col);
}

RLayout Splom::layout() const {
  return Replay(*this).layout(title_);
}

std::string Splom::to_svg() const { return layout().to_svg(); }

void Splom::save_svg(const std::string& path) const {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("Splom::save_svg: could not open output file");
  }
  out << to_svg();
}

void Splom::save(const std::string& path) const {
  const auto ext = std::filesystem::path(path).extension().string();
  if (ext == ".svg" || ext.empty()) {
    save_svg(path);
  } else {
    layout().save(path);
  }
}

void Splom::show(const std::string& title_hint) const {
  layout().show(title_hint.empty() ? (title_.empty() ? "datamunge splom" : title_) : title_hint);
}

void Splom::view(const std::string& title_hint) const { show(title_hint); }

Figure::Figure(const Splom& splom) : Figure(splom.layout()) {}

} // namespace datamunge::graphics

namespace datamunge {

graphics::Splom splom(const dstruct::DataFrame& data, std::vector<std::string> columns, const std::string& group_by) {
  graphics::Splom matrix = graphics::Splom::create(data, std::move(columns));
  if (!group_by.empty()) matrix.group_by(group_by);
  matrix.show();
  return matrix;
}

} // namespace datamunge
