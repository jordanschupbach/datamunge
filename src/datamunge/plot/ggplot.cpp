/// @file ggplot.cpp
/// @brief Grammar-of-graphics configuration and adapters for native plot layers.
#include <datamunge/plot/ggplot.hpp>
#include <datamunge/plot/figure.hpp>
#include <datamunge/plot/ggplot.h>
#include <datamunge/plot/ggplot_distribution.h>

#include "detail/builder.hpp"

#include <datamunge/stats/lm.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace datamunge::graphics {
/// @brief DataFrame and formula adapters for the C panel compiler.
namespace {

using dstruct::DataFrame;

/// @brief Owns named column views over a borrowed C++ frame.
class FrameView {
 public:
  /// @brief Prepares to borrow referenced columns from the source frame.
  explicit FrameView(const DataFrame& source) : source_(source) {
    columns_.reserve(4);
    frame_.n_rows = source.nrows();
  }

  /// @brief Adds a borrowed column once, deferring missing-name diagnostics to replay.
  void add(const std::string& name) {
    if (name.empty() || std::ranges::any_of(columns_, [&](const auto& c) {
          return std::string_view(c.name.data, c.name.size) == name;
        }) || !source_.has_column(name)) return;
    if (source_.column_type(name) == DataFrame::ColumnType::String) {
      const auto& values = source_.string_column(name);
      const auto& labels = text_.emplace_back(values.values());
      columns_.push_back({base::text(name), {1, labels.size(), nullptr, labels.data(), values.validity().data()}});
    } else {
      const auto& values = source_.numeric_column(name);
      columns_.push_back({base::text(name), {0, values.size(), values.values().data(), nullptr, values.validity().data()}});
    }
    frame_.columns = columns_.data();
    frame_.n_columns = columns_.size();
  }

  /// @brief Returns the borrowed C frame, valid while this object and the source frame live.
  const datamunge_plot_GGFrame& get() const noexcept { return frame_; }

 private:
  const DataFrame& source_;                         ///< Source of the borrowed column data.
  std::vector<detail::TextArray> text_;              ///< Byte views of string columns.
  std::vector<datamunge_plot_GGColumn> columns_;     ///< Named views of all columns.
  datamunge_plot_GGFrame frame_{};                   ///< View of the complete frame.
};

/// @brief Preserves the old stream locale and precision on numeric category labels.
datamunge_status format_number(double value, void*, datamunge_text_buffer* out) {
  return base::guard([&] {
    std::ostringstream stream;
    stream << value;
    const auto label = stream.str();
    datamunge_text_append(out, base::text(label));
  });
}

/// @brief Preserves the C++ null access error produced by the previous row filter.
void check_ggplot(datamunge_status status) {
  if (status == DATAMUNGE_INVALID_ARGUMENT &&
      std::string_view(datamunge_last_error()) == "ggplot: grouping column contains null")
    (void)std::get<double>(DataFrame::cell_type{});
  base::check(status);
}

/// @brief Tests for ordinary ASCII formula names that resolve directly to a numeric column.
bool identifier(std::string_view name) {
  if (name.empty()) return false;
  const auto letter = [](char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; };
  if (!letter(name.front())) return false;
  return std::ranges::all_of(name, [&](char c) { return letter(c) || (c >= '0' && c <= '9'); });
}

/// @brief Uses the formula adapter for expression-like names or special numeric values.
bool needs_formula(const datamunge_plot_GGFrame& frame, const Aes& mapping) {
  if (mapping.x == mapping.y || !identifier(mapping.x) || !identifier(mapping.y)) return true;
  for (std::size_t i = 0; i < frame.n_columns; ++i) {
    const auto& col = frame.columns[i];
    const auto name = std::string_view(col.name.data, col.name.size);
    if (name != mapping.x && name != mapping.y) continue;
    const auto& values = col.values;
    if (values.is_string || !values.size) continue;
    if (!std::all_of(values.numbers, values.numbers + values.size, [](double value) { return std::isfinite(value); }))
      return true;
  }
  return false;
}

/// @brief Borrowed formula names for the deferred smoother.
struct FormulaNames {
  const Aes& mapping; ///< Original x and y mappings.
};

/// @brief Preserves formula parsing and missing-value behavior for the exceptional smooth cases.
datamunge_status fit_formula(const double* x, const double* y, std::size_t count, const double* at, double* fitted, void* user) {
  return base::guard([&] {
    const auto& mapping = static_cast<const FormulaNames*>(user)->mapping;
    DataFrame data;
    data.add_column(mapping.x, std::vector<double>(x, x + count));
    data.add_column(mapping.y, std::vector<double>(y, y + count));
    const stats::LM lm(data, mapping.y + " ~ " + mapping.x);
    DataFrame newdata;
    newdata.add_column(mapping.x, std::vector<double>{at[0], at[1]});
    const auto result = lm.predict(newdata);
    fitted[0] = result[0];
    fitted[1] = result[1];
  });
}

/// @brief Owns native facet membership and labels for a C++ layout or viewer.
struct FacetPlan {
  datamunge_plot_GGFacets plan{}; ///< Owned native facet plan.

  /// @brief Builds a facet plan and validates that it contains at least one panel.
  FacetPlan(const datamunge_plot_GGFrame& frame, const std::string& column, std::size_t cols, const char* empty_error) {
    check_ggplot(datamunge_plot_gg_facets(&frame, base::text(column), cols, format_number, nullptr, &plan));
    if (!plan.groups.count) {
      datamunge_plot_GGFacets_free(&plan);
      throw std::runtime_error(empty_error);
    }
  }

  /// @brief Releases facet indices and labels.
  ~FacetPlan() { datamunge_plot_GGFacets_free(&plan); }
};

} // namespace

RPlot& RPlot::density(const std::vector<double>& sample, std::string label, RGBA color) {
  detail::Builder builder(*this);
  base::check(datamunge_plot_density(builder.c(), datamunge_cvec_f64_of(sample.data(), sample.size()),
      base::text(label), detail::c(color)));
  return *this;
}

RPlot& RPlot::violin(double position, const std::vector<double>& sample, double width, RGBA color) {
  detail::Builder builder(*this);
  base::check(datamunge_plot_violin(builder.c(), position, datamunge_cvec_f64_of(sample.data(), sample.size()),
      width, detail::c(color)));
  return *this;
}

GGPlot GGPlot::create(const dstruct::DataFrame& data, Aes mapping) {
  GGPlot g;
  g.data_ = data;
  g.mapping_ = std::move(mapping);
  return g;
}

GGPlot& GGPlot::geom_point(RGB color, double size) {
  layers_.push_back(Layer{GeomKind::Point, color, size, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_line(RGB color, double width) {
  layers_.push_back(Layer{GeomKind::Line, color, width, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_bar(RGB color) {
  layers_.push_back(Layer{GeomKind::Bar, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_col(RGB color) {
  layers_.push_back(Layer{GeomKind::Col, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_histogram(std::size_t bins, RGB color) {
  layers_.push_back(Layer{GeomKind::Histogram, color, 0.0, bins, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_boxplot(RGB color) {
  layers_.push_back(Layer{GeomKind::Boxplot, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_smooth(RGB color) {
  layers_.push_back(Layer{GeomKind::Smooth, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_area(RGB color) {
  layers_.push_back(Layer{GeomKind::Area, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::geom_ribbon(std::string ymin_col, std::string ymax_col, RGB color) {
  layers_.push_back(Layer{GeomKind::Ribbon, color, 0.0, 0, std::move(ymin_col), std::move(ymax_col)});
  return *this;
}

GGPlot& GGPlot::geom_density(RGB color) {
  layers_.push_back(Layer{GeomKind::Density, color, 0.0, 0, "", ""});
  return *this;
}

GGPlot& GGPlot::facet_wrap(std::string column, std::size_t ncol) {
  facet_column_ = std::move(column);
  facet_ncol_ = ncol;
  return *this;
}

GGPlot& GGPlot::theme_minimal() {
  theme_ = GGTheme::Minimal;
  return *this;
}

GGPlot& GGPlot::theme_bw() {
  theme_ = GGTheme::BW;
  return *this;
}

GGPlot& GGPlot::theme_classic() {
  theme_ = GGTheme::Classic;
  return *this;
}

GGPlot& GGPlot::scale_color_manual(std::vector<RGB> values) {
  palette_override_ = std::move(values);
  return *this;
}

GGPlot& GGPlot::labs(std::string title, std::string x, std::string y) {
  title_override_ = std::move(title);
  x_label_override_ = std::move(x);
  y_label_override_ = std::move(y);
  return *this;
}

/// @brief Keeps named data, layer options, and callback context alive across facet panels.
class GGPlot::Replay {
 public:
  /// @brief Borrows the source frame and converts the C++ layer configuration once.
  Replay(const GGPlot& plot, const DataFrame& data) : frame_(data), formula_{plot.mapping_} {
    const auto& mapping = plot.mapping_;
    const auto& group = !mapping.group.empty() ? mapping.group : !mapping.color.empty() ? mapping.color : mapping.fill;
    frame_.add(mapping.x);
    frame_.add(mapping.y);
    frame_.add(group);
    frame_.add(plot.facet_column_);
    layers_.reserve(plot.layers_.size());
    bool has_smooth = false;
    for (const auto& layer : plot.layers_) {
      layers_.push_back({static_cast<datamunge_plot_GGGeom>(layer.kind), detail::c(layer.color),
          layer.size, layer.bins, base::text(layer.ymin_col), base::text(layer.ymax_col)});
      frame_.add(layer.ymin_col);
      frame_.add(layer.ymax_col);
      has_smooth |= layer.kind == GeomKind::Smooth;
    }
    spec_ = {base::text(mapping.x), base::text(mapping.y), base::text(group),
        layers_.data(), layers_.size(), static_cast<datamunge_plot_GGTheme>(plot.theme_),
        detail::c(plot.palette_override_), plot.palette_override_.size(), base::text(plot.title_override_),
        base::text(plot.x_label_override_), base::text(plot.y_label_override_), format_number,
        has_smooth && needs_formula(frame_.get(), mapping) ? fit_formula : nullptr, &formula_};
  }

  /// @brief Frame handle used for planning facet rows.
  const datamunge_plot_GGFrame& frame() const noexcept { return frame_.get(); }

  /// @brief Draws the selected rows, or the first count rows when rows is NULL.
  RPlot panel(const std::size_t* rows, std::size_t count, datamunge_text title) const {
    RPlot result = RPlot::create();
    detail::Builder builder(result);
    check_ggplot(datamunge_plot_gg_panel(builder.c(), &frame_.get(), rows, count, &spec_, title));
    return result;
  }

 private:
  FrameView frame_;                            ///< Borrowed frame columns and string views.
  FormulaNames formula_;                       ///< Context for exceptional formula cases.
  std::vector<datamunge_plot_GGLayer> layers_;  ///< Owned array of borrowed layer parameters.
  datamunge_plot_GGSpec spec_{};                ///< Native replay configuration.
};

RPlot GGPlot::build_panel(const dstruct::DataFrame& panel_data, const std::string& panel_title) const {
  const Replay replay(*this, panel_data);
  return replay.panel(nullptr, replay.frame().n_rows, base::text(panel_title));
}

RLayout GGPlot::facet_layout() const {
  const Replay replay(*this, data_);
  const FacetPlan facets(replay.frame(), facet_column_, facet_ncol_, "GGPlot::save: facet_wrap column has no values");
  auto layout = RLayout::create(facets.plan.rows, facets.plan.cols);
  const auto& groups = facets.plan.groups;
  for (std::size_t i = 0; i < groups.count; ++i) {
    const std::size_t start = groups.offsets[i];
    layout.add(replay.panel(groups.rows + start, groups.offsets[i + 1] - start, facets.plan.labels[i]));
  }
  return layout;
}

std::string GGPlot::to_svg() const {
  if (facet_column_.empty()) {
    return build_panel(data_, "").to_svg();
  }
  return facet_layout().to_svg();
}

void GGPlot::save_svg(const std::string& path) const {
  std::ofstream out(path);
  if (!out) {
    throw std::runtime_error("GGPlot::save_svg: could not open output file");
  }
  out << to_svg();
}

void GGPlot::save(const std::string& path) const {
  const auto ext = std::filesystem::path(path).extension().string();
  if (ext == ".svg" || ext.empty()) {
    save_svg(path);
  } else if (facet_column_.empty()) {
    build_panel(data_, "").save(path);
  } else {
    facet_layout().save(path);
  }
}

void GGPlot::show(const std::string& title_hint) const {
  if (facet_column_.empty()) {
    build_panel(data_, "").show(title_hint);
    return;
  }

  const Replay replay(*this, data_);
  const FacetPlan facets(replay.frame(), facet_column_, facet_ncol_, "GGPlot::show: facet_wrap column has no values");
  const auto& groups = facets.plan.groups;
  for (std::size_t i = 0; i < groups.count; ++i) {
    const auto text = facets.plan.labels[i];
    const auto label = detail::str(text);
    const std::size_t start = groups.offsets[i];
    replay.panel(groups.rows + start, groups.offsets[i + 1] - start, text)
        .show(title_hint.empty() ? label : title_hint + ": " + label);
  }
}

Figure::Figure(const GGPlot& plot)
    : Figure(plot.facet_column_.empty() ? Figure(plot.build_panel(plot.data_, "")) : Figure(plot.facet_layout())) {}

} // namespace datamunge::graphics
