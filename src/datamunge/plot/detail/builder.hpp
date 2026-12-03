#pragma once
/// @file builder.hpp
/// @brief Private adapters between the C++ `graphics::Plot` storage and the C scene interfaces
///        of plot.h: detail::Builder implements datamunge_plot_PlotBuilder over a Plot's
///        existing vectors and strings, and detail::ViewHolder fills a datamunge_plot_PlotView
///        that borrows them (no coordinate is copied).

#include <datamunge/base/bridge.hpp>
#include <datamunge/plot/plot.h>
#include <datamunge/plot/plot.hpp>

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics::detail {

static_assert(sizeof(RGB) == sizeof(datamunge_plot_RGB));
static_assert(offsetof(RGB, r) == offsetof(datamunge_plot_RGB, r));
static_assert(offsetof(RGB, g) == offsetof(datamunge_plot_RGB, g));
static_assert(offsetof(RGB, b) == offsetof(datamunge_plot_RGB, b));
static_assert(offsetof(RGB, alpha) == offsetof(datamunge_plot_RGB, alpha));
static_assert(sizeof(ABLine) == sizeof(datamunge_plot_ABLine));
static_assert(offsetof(ABLine, vertical) == offsetof(datamunge_plot_ABLine, vertical));
static_assert(offsetof(ABLine, value) == offsetof(datamunge_plot_ABLine, value));
static_assert(offsetof(ABLine, slope) == offsetof(datamunge_plot_ABLine, slope));
static_assert(offsetof(ABLine, color) == offsetof(datamunge_plot_ABLine, color));
static_assert(offsetof(ABLine, stroke_width) == offsetof(datamunge_plot_ABLine, stroke_width));
static_assert(static_cast<int>(MarkerShape::Circle) == DATAMUNGE_PLOT_MARKER_CIRCLE);
static_assert(static_cast<int>(MarkerShape::Square) == DATAMUNGE_PLOT_MARKER_SQUARE);
static_assert(static_cast<int>(MarkerShape::Triangle) == DATAMUNGE_PLOT_MARKER_TRIANGLE);
static_assert(static_cast<int>(MarkerShape::Diamond) == DATAMUNGE_PLOT_MARKER_DIAMOND);
static_assert(static_cast<int>(MarkerShape::Cross) == DATAMUNGE_PLOT_MARKER_CROSS);
static_assert(static_cast<int>(DataSeries::Kind::Scatter) == DATAMUNGE_PLOT_KIND_SCATTER);
static_assert(static_cast<int>(DataSeries::Kind::Line) == DATAMUNGE_PLOT_KIND_LINE);
static_assert(static_cast<int>(DataSeries::Kind::Bar) == DATAMUNGE_PLOT_KIND_BAR);
static_assert(static_cast<int>(DataSeries::Kind::Box) == DATAMUNGE_PLOT_KIND_BOX);
static_assert(static_cast<int>(DataSeries::Kind::Polygon) == DATAMUNGE_PLOT_KIND_POLYGON);
static_assert(static_cast<int>(DataSeries::Kind::Text) == DATAMUNGE_PLOT_KIND_TEXT);
static_assert(static_cast<int>(DataSeries::Kind::Segment) == DATAMUNGE_PLOT_KIND_SEGMENT);

/// @brief C colour of a C++ colour.
inline datamunge_plot_RGB c(const RGB& x) noexcept { return datamunge_plot_RGB{x.r, x.g, x.b, x.alpha}; }
/// @brief C++ colour of a C colour.
inline RGB cpp(const datamunge_plot_RGB& x) noexcept { return RGB(x.r, x.g, x.b, x.alpha); }
/// @brief A C++ colour array seen as C colours (layout-identical, checked above).
inline const datamunge_plot_RGB* c(const std::vector<RGB>& v) noexcept {
  return reinterpret_cast<const datamunge_plot_RGB*>(v.data());
}
/// @brief C++ colours from a C colour array.
inline std::vector<RGB> cpp(const datamunge_plot_RGB* p, std::size_t n) {
  const auto* first = reinterpret_cast<const RGB*>(p);
  return n ? std::vector<RGB>(first, first + n) : std::vector<RGB>{};
}

/// @brief Text views of a string list, valid while the strings live.
class TextArray {
 public:
  /// @brief Views each string of @p v.
  /// @param v The strings (must outlive this object).
  explicit TextArray(const std::vector<std::string>& v) {
    items_.reserve(v.size());
    for (const auto& s : v) items_.push_back(datamunge_text{s.data(), s.size()});
  }
  /// @brief The views. @return First view (NULL when empty).
  const datamunge_text* data() const noexcept { return items_.data(); }
  /// @brief Number of views. @return The count.
  std::size_t size() const noexcept { return items_.size(); }

 private:
  std::vector<datamunge_text> items_; ///< One view per string.
};

/// @brief Row views of a ragged matrix (one datamunge_cvec_f64 per row).
inline std::vector<datamunge_cvec_f64> rows(const std::vector<std::vector<double>>& m) {
  std::vector<datamunge_cvec_f64> out;
  out.reserve(m.size());
  for (const auto& r : m) out.push_back(datamunge_cvec_f64{r.data(), r.size(), 1});
  return out;
}

/// @brief Copies a C text view into a std::string (a NULL view gives "").
inline std::string str(datamunge_text t) { return t.size ? std::string(t.data, t.size) : std::string(); }

/// @brief Access to Plot's private storage (friend of Plot).
class PlotAccess {
 public:
  /// @brief The settings record of @p p.
  static datamunge_plot_PlotSettings& settings(Plot& p) noexcept { return p.settings_; }
  /// @brief The settings record of @p p (read only).
  static const datamunge_plot_PlotSettings& settings(const Plot& p) noexcept { return p.settings_; }
  /// @brief The title, subtitle or an axis label of @p p.
  static std::string& text(Plot& p, datamunge_plot_TextField which) noexcept {
    switch (which) {
      case DATAMUNGE_PLOT_SUBTITLE: return p.subtitle_;
      case DATAMUNGE_PLOT_X_LABEL: return p.x_label_;
      case DATAMUNGE_PLOT_Y_LABEL: return p.y_label_;
      case DATAMUNGE_PLOT_TITLE:
      default: return p.title_;
    }
  }
  /// @brief The layers of @p p.
  static std::vector<DataSeries>& series(Plot& p) noexcept { return p.series_; }
  /// @brief The reference lines of @p p.
  static std::vector<ABLine>& ablines(Plot& p) noexcept { return p.ablines_; }
  /// @brief The manual legend rows of @p p.
  static std::vector<LegendEntry>& legend(Plot& p) noexcept { return p.legend_entries_; }
  /// @brief The custom tick labels of one axis of @p p.
  static std::vector<std::string>& tick_labels(Plot& p, datamunge_plot_Axis a) noexcept {
    return a == DATAMUNGE_PLOT_AXIS_Y ? p.y_tick_labels_ : p.x_tick_labels_;
  }
  /// @brief The custom tick positions of one axis of @p p.
  static std::vector<double>& tick_positions(Plot& p, datamunge_plot_Axis a) noexcept {
    return a == DATAMUNGE_PLOT_AXIS_Y ? p.y_tick_positions_ : p.x_tick_positions_;
  }
};

/// @brief Borrowed C view of one C++ layer.
inline datamunge_plot_DataSeriesView view_of(const DataSeries& s) noexcept {
  datamunge_plot_DataSeriesView v = datamunge_plot_DataSeriesView_default();
  v.kind = static_cast<datamunge_plot_DataSeriesKind>(s.kind);
  v.x = s.x.data();
  v.nx = s.x.size();
  v.y = s.y.data();
  v.ny = s.y.size();
  v.label = datamunge_text{s.label.data(), s.label.size()};
  v.color = c(s.color);
  v.stroke_width = s.stroke_width;
  v.marker_size = s.marker_size;
  v.bar_width = s.bar_width;
  v.filled = s.filled;
  v.text_hjust = s.text_hjust;
  v.point_colors = c(s.point_colors);
  v.n_point_colors = s.point_colors.size();
  v.marker_shape = static_cast<datamunge_plot_MarkerShape>(s.marker_shape);
  return v;
}

/// @brief datamunge_plot_PlotBuilder over a C++ Plot (verbs write straight into its vectors).
///
/// A wrapper that owns its arguments by value can adopt() them: when the C verb hands the
/// same array (same pointer and length) to add_series(), it is moved into the layer instead of
/// copied. Anything else (data the verb computed, a second layer over the same array) is
/// copied. The builder holds a pointer to itself in its C interface, so it is neither copied
/// nor moved.
class Builder {
 public:
  /// @brief A builder writing into @p plot.
  explicit Builder(Plot& plot) noexcept : plot_(plot), b_{this, &kVtable} {}
  Builder(const Builder&) = delete;
  Builder& operator=(const Builder&) = delete;
  /// @brief The C interface to pass to the verbs. @return The builder.
  datamunge_plot_PlotBuilder* c() noexcept { return &b_; }

  /// @brief Lets add_series() move @p v when a layer's x or y is exactly its contents.
  Builder& adopt(std::vector<double>& v) noexcept {
    adopted_ = true;
    for (auto*& slot : doubles_) {
      if (!slot) {
        slot = &v;
        break;
      }
    }
    return *this;
  }
  /// @brief Lets add_series() move @p s when a layer's label is exactly its contents.
  Builder& adopt(std::string& s) noexcept {
    label_ = &s;
    return *this;
  }
  /// @brief Lets add_series() move @p v when a layer's point colours are exactly its contents.
  Builder& adopt(std::vector<RGB>& v) noexcept {
    colors_ = &v;
    return *this;
  }

 private:
  static Builder& self(void* p) noexcept { return *static_cast<Builder*>(p); }
  static Plot& plot(void* p) noexcept { return self(p).plot_; }

  void take(std::vector<double>& out, const double* data, std::size_t n) {
    if (n == 0) return;
    if (!adopted_) {
      out.assign(data, data + n);
      return;
    }
    for (auto*& slot : doubles_) {
      if (slot && slot->data() == data && slot->size() == n) {
        out = std::move(*slot);
        slot = nullptr;
        return;
      }
    }
    out.assign(data, data + n);
  }
  DataSeries series(const datamunge_plot_DataSeriesView& v) {
    DataSeries s;
    s.kind = static_cast<DataSeries::Kind>(v.kind);
    take(s.x, v.x, v.nx);
    take(s.y, v.y, v.ny);
    if (label_ && v.label.size && v.label.data == label_->data() && v.label.size == label_->size()) {
      s.label = std::move(*label_);
      label_ = nullptr;
    } else if (v.label.size) {
      s.label.assign(v.label.data, v.label.size);
    }
    s.color = detail::cpp(v.color);
    s.stroke_width = v.stroke_width;
    s.marker_size = v.marker_size;
    s.bar_width = v.bar_width;
    s.filled = v.filled;
    s.text_hjust = v.text_hjust;
    if (colors_ && v.n_point_colors && v.point_colors == detail::c(*colors_) && v.n_point_colors == colors_->size()) {
      s.point_colors = std::move(*colors_);
      colors_ = nullptr;
    } else if (v.n_point_colors) {
      const auto* first = reinterpret_cast<const RGB*>(v.point_colors);
      s.point_colors.assign(first, first + v.n_point_colors);
    }
    s.marker_shape = static_cast<MarkerShape>(v.marker_shape);
    return s;
  }

  static datamunge_plot_PlotSettings* settings(void* p) noexcept { return &PlotAccess::settings(plot(p)); }
  static datamunge_status set_text(void* p, datamunge_plot_TextField which, datamunge_text text) noexcept {
    return base::guard([&] { PlotAccess::text(plot(p), which) = str(text); });
  }
  static datamunge_status set_ticks(void* p, datamunge_plot_Axis axis, const double* pos, std::size_t npos,
                                    const datamunge_text* labels, std::size_t nlabels) noexcept {
    return base::guard([&] {
      std::vector<double> positions(pos, pos + npos);
      std::vector<std::string> l;
      l.reserve(nlabels);
      for (std::size_t i = 0; i < nlabels; ++i) l.push_back(str(labels[i]));
      PlotAccess::tick_positions(plot(p), axis).swap(positions);
      PlotAccess::tick_labels(plot(p), axis).swap(l);
    });
  }
  static datamunge_status add_series(void* p, const datamunge_plot_DataSeriesView* s) noexcept {
    return base::guard([&] {
      // A failure (bad_alloc) leaves the list unchanged; adopted arguments are the wrapper's
      // own by-value copies, so moving them out is not observable.
      PlotAccess::series(plot(p)).push_back(self(p).series(*s));
    });
  }
  static void reserve_series(void* p, std::size_t additional) noexcept {
    // Only a hint: a failed reservation is ignored (add_series() reports it if it recurs).
    try {
      auto& list = PlotAccess::series(plot(p));
      // At least doubling, so many small hints stay amortized O(1) per layer.
      if (list.capacity() - list.size() < additional)
        list.reserve(std::max(list.size() + additional, 2 * list.capacity()));
    } catch (...) {
    }
  }
  static std::size_t series_count(void* p) noexcept { return PlotAccess::series(plot(p)).size(); }
  static void series_at(void* p, std::size_t i, datamunge_plot_DataSeriesView* out) noexcept {
    *out = view_of(PlotAccess::series(plot(p))[i]);
  }
  static datamunge_status edit_series(void* p, std::size_t i, const datamunge_plot_SeriesEdit* e) noexcept {
    DataSeries& s = PlotAccess::series(plot(p))[i];
    if (e->fields & DATAMUNGE_PLOT_EDIT_COLOR) s.color = cpp(e->color);
    if (e->fields & DATAMUNGE_PLOT_EDIT_CLEAR_POINT_COLORS) s.point_colors.clear();
    if (e->fields & DATAMUNGE_PLOT_EDIT_MARKER_SHAPE) s.marker_shape = static_cast<MarkerShape>(e->marker_shape);
    return DATAMUNGE_OK;
  }
  static datamunge_status add_abline(void* p, datamunge_plot_ABLine line) noexcept {
    return base::guard([&] {
      ABLine l;
      l.vertical = line.vertical;
      l.value = line.value;
      l.slope = line.slope;
      l.color = cpp(line.color);
      l.stroke_width = line.stroke_width;
      PlotAccess::ablines(plot(p)).push_back(l);
    });
  }
  static datamunge_status add_legend_entry(void* p, datamunge_text label, datamunge_plot_RGB color) noexcept {
    return base::guard([&] { PlotAccess::legend(plot(p)).push_back(LegendEntry{str(label), cpp(color)}); });
  }

  static constexpr datamunge_plot_PlotBuilderVtable kVtable{
      &Builder::settings,   &Builder::set_text,    &Builder::set_ticks,  &Builder::add_series,
      &Builder::series_count, &Builder::series_at, &Builder::edit_series, &Builder::add_abline,
      &Builder::add_legend_entry, &Builder::reserve_series};

  Plot& plot_;
  datamunge_plot_PlotBuilder b_;
  std::vector<double>* doubles_[4]{};
  bool adopted_ = false; ///< whether any vector was adopted (else take() just copies)
  std::string* label_ = nullptr;
  std::vector<RGB>* colors_ = nullptr;
};

/// @brief A datamunge_plot_PlotView borrowing a C++ Plot for one call (O(layers + tick labels)
///        to build; no coordinates are copied).
class ViewHolder {
 public:
  /// @brief Builds the view of @p p (which must outlive this object and stay unchanged).
  explicit ViewHolder(const Plot& p) {
    Plot& m = const_cast<Plot&>(p); // read only; PlotAccess has no const overloads for lists
    for (const auto& s : PlotAccess::series(m)) series_.push_back(view_of(s));
    for (const auto& e : PlotAccess::legend(m)) {
      legend_labels_.push_back(datamunge_text{e.label.data(), e.label.size()});
      legend_colors_.push_back(c(e.color));
    }
    for (int a = 0; a < 2; ++a) {
      for (const auto& s : PlotAccess::tick_labels(m, static_cast<datamunge_plot_Axis>(a)))
        ticks_[a].push_back(datamunge_text{s.data(), s.size()});
    }
    v_.settings = &PlotAccess::settings(p);
    v_.title = text_of(PlotAccess::text(m, DATAMUNGE_PLOT_TITLE));
    v_.subtitle = text_of(PlotAccess::text(m, DATAMUNGE_PLOT_SUBTITLE));
    v_.x_label = text_of(PlotAccess::text(m, DATAMUNGE_PLOT_X_LABEL));
    v_.y_label = text_of(PlotAccess::text(m, DATAMUNGE_PLOT_Y_LABEL));
    v_.series = series_.data();
    v_.n_series = series_.size();
    v_.ablines = reinterpret_cast<const datamunge_plot_ABLine*>(PlotAccess::ablines(m).data());
    v_.n_ablines = PlotAccess::ablines(m).size();
    v_.legend_labels = legend_labels_.data();
    v_.legend_colors = legend_colors_.data();
    v_.n_legend = legend_labels_.size();
    v_.x_tick_labels = ticks_[0].data();
    v_.n_x_tick_labels = ticks_[0].size();
    v_.x_tick_positions = PlotAccess::tick_positions(m, DATAMUNGE_PLOT_AXIS_X).data();
    v_.n_x_tick_positions = PlotAccess::tick_positions(m, DATAMUNGE_PLOT_AXIS_X).size();
    v_.y_tick_labels = ticks_[1].data();
    v_.n_y_tick_labels = ticks_[1].size();
    v_.y_tick_positions = PlotAccess::tick_positions(m, DATAMUNGE_PLOT_AXIS_Y).data();
    v_.n_y_tick_positions = PlotAccess::tick_positions(m, DATAMUNGE_PLOT_AXIS_Y).size();
  }
  ViewHolder(const ViewHolder&) = delete;
  ViewHolder& operator=(const ViewHolder&) = delete;
  /// @brief The view. @return Valid while this object lives.
  const datamunge_plot_PlotView* view() const noexcept { return &v_; }

 private:
  static datamunge_text text_of(const std::string& s) noexcept { return datamunge_text{s.data(), s.size()}; }

  std::vector<datamunge_plot_DataSeriesView> series_;
  std::vector<datamunge_text> legend_labels_;
  std::vector<datamunge_plot_RGB> legend_colors_;
  std::vector<datamunge_text> ticks_[2];
  datamunge_plot_PlotView v_{};
};

} // namespace datamunge::graphics::detail
