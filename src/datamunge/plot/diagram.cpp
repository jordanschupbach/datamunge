/// @file diagram.cpp
/// @brief Native diagrams: thin wrappers over the C API (diagram.h).

#include <datamunge/plot/diagram.hpp>

#include "detail/diagram.hpp"

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {

namespace {
/// @brief C colour of a C++ colour.
datamunge_plot_RGB c_rgb(const RGB& x) noexcept { return {x.r, x.g, x.b, x.alpha}; }

/// @brief C node style of a C++ node style.
datamunge_plot_DiagramNodeStyle c_style(const DiagramNodeStyle& s) noexcept {
  return {s.width,         s.height,       s.font_size,   s.padding, s.corner_radius,
          c_rgb(s.fill),   c_rgb(s.border), c_rgb(s.ink), s.circle};
}

/// @brief C point of a C++ point.
datamunge_plot_DiagramPoint c_point(DiagramPoint p) noexcept { return {p.x, p.y}; }
} // namespace

Diagram::Holder::Holder(double unit_pixels, double max_width) : unit_(unit_pixels), max_width_(max_width) {
  base::check(datamunge_plot_Diagram_create(unit_pixels, max_width, &p_));
}

Diagram::Holder::Holder(datamunge_plot_Diagram* diagram) noexcept
    : p_(diagram), unit_(datamunge_plot_Diagram_unit(diagram)), max_width_(datamunge_plot_Diagram_max_width(diagram)) {}

Diagram::Holder::Holder(const Holder& other) : unit_(other.unit_), max_width_(other.max_width_) {
  if (other.p_) base::check(datamunge_plot_Diagram_clone(other.p_, &p_));
}

Diagram::Holder::Holder(Holder&& other) noexcept
    : p_(std::exchange(other.p_, nullptr)), unit_(other.unit_), max_width_(other.max_width_) {}

Diagram::Holder& Diagram::Holder::operator=(const Holder& other) {
  if (this != &other) {
    Holder copy(other);
    *this = std::move(copy);
  }
  return *this;
}

Diagram::Holder& Diagram::Holder::operator=(Holder&& other) noexcept {
  if (this != &other) {
    datamunge_plot_Diagram_free(p_);
    p_         = std::exchange(other.p_, nullptr);
    unit_      = other.unit_;
    max_width_ = other.max_width_;
  }
  return *this;
}

Diagram::Holder::~Holder() { datamunge_plot_Diagram_free(p_); }

datamunge_plot_Diagram* Diagram::Holder::get() {
  if (!p_) base::check(datamunge_plot_Diagram_create(unit_, max_width_, &p_));
  return p_;
}

Diagram::Diagram(double unit_pixels, double max_width) : h_(unit_pixels, max_width) {}

Diagram&
Diagram::node(std::string id, DiagramPoint centre, std::string label, DiagramNodeStyle style) {
  const auto s = c_style(style);
  base::check(datamunge_plot_Diagram_node(h_.get(), base::text(id), c_point(centre), base::text(label), &s));
  return *this;
}

Diagram& Diagram::text(DiagramPoint centre, std::string label, double font_size, RGB ink) {
  base::check(datamunge_plot_Diagram_text(h_.get(), c_point(centre), base::text(label), font_size, c_rgb(ink)));
  return *this;
}

Diagram& Diagram::label(DiagramPoint centre, std::string label, double font_size, RGB ink) {
  base::check(datamunge_plot_Diagram_label(h_.get(), c_point(centre), base::text(label), font_size, c_rgb(ink)));
  return *this;
}

Diagram& Diagram::path(std::vector<DiagramPoint> points, DiagramStroke stroke) {
  const auto s = c_stroke(stroke);
  base::check(datamunge_plot_Diagram_path(h_.get(), c_points(points), points.size(), &s));
  return *this;
}

Diagram& Diagram::polygon(std::vector<DiagramPoint> points, RGB fill, DiagramStroke stroke) {
  const auto s = c_stroke(stroke);
  base::check(datamunge_plot_Diagram_polygon(h_.get(), c_points(points), points.size(), c_rgb(fill), &s));
  return *this;
}

Diagram& Diagram::raster(DiagramPoint top_left, double cell_width, double cell_height, std::size_t columns, std::vector<RGB> cells) {
  base::check(datamunge_plot_Diagram_raster(h_.get(), c_point(top_left), cell_width, cell_height, columns,
                                            reinterpret_cast<const datamunge_plot_RGB*>(cells.data()), cells.size()));
  return *this;
}

Diagram& Diagram::ellipse(
    DiagramPoint  centre,
    double        radius_x,
    double        radius_y,
    RGB           fill,
    DiagramStroke stroke) {
  const auto s = c_stroke(stroke);
  base::check(datamunge_plot_Diagram_ellipse(h_.get(), c_point(centre), radius_x, radius_y, c_rgb(fill), &s));
  return *this;
}

Diagram& Diagram::edge(
    const std::string& from,
    const std::string& to,
    std::string        label,
    DiagramStroke      stroke) {
  const auto s = c_stroke(stroke);
  base::check(datamunge_plot_Diagram_edge(h_.get(), base::text(from), base::text(to), base::text(label), &s));
  return *this;
}

Diagram& Diagram::link(
    const std::string& from,
    const std::string& to,
    std::string        label,
    DiagramStroke      stroke) {
  const auto s = c_stroke(stroke);
  base::check(datamunge_plot_Diagram_link(h_.get(), base::text(from), base::text(to), base::text(label), &s));
  return *this;
}

double Diagram::measure_text(const std::string& line, double font_size) {
  double width = 0;
  base::check(datamunge_plot_Diagram_measure_text(base::text(line), font_size, &width));
  return width;
}

std::string Diagram::to_svg() const {
  const datamunge_plot_Diagram* d = h_.peek();
  if (!d) throw std::runtime_error("Diagram: cannot render an empty diagram");
  char*       svg  = nullptr;
  std::size_t size = 0;
  base::check(datamunge_plot_Diagram_to_svg(d, &svg, &size));
  base::CBuffer<char> owned(svg);
  return std::string(svg, size);
}

void Diagram::save_svg(const std::string& path) const {
  const datamunge_plot_Diagram* d = h_.peek();
  if (!d) throw std::runtime_error("Diagram: cannot render an empty diagram");
  base::check(datamunge_plot_Diagram_save_svg(d, base::text(path)));
}

Diagram Diagram::rooted_tree(
    const std::vector<std::size_t>& parents,
    const std::vector<std::string>& labels,
    const std::string&              title,
    std::size_t                     max_nodes) {
  std::vector<datamunge_text> views;
  views.reserve(labels.size());
  for (const auto& label : labels) views.push_back(base::text(label));
  datamunge_plot_Diagram* d = nullptr;
  base::check(datamunge_plot_Diagram_rooted_tree(parents.data(), parents.size(), views.data(), views.size(),
                                                 base::text(title), max_nodes, &d));
  return DiagramAccess::adopt(d);
}

} // namespace datamunge::graphics
