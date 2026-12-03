/// @file plot_corpus.cpp
/// @brief Differential corpus for the plot C port (plans/c-port-plot.md, section 6 and "Harness").
///
/// Builds a fixed set of scenes through the public C++ plot API only (RPlot verbs of plot.cpp and
/// chart_layers.cpp, every DataSeries kind and marker shape, RLayout, Figure, GGPlot, Diagram,
/// heatmaps, colour bars and filled contours) and writes, per scene, a dump of the built scene
/// (doubles as exact hex, std::to_chars), to_svg(), to_png() and to_pdf() into the output directory. Exceptions thrown
/// while building or rendering are recorded as "<typeid> <what>" in the dump. Run two builds of
/// the library over this program and compare the SHA-256 lists (scripts/plot_corpus/run.sh).
///
///   plot_corpus <out-dir> [--locale <name>]
#include <datamunge/datamunge.hpp>
#include <datamunge/dstruct/dataframe.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/figure.hpp>
#include <datamunge/plot/ggplot.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/plot.hpp>

#include <charconv>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <typeinfo>
#include <vector>

namespace g = datamunge::graphics;
using datamunge::dstruct::DataFrame;

namespace {

std::filesystem::path out_dir;
int                   scene_counter = 0;

/// SplitMix64, so the corpus does not depend on <random>.
struct Rng {
  std::uint64_t s;
  std::uint64_t next() {
    std::uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  double uniform() { return static_cast<double>(next() >> 11) * 0x1.0p-53; }
  double normal() {
    const double u1 = uniform() + 0x1.0p-60;
    const double u2 = uniform();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
  }
  std::vector<double> normals(std::size_t n, double mu = 0.0, double sd = 1.0) {
    std::vector<double> v(n);
    for (double& x : v) x = mu + sd * normal();
    return v;
  }
  std::vector<double> uniforms(std::size_t n, double lo = 0.0, double hi = 1.0) {
    std::vector<double> v(n);
    for (double& x : v) x = lo + (hi - lo) * uniform();
    return v;
  }
};

std::vector<double> seq(double from, double to, std::size_t n) {
  std::vector<double> v(n);
  for (std::size_t i = 0; i < n; ++i) v[i] = n == 1 ? from : from + (to - from) * static_cast<double>(i) / static_cast<double>(n - 1);
  return v;
}

/// Exact hex text of a double (std::to_chars, so it does not depend on LC_NUMERIC).
std::string hexd(double v) {
  char buf[64];
  const auto r = std::to_chars(buf, buf + sizeof buf, v, std::chars_format::hex);
  return std::string(buf, r.ptr);
}

std::string rgb(const g::RGB& c) {
  return std::to_string(c.r) + "," + std::to_string(c.g) + "," + std::to_string(c.b) + "," + hexd(c.alpha);
}

void dump_vec(std::ostream& o, const char* name, const std::vector<double>& v) {
  o << name << "[" << v.size() << "]";
  for (double x : v) o << ' ' << hexd(x);
  o << '\n';
}

void dump_plot(std::ostream& o, const g::Plot& p) {
  o << "size " << p.width() << 'x' << p.height() << " dpi " << hexd(p.dpi()) << '\n';
  o << "title " << p.title_text() << "\nsubtitle " << p.subtitle_text() << "\nxlab " << p.x_label_text()
    << "\nylab " << p.y_label_text() << '\n';
  o << "bg " << rgb(p.background_color()) << " axis " << rgb(p.axes_color()) << " grid " << rgb(p.major_grid_color())
    << " show_grid " << p.grid_visible() << '\n';
  o << "xlim " << p.has_x_limits() << ' ' << hexd(p.x_min()) << ' ' << hexd(p.x_max()) << " ylim " << p.has_y_limits()
    << ' ' << hexd(p.y_min()) << ' ' << hexd(p.y_max()) << " aspect " << hexd(p.aspect_ratio()) << " hide_axes "
    << p.axes_hidden() << '\n';
  o << "margins " << p.has_custom_margins() << ' ' << hexd(p.margin_left()) << ' ' << hexd(p.margin_right()) << ' '
    << hexd(p.margin_top()) << ' ' << hexd(p.margin_bottom()) << " tick_font " << hexd(p.tick_font_px())
    << " pretty " << p.pretty_ticks_enabled() << '\n';
  dump_vec(o, "xtickpos", p.x_tick_position_list());
  dump_vec(o, "ytickpos", p.y_tick_position_list());
  o << "xticklabels";
  for (const auto& s : p.x_tick_label_list()) o << " |" << s;
  o << "\nyticklabels";
  for (const auto& s : p.y_tick_label_list()) o << " |" << s;
  o << '\n';
  for (const auto& s : p.series()) {
    o << "series kind " << static_cast<int>(s.kind) << " label |" << s.label << "| color " << rgb(s.color) << " sw "
      << hexd(s.stroke_width) << " ms " << hexd(s.marker_size) << " bw " << hexd(s.bar_width) << " filled "
      << s.filled << " hjust " << hexd(s.text_hjust) << " marker " << static_cast<int>(s.marker_shape) << '\n';
    dump_vec(o, " x", s.x);
    dump_vec(o, " y", s.y);
    o << " point_colors[" << s.point_colors.size() << "]";
    for (const auto& c : s.point_colors) o << ' ' << rgb(c);
    o << '\n';
  }
  for (const auto& a : p.reference_lines()) {
    o << "abline " << a.vertical << ' ' << hexd(a.value) << ' ' << hexd(a.slope) << ' ' << rgb(a.color) << ' '
      << hexd(a.stroke_width) << '\n';
  }
  for (const auto& e : p.legend_entries()) o << "legend |" << e.label << "| " << rgb(e.color) << '\n';
}

std::string describe(const std::exception& e) { return std::string(typeid(e).name()) + " " + e.what(); }

void write_file(const std::string& name, const std::string& data) {
  std::ofstream f(out_dir / name, std::ios::binary);
  f.write(data.data(), static_cast<std::streamsize>(data.size()));
}

void write_file(const std::string& name, const std::vector<std::uint8_t>& data) {
  std::ofstream f(out_dir / name, std::ios::binary);
  f.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
}

std::string prefix(const std::string& name) {
  char buf[16];
  std::snprintf(buf, sizeof buf, "%03d_", scene_counter++);
  return buf + name;
}

/// Renders one output kind, recording an exception instead of the bytes when it throws.
template <class F>
void output(std::ostringstream& dump, const std::string& file, F&& render) {
  try {
    write_file(file, render());
  } catch (const std::exception& e) {
    dump << "render " << file << " threw " << describe(e) << '\n';
  }
}

/// A scene that builds an RPlot (or anything derived from Plot).
void plot_scene(const std::string& name, const std::function<g::RPlot()>& build, bool raster = true) {
  const std::string base = prefix(name);
  std::ostringstream dump;
  try {
    const g::RPlot p = build();
    dump_plot(dump, p);
    output(dump, base + ".svg", [&] { return p.to_svg(); });
    if (raster) {
      output(dump, base + ".png", [&] { return p.to_png(); });
      output(dump, base + ".pdf", [&] { return p.to_pdf(); });
    }
  } catch (const std::exception& e) {
    dump << "build threw " << describe(e) << '\n';
  }
  write_file(base + ".dump", dump.str());
}

void layout_scene(const std::string& name, const std::function<g::RLayout()>& build) {
  const std::string base = prefix(name);
  std::ostringstream dump;
  try {
    const g::RLayout l = build();
    dump << "layout " << l.rows() << 'x' << l.cols() << " size " << l.width() << 'x' << l.height() << " title "
         << l.title_text() << '\n';
    for (std::size_t i = 0; i < l.panel_count(); ++i) {
      dump << "-- panel " << i << '\n';
      dump_plot(dump, l.panel(i));
    }
    output(dump, base + ".svg", [&] { return l.to_svg(); });
    output(dump, base + ".png", [&] { return l.to_png(); });
    output(dump, base + ".pdf", [&] { return l.to_pdf(); });
  } catch (const std::exception& e) {
    dump << "build threw " << describe(e) << '\n';
  }
  write_file(base + ".dump", dump.str());
}

void figure_scene(const std::string& name, const std::function<g::Figure()>& build) {
  const std::string base = prefix(name);
  std::ostringstream dump;
  try {
    const g::Figure f = build();
    dump << "figure " << f.width() << 'x' << f.height() << " grid " << f.is_grid() << " panels " << f.panel_count()
         << " title " << f.title_text() << '\n';
    for (std::size_t i = 0; i < f.panel_count(); ++i) {
      dump << "-- panel " << i << '\n';
      dump_plot(dump, f.panel(i));
    }
    output(dump, base + ".svg", [&] { return f.to_svg(); });
    output(dump, base + ".png", [&] { return f.to_png(); });
    output(dump, base + ".pdf", [&] { return f.to_pdf(); });
  } catch (const std::exception& e) {
    dump << "build threw " << describe(e) << '\n';
  }
  write_file(base + ".dump", dump.str());
}

void svg_scene(const std::string& name, const std::function<std::string()>& build) {
  const std::string base = prefix(name);
  std::ostringstream dump;
  output(dump, base + ".svg", build);
  write_file(base + ".dump", dump.str());
}

struct Sine : datamunge::Callback {
  double call(double x) override { return std::sin(x) * std::exp(-0.1 * x); }
};

g::RPlot base_plot(const std::string& title) {
  g::RPlot p = g::RPlot::create();
  p.title(title).x_label("x").y_label("y");
  return p;
}

DataFrame iris_like(Rng& rng) {
  DataFrame df;
  std::vector<double>      x, y, lo, hi;
  std::vector<std::string> grp, facet;
  const char*              names[] = {"setosa", "versicolor", "virginica"};
  for (int gi = 0; gi < 3; ++gi) {
    for (int i = 0; i < 20; ++i) {
      const double xv = 4.0 + gi + rng.normal() * 0.4;
      x.push_back(xv);
      y.push_back(1.0 + 0.6 * xv + rng.normal() * 0.3);
      lo.push_back(y.back() - 0.5);
      hi.push_back(y.back() + 0.5);
      grp.push_back(names[gi]);
      facet.push_back(i % 2 ? "odd" : "even");
    }
  }
  df.add_column("x", x);
  df.add_column("y", y);
  df.add_column("lo", lo);
  df.add_column("hi", hi);
  df.add_column("grp", grp);
  df.add_column("facet", facet);
  return df;
}

void run_corpus() {
  Rng       rng{0x5eed0001ULL};
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // ---- Core verbs of plot.cpp --------------------------------------------------------------
  {
    auto x = seq(0, 10, 50), y = rng.normals(50, 2, 1.5);
    plot_scene("points_lines", [=] {
      auto p = base_plot("points & lines <&> \"quoted\"");
      p.subtitle("subtitle: naïve café — ∑ μ").points(x, y, "pts").lines(x, y, "line", {220, 38, 38, 0.5}, 3.0);
      return p;
    });
  }
  {
    const g::MarkerShape shapes[] = {g::MarkerShape::Circle, g::MarkerShape::Square, g::MarkerShape::Triangle,
                                     g::MarkerShape::Diamond, g::MarkerShape::Cross};
    auto xs = rng.uniforms(60, -3, 3);
    auto ys = rng.uniforms(60, -3, 3);
    plot_scene("marker_shapes", [=] {
      auto p = base_plot("markers");
      for (int k = 0; k < 5; ++k) {
        std::vector<double> x(xs.begin() + 12 * k, xs.begin() + 12 * k + 12);
        std::vector<double> y(ys.begin() + 12 * k, ys.begin() + 12 * k + 12);
        p.points(x, y, "shape " + std::to_string(k), {40 * k, 99, 235, 0.3 + 0.15 * k}, 3.0 + k).marker(shapes[k]);
      }
      return p;
    });
  }
  {
    auto x = rng.uniforms(30), y = rng.uniforms(30);
    std::vector<g::RGB> cols{{255, 0, 0}, {0, 128, 0, 0.5}, {"#1f77b4"}, {"Magenta"}, {"#11223380"}};
    plot_scene("points_colored", [=] {
      auto p = base_plot("points_colored");
      p.points_colored(x, y, cols, 5.0).points(x, y, g::RGB{0, 0, 0, 0.2}, 2.0);
      return p;
    });
  }
  plot_scene("plot_type_p", [&] { return g::RPlot::plot(seq(1, 5, 5), {2, 4, 3, 5, 1}, "p", "pts"); });
  plot_scene("plot_type_l", [&] { return g::RPlot::plot(seq(1, 5, 5), {2, 4, 3, 5, 1}, "l", "line", {0, 0, 0}); });
  plot_scene("plot_type_b", [&] { return g::RPlot::plot(seq(1, 5, 5), {2, 4, 3, 5, 1}, "b"); });
  plot_scene("plot_type_bad", [&] { return g::RPlot::plot(seq(1, 5, 5), {2, 4, 3, 5, 1}, "zz"); });
  {
    auto d = rng.normals(400, 10, 3);
    plot_scene("hist", [=] { return g::RPlot::hist(d, 17, "hist", {96, 165, 250, 0.8}); });
    plot_scene("hist_one_bin", [=] { return g::RPlot::hist(d, 1); });
    plot_scene("hist_empty", [=] { return g::RPlot::hist({}, 10); });
    plot_scene("qqnorm_qqline", [=] {
      auto p = g::RPlot::qqnorm(d, "sample");
      p.qqline(d);
      return p;
    });
  }
  plot_scene("barplot", [&] {
    return g::RPlot::barplot({3, 7, -2, 5}, {"alpha", "beta", "γ", "<delta>"}, "bars", {22, 163, 74});
  });
  {
    std::vector<std::vector<double>> groups{rng.normals(30, 0, 1), rng.normals(40, 2, 0.5), rng.normals(25, -1, 2)};
    groups[2].push_back(9.0);
    plot_scene("boxplot", [=] { return g::RPlot::boxplot(groups, {"a", "b", "c"}); });
    plot_scene("boxplot_colors",
               [=] { return g::RPlot::boxplot(groups, {"a", "b", "c"}, {{255, 0, 0}, {0, 255, 0, 0.5}, {0, 0, 255}}); });
    plot_scene("boxplot_df", [=] {
      DataFrame df;
      std::vector<double>      v;
      std::vector<std::string> gname;
      for (std::size_t gi = 0; gi < groups.size(); ++gi)
        for (double x : groups[gi]) {
          v.push_back(x);
          gname.push_back(std::string(1, static_cast<char>('a' + gi)));
        }
      df.add_column("v", v);
      df.add_column("g", gname);
      return g::RPlot::boxplot(df, "v", "g");
    });
  }
  plot_scene("pie", [&] { return g::RPlot::pie({1, 2, 3, 4.5}, {"one", "two", "three", "four"}); });
  plot_scene("pie_colors", [&] { return g::RPlot::pie({5, 1}, {}, {{10, 20, 30}, {200, 100, 0, 0.5}}); });
  plot_scene("curve", [&] {
    Sine f;
    return g::RPlot::curve(f, 0.0, 20.0, 201, "damped", {220, 38, 38});
  });
  {
    auto x = seq(1, 8, 8), y = rng.uniforms(8, 1, 10);
    plot_scene("bars_box", [=] {
      auto p = base_plot("bars and box");
      p.bars(x, y, "bars", {22, 163, 74, 0.6}, 0.5).box(10, 1, 3, 4, 6, 9, {0.2, 11.5}, {96, 165, 250}, 0.8);
      return p;
    });
  }
  plot_scene("ablines", [&] {
    auto p = base_plot("ablines");
    p.points({0, 1, 2, 3}, {0, 1, 4, 9})
        .abline(0.5, 2.0, {255, 0, 0})
        .abline_h(4.0, {0, 0, 255, 0.5}, 2.0)
        .abline_v(1.5)
        .abline_h(100.0);
    return p;
  });
  plot_scene("legend_text_polygon", [&] {
    auto p = base_plot("legend, text, polygon");
    p.polygon({0, 1, 1.5, 0.5}, {0, 0, 1, 1.4}, {37, 99, 235, 0.4})
        .polygon({2, 3, 2.5}, {0, 0, 1}, {200, 0, 0}, false)
        .text(0.5, 0.5, "left <&>", {0, 0, 0}, 12.0, 0.0)
        .text(2.5, 0.5, "centre ü€", {0, 0, 0}, 18.0, 0.5)
        .text(3.0, 1.2, "right", {90, 0, 0}, 10.0, 1.0)
        .text(1.0, 1.0, "")
        .legend({"blue", "red", ""}, {{37, 99, 235}, {200, 0, 0}, {0, 0, 0, 0.5}});
    return p;
  });
  {
    auto xs = seq(0, 1, 12), ys = seq(0, 2, 9);
    std::vector<std::vector<double>> z(xs.size(), std::vector<double>(ys.size()));  // one row per x
    for (std::size_t i = 0; i < ys.size(); ++i)
      for (std::size_t j = 0; j < xs.size(); ++j) z[j][i] = std::sin(3 * xs[j]) * std::cos(2 * ys[i]);
    z[3][4] = nan;
    plot_scene("image_default", [=] {
      auto p = base_plot("image");
      p.image(xs, ys, z);
      return p;
    });
    plot_scene("image_palette", [=] {
      auto p = base_plot("image terrain");
      p.image(xs, ys, z, g::terrain_colors(7), -0.5, 0.5);
      return p;
    });
  }
  plot_scene("segments", [&] {
    auto p = base_plot("segments");
    p.segments({0, 1, 2}, {0, 1, 0}, {1, 2, 3}, {1, 0, 1}, {0, 0, 0, 0.7}, 2.5);
    return p;
  });
  plot_scene("palettes", [&] {
    auto p = base_plot("palettes");
    const std::vector<std::vector<g::RGB>> pals{g::terrain_colors(9), g::diverging_colors(9), g::viridis_colors(9),
                                                g::value_colors({0, 1, 2, nan, 4, -1}, g::viridis_colors(5), 0, 4)};
    for (std::size_t k = 0; k < pals.size(); ++k)
      p.points_colored(seq(0, 1, pals[k].size()), std::vector<double>(pals[k].size(), static_cast<double>(k)), pals[k],
                       6.0);
    return p;
  });

  // ---- Settings ----------------------------------------------------------------------------
  {
    auto x = rng.normals(40), y = rng.normals(40);
    plot_scene("settings_all", [=] {
      auto p = base_plot("settings");
      p.points(x, y, "pts")
          .size(640, 480)
          .background({250, 250, 240})
          .axis_color("#333333")
          .grid_color({200, 200, 200, 0.5})
          .show_grid(true)
          .x_limits(-2, 2)
          .y_limits(-3, 3)
          .margins(80, 30, 50, 70)
          .tick_font_size(10)
          .pretty_ticks(true);
      return p;
    });
    plot_scene("settings_custom_ticks", [=] {
      auto p = base_plot("ticks");
      p.points(x, y).x_ticks({-1, 0, 1}, {"minus", "zero", "plus <1>"}).y_tick_labels({"a", "b", "c", "d"});
      return p;
    });
    plot_scene("settings_ticks_positions", [=] {
      auto p = base_plot("tick positions");
      p.points(x, y).y_ticks({-2, -1, 0, 1, 2}, {"-2", "-1", "0", "1", "2"}).x_tick_labels({"left", "right"});
      return p;
    });
    plot_scene("settings_aspect_hide", [=] {
      auto p = base_plot("aspect & hidden axes");
      p.points(x, y).aspect(1.0).hide_axes(true).show_grid(false);
      return p;
    });
    plot_scene("settings_set_col_xlab", [=] {
      auto p = g::RPlot::create();
      p.lines(x, y).set_col("cyan").set_title("t").set_subtitle("s").set_xlab("xx").set_ylab("yy").xlab("x2");
      return p;
    });
    plot_scene("settings_invalid_limits", [=] {
      auto p = base_plot("bad");
      p.points(x, y).x_limits(2, 1);
      return p;
    });
    plot_scene("settings_invalid_aspect", [=] {
      auto p = base_plot("bad");
      p.points(x, y).aspect(-1);
      return p;
    });
    plot_scene("marker_on_line_throws", [=] {
      auto p = base_plot("bad");
      p.lines(x, y).marker(g::MarkerShape::Square);
      return p;
    });
    for (double dpi : {72.0, 150.0, 300.0}) {
      plot_scene("dpi_" + std::to_string(static_cast<int>(dpi)), [=] {
        auto p = base_plot("dpi");
        p.points(x, y, "pts").lines(x, y).text(0, 0, "dpi text").size(320, 240).dpi(dpi);
        return p;
      });
    }
    plot_scene("bad_color", [=] { return base_plot("x").points(x, y, "p", g::RGB("not-a-colour")); });
  }
  plot_scene("empty_plot", [&] { return base_plot("empty"); });
  plot_scene("extreme_values", [&] {
    auto p = base_plot("extremes");
    p.points({1e-300, 1e300, -1e300, 0.0, -0.0}, {1, 2, 3, 4, 5}).lines({nan, 1, 2, inf, 3}, {1, nan, 2, 3, -inf});
    return p;
  });
  plot_scene("tiny_range", [&] {
    auto p = base_plot("tiny");
    p.points({1.0, 1.0 + 1e-12, 1.0 + 2e-12}, {5, 5, 5});
    return p;
  });
  plot_scene("mismatched_xy", [&] { return base_plot("bad").points({1, 2, 3}, {1, 2}); });
  {
    auto x = seq(0, 100, 1000);
    auto y = rng.normals(1000);
    plot_scene("scatter_line_1e3", [=] {
      auto p = base_plot("n=1000");
      p.points(x, y, "pts", {37, 99, 235, 0.4}, 2.0).lines(x, y, "line", {220, 38, 38, 0.6}, 1.0);
      return p;
    });
  }

  // ---- chart_layers.cpp verbs --------------------------------------------------------------
  {
    auto x = seq(1, 10, 10), y = rng.uniforms(10, 1, 5), lo = y, hi = y;
    for (std::size_t i = 0; i < y.size(); ++i) {
      lo[i] -= 0.5 + 0.1 * i;
      hi[i] += 0.3 + 0.05 * i;
    }
    auto sample = rng.normals(150, 3, 1);
    std::vector<std::vector<double>> groups{rng.uniforms(10, 0, 3), rng.uniforms(10, 0, 2), rng.uniforms(10, 0, 1)};
    plot_scene("cl_steps_stems_lollipop", [=] {
      auto p = base_plot("steps/stems/lollipop");
      p.steps(x, y, "steps").stems(x, lo, 0.5).lollipop(x, hi, 1.0, {200, 0, 0}, 5.0);
      return p;
    });
    plot_scene("cl_area_ribbon_errorbars", [=] {
      auto p = base_plot("area/ribbon/error bars");
      p.area(x, y).ribbon(x, lo, hi).error_bars(x, lo, hi, 0.2, {0, 0, 0}, 1.0);
      return p;
    });
    plot_scene("cl_rectangles_hbars", [=] {
      auto p = base_plot("rectangles/hbars");
      p.rectangles({0, 2}, {0, 1}, {1, 3}, {2, 4}, "rects").horizontal_bars({5, 6, 7}, {1, -2, 3}, "h", {9, 9, 9}, 0.5);
      return p;
    });
    plot_scene("cl_grouped_bars", [=] { return base_plot("grouped").grouped_bars(x, groups, {"a", "b", "c"}); });
    plot_scene("cl_stacked_bars",
               [=] { return base_plot("stacked").stacked_bars(x, groups, {"a", "b", "c"}, {{1, 2, 3}, {100, 100, 100}, {200, 50, 0}}); });
    plot_scene("cl_waterfall", [=] { return base_plot("waterfall").waterfall(seq(1, 5, 5), {3, -1, 2, -4, 1}); });
    plot_scene("cl_ecdf_rug_density", [=] {
      auto p = base_plot("ecdf/rug/density");
      p.ecdf(sample, "ecdf").rug(sample, 0.0, 0.05).density(sample, "kde", {0, 100, 0});
      return p;
    });
    plot_scene("cl_violin", [=] {
      auto p = base_plot("violins");
      p.violin(1, sample).violin(2, groups[0], 0.5, {200, 0, 0, 0.3});
      return p;
    });
    plot_scene("cl_bubbles_arrows", [=] {
      auto p = base_plot("bubbles/arrows");
      p.bubbles(x, y, seq(0.1, 1, 10), "b").arrows(x, y, seq(0.5, 0.5, 10), seq(-0.3, 0.3, 10), 0.3);
      return p;
    });
    plot_scene("cl_contour", [=] {
      auto xs = seq(-2, 2, 25), ys = seq(-2, 2, 21);
      std::vector<std::vector<double>> z(ys.size(), std::vector<double>(xs.size()));
      for (std::size_t i = 0; i < ys.size(); ++i)
        for (std::size_t j = 0; j < xs.size(); ++j) z[i][j] = xs[j] * xs[j] + ys[i] * ys[i];
      auto p = base_plot("contour");
      p.contour(xs, ys, z, 1.0).contour(xs, ys, z, 2.5, {200, 0, 0}, 1.0);
      return p;
    });
    plot_scene("cl_candles_ohlc", [=] {
      auto p = base_plot("candles/ohlc");
      p.candlesticks(x, lo, hi, lo, y).ohlc(x, y, hi, lo, lo, 0.4);
      return p;
    });
    plot_scene("cl_dumbbell_dotstack", [=] {
      auto p = base_plot("dumbbell/dot stack");
      p.dumbbell({1, 2, 3}, {1, 2, 3}, {2, 1, 4}).dot_stack({1, 1, 1, 2, 2, 3, 3.5, 3.5});
      return p;
    });
    plot_scene("cl_population_pyramid",
               [=] { return base_plot("pyramid").population_pyramid({1, 2, 3}, {10, 20, 15}, {12, 18, 9}, "men", "women"); });
    plot_scene("cl_freqpoly_qqplot", [=] {
      auto p = base_plot("freqpoly/qqplot");
      p.frequency_polygon(sample, 12).qqplot(sample, groups[0]);
      return p;
    });
    plot_scene("cl_bland_altman", [=] { return base_plot("bland-altman").bland_altman(y, hi); });
    plot_scene("cl_acf", [=] { return base_plot("acf").autocorrelation(sample, 12); });
    plot_scene("cl_pacf", [=] { return base_plot("pacf").autocorrelation(sample, 12, true); });
    plot_scene("cl_forest", [=] { return base_plot("forest").forest({1, 2, 3}, {0.5, 1.2, -0.3}, {0.1, 0.8, -0.9}, {0.9, 1.6, 0.2}); });
    plot_scene("cl_pareto", [=] { return base_plot("pareto").pareto({5, 20, 3, 12}, {"a", "b", "c", "d"}); });
    plot_scene("cl_stacked_area", [=] { return base_plot("stacked area").stacked_area(x, groups); });
    plot_scene("cl_parallel_coordinates",
               [=] { return base_plot("parallel").parallel_coordinates({{0.1, 0.5, 0.9}, {0.9, 0.2, 0.4}, {0.5, 0.5, 0.5}}, {"u", "v", "w"}); });
    plot_scene("cl_ternary", [=] { return base_plot("ternary").ternary({{0.2, 0.3, 0.5}, {0.6, 0.2, 0.2}}, {"A", "B", "C"}); });
    plot_scene("cl_wireframe", [=] {
      auto xs = seq(-1, 1, 6), ys = seq(-1, 1, 5);
      std::vector<std::vector<double>> z(ys.size(), std::vector<double>(xs.size()));
      for (std::size_t i = 0; i < ys.size(); ++i)
        for (std::size_t j = 0; j < xs.size(); ++j) z[i][j] = xs[j] * ys[i];
      return base_plot("wireframe").wireframe(xs, ys, z);
    });
    plot_scene("cl_treemap", [=] { return base_plot("treemap").treemap({6, 3, 2, 1, 1}, {"a", "b", "c", "d", "e"}); });
    plot_scene("cl_arc_diagram", [=] { return base_plot("arcs").arc_diagram({1, 2, 3, 4}, {0, 1, 0}, {1, 3, 3}); });
    plot_scene("cl_choropleth", [=] {
      return base_plot("choropleth")
          .choropleth({{0, 1, 1, 0}, {1, 2, 2, 1}}, {{0, 0, 1, 1}, {0, 0, 1, 1}}, {0.2, 0.8}, g::viridis_colors(5));
    });
    plot_scene("cl_radar", [=] { return base_plot("radar").radar({0.6, 0.8, 0.4, 1.0, 0.2}, {"a", "b", "c", "d", "e"}); });
    plot_scene("cl_bad_ribbon", [=] { return base_plot("bad").ribbon(x, lo, {1, 2}); });
  }

  // ---- heatmap.hpp ---------------------------------------------------------------------------
  {
    std::vector<std::vector<double>> m(5, std::vector<double>(7));
    for (std::size_t i = 0; i < 5; ++i)
      for (std::size_t j = 0; j < 7; ++j) m[i][j] = std::sin(0.7 * static_cast<double>(i) + 0.3 * static_cast<double>(j));
    m[2][2] = nan;
    plot_scene("heatmap_default", [=] { return g::heatmap(m); });
    plot_scene("heatmap_options", [=] {
      g::HeatmapOptions o;
      o.row_labels = {"r1", "r2", "r3", "r4", "r5"};
      o.col_labels = {"a", "b", "c", "d", "e", "f", "g"};
      o.diverging = true;
      o.show_values = true;
      o.digits = 1;
      o.color_bar_label = "value <x>";
      return g::heatmap(m, o);
    });
    plot_scene("heatmap_scale", [=] {
      g::HeatmapOptions o;
      o.scale = g::ColorScale::sequential(-1, 1, g::viridis_colors(6));
      o.color_bar = false;
      o.cell_border = {0, 0, 0, 0};
      auto p = g::RPlot::create();
      g::add_heatmap(p, m, o);
      return p;
    });
    plot_scene("color_bar", [=] {
      auto p = base_plot("colour bar");
      p.points({0, 1, 2}, {0, 1, 2});
      g::ColorBarOptions o;
      o.label = "z";
      o.ticks = {-1, 0, 1};
      g::add_color_bar(p, g::ColorScale::diverging(-1, 1, 0.0), o);
      return p;
    });
    plot_scene("filled_contours", [=] {
      auto xs = seq(-2, 2, 30), ys = seq(-2, 2, 30);
      std::vector<std::vector<double>> z(ys.size(), std::vector<double>(xs.size()));
      for (std::size_t i = 0; i < ys.size(); ++i)
        for (std::size_t j = 0; j < xs.size(); ++j) z[i][j] = std::exp(-(xs[j] * xs[j] + ys[i] * ys[i]));
      g::FilledContourOptions o;
      o.color_bar = true;
      o.color_bar_label = "density";
      auto p = base_plot("filled contours");
      g::add_filled_contours(p, xs, ys, z, o);
      return p;
    });
  }

  // ---- RLayout and Figure --------------------------------------------------------------------
  {
    auto x = seq(0, 6, 40);
    std::vector<double> s(x.size()), c(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
      s[i] = std::sin(x[i]);
      c[i] = std::cos(x[i]);
    }
    auto pa = base_plot("sin");
    pa.lines(x, s, "sin");
    auto pb = base_plot("cos");
    pb.points(x, c, "cos").abline_h(0.0);
    auto pc = g::RPlot::hist(rng.normals(100), 12);
    layout_scene("layout_2x2", [=] {
      auto l = g::RLayout::create(2, 2);
      l.title("Grid <title>").add(pa).add(pb).add(pc);
      return l;
    });
    layout_scene("layout_1x3_fit", [=] {
      auto l = g::RLayout::create(1, 3);
      l.add(pa).add(pb).add(pc).size(1200, 400).fit_panels();
      return l;
    });
    layout_scene("layout_dpi150", [=] {
      auto l = g::RLayout::create(2, 1);
      l.add(pa).add(pb).dpi(150);
      return l;
    });
    layout_scene("layout_overflow", [=] {
      auto l = g::RLayout::create(1, 1);
      l.add(pa).add(pb);
      return l;
    });
    figure_scene("figure_plot", [=] {
      g::Figure f(pa);
      f.title("figure title").size(500, 400);
      return f;
    });
    figure_scene("figure_layout", [=] {
      auto l = g::RLayout::create(1, 2);
      l.add(pa).add(pb);
      g::Figure f(l);
      f.title("figure grid");
      return f;
    });
  }

  // ---- GGPlot ---------------------------------------------------------------------------------
  {
    const DataFrame df = iris_like(rng);
    svg_scene("gg_point_smooth", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "grp", "", ""});
      p.geom_point().geom_smooth().labs("gg points", "x", "y");
      return p.to_svg();
    });
    svg_scene("gg_line_theme_bw", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "", "", ""});
      p.geom_line().theme_bw();
      return p.to_svg();
    });
    svg_scene("gg_hist_minimal", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "", "", "", ""});
      p.geom_histogram(12).theme_minimal();
      return p.to_svg();
    });
    svg_scene("gg_box_classic", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"grp", "y", "", "", ""});
      p.geom_boxplot().theme_classic();
      return p.to_svg();
    });
    svg_scene("gg_bar_col", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"grp", "", "", "", ""});
      p.geom_bar();
      return p.to_svg();
    });
    svg_scene("gg_area_ribbon_density", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "", "", ""});
      p.geom_ribbon("lo", "hi").geom_area().scale_color_manual({{1, 2, 3}, {200, 0, 0}});
      return p.to_svg();
    });
    svg_scene("gg_density", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "", "grp", "", ""});
      p.geom_density();
      return p.to_svg();
    });
    svg_scene("gg_facet", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "grp", "", ""});
      p.geom_point().facet_wrap("facet", 2).labs("faceted");
      return p.to_svg();
    });
    figure_scene("figure_ggplot", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "grp", "", ""});
      p.geom_point().geom_line();
      return g::Figure(p);
    });
    figure_scene("figure_ggplot_facet", [=] {
      auto p = g::GGPlot::create(df, g::Aes{"x", "y", "", "", ""});
      p.geom_point().facet_wrap("grp");
      return g::Figure(p);
    });
  }

  // ---- Diagram --------------------------------------------------------------------------------
  svg_scene("diagram_nodes_edges", [&] {
    g::Diagram d;
    g::DiagramNodeStyle round;
    round.circle = true;
    round.fill = {255, 237, 213};
    d.node("a", {0, 0}, "Start <&>")
        .node("b", {4, 0}, "A longer label that wraps over more than one line", {})
        .node("c", {2, 3}, "ç∑", round)
        .edge("a", "b", "edge")
        .link("b", "c", "link", {{200, 0, 0}, 1.5, false, true})
        .edge("c", "a", "", {{0, 0, 0}, 2.0, true, false});
    return d.to_svg();
  });
  svg_scene("diagram_shapes", [&] {
    g::Diagram d(48, 800);
    d.text({0, 0}, "Title text", 24)
        .label({3, 0}, "label", 12, {100, 0, 0})
        .path({{0, 1}, {1, 2}, {2, 1.5}, {3, 2.5}}, {{0, 0, 255}, 3.0, true, false})
        .polygon({{0, 3}, {1, 3}, {0.5, 4}}, {0, 200, 0, 0.5})
        .ellipse({3, 3.5}, 1.0, 0.5, {255, 255, 0, 0.7}, {{0, 0, 0}, 1.0, false, true})
        .raster({4, 1}, 0.25, 0.25, 4, g::viridis_colors(12));
    return d.to_svg();
  });
  svg_scene("diagram_rooted_tree",
            [&] { return g::Diagram::rooted_tree({static_cast<std::size_t>(-1), 0, 0, 1, 1, 2}, {"root", "a", "b", "a1", "a2", "b1"}, "tree").to_svg(); });
  svg_scene("diagram_bad_edge", [&] {
    g::Diagram d;
    d.node("a", {0, 0}, "a").edge("a", "missing");
    return d.to_svg();
  });
  svg_scene("diagram_measure", [&] {
    return hexd(g::Diagram::measure_text("Hello, world", 18)) + " " + hexd(g::Diagram::measure_text("ü∑<&>", 11)) +
           "\n";
  });

  // ---- File saving dispatch -------------------------------------------------------------------
  {
    auto p = base_plot("saved");
    p.points({1, 2, 3}, {3, 1, 2});
    const std::string base = prefix("save");
    std::ostringstream dump;
    for (const char* ext : {".svg", ".png", ".pdf", "", ".SVG", ".txt"}) {
      const auto path = out_dir / (base + "file" + ext + (std::string(ext).empty() ? "noext" : ""));
      try {
        p.save(path.string());
        dump << "save " << ext << " ok\n";
      } catch (const std::exception& e) {
        dump << "save " << ext << " threw " << describe(e) << '\n';
      }
    }
    try {
      p.save_svg((out_dir / "no_such_dir" / "x.svg").string());
    } catch (const std::exception& e) {
      dump << "save_svg bad dir threw " << describe(e) << '\n';
    }
    write_file(base + ".dump", dump.str());
  }
}

} // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s <out-dir> [--locale <name>]\n", argv[0]);
    return 2;
  }
  out_dir = argv[1];
  if (argc >= 4 && std::string(argv[2]) == "--locale") {
    if (std::setlocale(LC_ALL, argv[3]) == nullptr) {
      std::fprintf(stderr, "locale %s unavailable\n", argv[3]);
      return 3;
    }
  }
  std::filesystem::create_directories(out_dir);
  run_corpus();
  std::printf("%d scenes written to %s\n", scene_counter, out_dir.string().c_str());
  return 0;
}
