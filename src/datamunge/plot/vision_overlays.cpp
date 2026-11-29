/// @file vision_overlays.cpp
/// @brief Detection and segmentation overlays.

#include <datamunge/plot/vision_overlays.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

double box_iou(const DetectionBox& a, const DetectionBox& b) {
  const double iw = std::max(0.0, std::min(a.x1, b.x1) - std::max(a.x0, b.x0)), ih = std::max(0.0, std::min(a.y1, b.y1) - std::max(a.y0, b.y0));
  const double inter = iw * ih, ua = std::max(0.0, a.x1 - a.x0) * std::max(0.0, a.y1 - a.y0), ub = std::max(0.0, b.x1 - b.x0) * std::max(0.0, b.y1 - b.y0);
  const double uni = ua + ub - inter;
  return uni > 0 ? inter / uni : 0.0;
}

DetectionMatch match_detections(const std::vector<DetectionBox>& pred, const std::vector<DetectionBox>& truth, double iou_t, double score_t) {
  DetectionMatch m;
  m.prediction_truth.assign(pred.size(), -2);
  m.truth_found.assign(truth.size(), false);
  std::vector<std::size_t> order(pred.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return pred[a].score > pred[b].score; });
  for (auto i : order) {
    if (pred[i].score < score_t) continue;
    long best = -1;
    double best_iou = iou_t;
    for (std::size_t t = 0; t < truth.size(); ++t) {
      if (m.truth_found[t] || truth[t].image != pred[i].image || truth[t].label != pred[i].label) continue;
      const double v = box_iou(pred[i], truth[t]);
      if (v >= best_iou) best_iou = v, best = static_cast<long>(t);
    }
    m.prediction_truth[i] = best;
    if (best >= 0) m.truth_found[static_cast<std::size_t>(best)] = true, ++m.true_positives;
    else ++m.false_positives;
  }
  m.missed = static_cast<std::size_t>(std::count(m.truth_found.begin(), m.truth_found.end(), false));
  return m;
}

namespace {
int byte(double v, double lo, double hi) {
  // 32 levels keep the SVG small.
  return static_cast<int>(std::lround(255.0 * std::round(31.0 * std::clamp((v - lo) / (hi - lo), 0.0, 1.0)) / 31.0));
}
RGB pixel(const SheetImage& im, std::size_t r, std::size_t c, double lo, double hi) {
  const double* v = &im.values[(r * im.width + c) * im.channels];
  return im.channels == 3 ? RGB{byte(v[0], lo, hi), byte(v[1], lo, hi), byte(v[2], lo, hi)} : RGB{byte(v[0], lo, hi), byte(v[0], lo, hi), byte(v[0], lo, hi)};
}
RGB blend(RGB a, RGB b, double t) {
  return RGB{static_cast<int>(std::lround(a.r + t * (b.r - a.r))), static_cast<int>(std::lround(a.g + t * (b.g - a.g))),
             static_cast<int>(std::lround(a.b + t * (b.b - a.b)))};
}
void check_image(const SheetImage& im) {
  if (im.height == 0 || im.width == 0 || (im.channels != 1 && im.channels != 3) || im.values.size() != im.height * im.width * im.channels)
    throw std::invalid_argument("vision overlays: images must be height × width × channels (1 or 3)");
}
void frame(Diagram& d, double left, double top, double w, double h) {
  d.path({{left, top}, {left + w, top}, {left + w, top - h}, {left, top - h}, {left, top}}, DiagramStroke{RGB{148, 163, 184}, 0.6});
}
} // namespace

Diagram plot_detections(const std::vector<SheetImage>& images, const std::vector<DetectionBox>& pred, const std::vector<DetectionBox>& truth,
                        const DetectionOverlayOptions& o) {
  if (images.empty() || o.columns == 0 || !(o.tile > 0) || !(o.high > o.low)) throw std::invalid_argument("plot_detections: need images, columns, tile > 0, high > low");
  for (const auto& im : images) check_image(im);
  for (const auto* set : {&pred, &truth})
    for (const auto& b : *set)
      if (b.image >= images.size()) throw std::invalid_argument("plot_detections: a box refers to a missing image");
  const auto m = match_detections(pred, truth, o.iou_threshold, o.score_threshold);
  const auto name = [&](int c) { return c >= 0 && static_cast<std::size_t>(c) < o.class_names.size() ? o.class_names[static_cast<std::size_t>(c)] : std::to_string(c); };
  const double T = o.tile, gap = 0.3, cap = 0.45;
  const std::size_t cols = std::min(o.columns, images.size());
  Diagram d(64, 1500);
  const double width = static_cast<double>(cols) * (T + gap);
  if (!o.title.empty()) d.label({width / 2, 0.5}, o.title, 20);
  const std::size_t shown = m.true_positives + m.false_positives;
  const auto pct = [](std::size_t a, std::size_t b) { return b ? format_value(100.0 * double(a) / double(b), 1) + "%" : std::string("n/a"); };
  d.label({width / 2, 0.0},
          std::format("score ≥ {}, IoU ≥ {}: precision {}, recall {} ({} matched, {} false, {} missed)", format_value(o.score_threshold, 3),
                      format_value(o.iou_threshold, 3), pct(m.true_positives, shown), pct(m.true_positives, truth.size()), m.true_positives,
                      m.false_positives, m.missed),
          12, RGB{100, 116, 139});
  const RGB found{22, 163, 74}, miss{217, 119, 6}, tp{37, 99, 235}, fp{220, 38, 38};
  for (std::size_t q = 0; q < images.size(); ++q) {
    const auto& im = images[q];
    const double left = static_cast<double>(q % cols) * (T + gap), top = -0.45 - static_cast<double>(q / cols) * (T + gap + cap);
    const double sx = T / double(im.width), sy = T / double(im.height);
    std::vector<RGB> cells;
    for (std::size_t r = 0; r < im.height; ++r)
      for (std::size_t c = 0; c < im.width; ++c) cells.push_back(pixel(im, r, c, o.low, o.high));
    d.raster({left, top}, sx, sy, im.width, std::move(cells));
    frame(d, left, top, T, T);
    const auto rect = [&](const DetectionBox& b) {
      const double x0 = left + std::clamp(b.x0, 0.0, double(im.width)) * sx, x1 = left + std::clamp(b.x1, 0.0, double(im.width)) * sx;
      const double y0 = top - std::clamp(b.y0, 0.0, double(im.height)) * sy, y1 = top - std::clamp(b.y1, 0.0, double(im.height)) * sy;
      return std::vector<DiagramPoint>{{x0, y0}, {x1, y0}, {x1, y1}, {x0, y1}, {x0, y0}};
    };
    std::size_t ntp = 0, nfp = 0, nmiss = 0;
    for (std::size_t t = 0; t < truth.size(); ++t)
      if (truth[t].image == q) {
        d.path(rect(truth[t]), DiagramStroke{m.truth_found[t] ? found : miss, m.truth_found[t] ? 1.6 : 2.4, false, true});
        nmiss += !m.truth_found[t];
      }
    for (std::size_t i = 0; i < pred.size(); ++i)
      if (pred[i].image == q && m.prediction_truth[i] != -2) {
        const bool ok = m.prediction_truth[i] >= 0;
        (ok ? ntp : nfp) += 1;
        const auto pts = rect(pred[i]);
        d.path(pts, DiagramStroke{ok ? tp : fp, 1.6});
        d.label({pts[0].x + 0.32, pts[0].y + 0.1}, std::format("{} {}", name(pred[i].label), format_value(pred[i].score, 2)), 8, ok ? tp : fp);
      }
    d.label({left + T / 2, top - T - 0.25}, std::format("{} matched, {} false, {} missed", ntp, nfp, nmiss), 10, RGB{71, 85, 105});
  }
  return d;
}

std::vector<double> class_iou(const std::vector<int>& truth, const std::vector<int>& pred, std::size_t classes) {
  if (truth.size() != pred.size() || truth.empty() || classes == 0) throw std::invalid_argument("class_iou: need equal nonempty masks");
  std::vector<double> inter(classes, 0), uni(classes, 0);
  for (std::size_t i = 0; i < truth.size(); ++i) {
    if (truth[i] < 0 || pred[i] < 0 || static_cast<std::size_t>(truth[i]) >= classes || static_cast<std::size_t>(pred[i]) >= classes)
      throw std::invalid_argument("class_iou: class index out of range");
    const auto t = static_cast<std::size_t>(truth[i]), p = static_cast<std::size_t>(pred[i]);
    if (t == p) inter[t] += 1, uni[t] += 1;
    else uni[t] += 1, uni[p] += 1;
  }
  std::vector<double> out(classes);
  for (std::size_t c = 0; c < classes; ++c) out[c] = uni[c] > 0 ? inter[c] / uni[c] : std::numeric_limits<double>::quiet_NaN();
  return out;
}

RPlot plot_class_iou(const std::vector<double>& iou, const std::vector<std::string>& names, const std::string& title) {
  if (iou.size() != names.size() || iou.empty()) throw std::invalid_argument("plot_class_iou: one name per class");
  std::vector<double> x, y;
  double sum = 0, low = 2;
  std::size_t present = 0, lowest = 0;
  for (std::size_t c = 0; c < iou.size(); ++c) {
    if (std::isnan(iou[c])) continue;
    x.push_back(double(c)), y.push_back(iou[c]), sum += iou[c], ++present;
    if (iou[c] < low) low = iou[c], lowest = c;
  }
  if (!present) throw std::invalid_argument("plot_class_iou: no class is present");
  const double mean = sum / double(present);
  std::vector<double> ticks(names.size());
  std::iota(ticks.begin(), ticks.end(), 0.0);
  auto p = RPlot::create();
  p.bars(x, y, "IoU", RGBA{37, 99, 235}, 0.7)
      .lines({-0.5, double(names.size()) - 0.5}, {mean, mean}, std::format("mean {}", format_value(mean, 3)), RGBA{220, 38, 38}, 1.6)
      .x_ticks(ticks, names).x_limits(-0.6, double(names.size()) - 0.4).y_limits(0, 1.25)
      .title(title)
      .subtitle(std::format("mean IoU {} over {} classes; lowest {} {}", format_value(mean, 3), present, names[lowest], format_value(low, 3)))
      .x_label("class").y_label("intersection over union");
  return p;
}

Diagram plot_segmentation_overlays(const std::vector<SheetImage>& images, const std::vector<std::vector<int>>& truth,
                                   const std::vector<std::vector<int>>& pred, const SegmentationOverlayOptions& o) {
  if (images.empty() || images.size() != truth.size() || images.size() != pred.size()) throw std::invalid_argument("plot_segmentation_overlays: one truth and prediction mask per image");
  if (o.class_names.empty() || !(o.high > o.low)) throw std::invalid_argument("plot_segmentation_overlays: need class names and high > low");
  const std::vector<RGB> palette{{148, 163, 184}, {239, 68, 68}, {34, 197, 94}, {59, 130, 246}, {234, 179, 8}, {168, 85, 247}, {20, 184, 166}, {249, 115, 22}};
  const auto colour = [&](std::size_t c) { return c < o.colours.size() ? o.colours[c] : palette[c % palette.size()]; };
  const double T = o.tile, gap = 0.2, cap = 0.4, x0 = 0;
  Diagram d(64, 1300);
  const double width = 4 * (T + gap);
  if (!o.title.empty()) d.label({width / 2, 0.55}, o.title, 20);
  const char* heads[] = {"image", "truth", "prediction", "errors (red)"};
  for (int k = 0; k < 4; ++k) d.label({x0 + k * (T + gap) + T / 2, 0.05}, heads[k], 13);
  double top = -0.2;
  for (std::size_t i = 0; i < images.size(); ++i) {
    const auto& im = images[i];
    check_image(im);
    const std::size_t P = im.height * im.width;
    if (truth[i].size() != P || pred[i].size() != P) throw std::invalid_argument("plot_segmentation_overlays: masks must be height × width");
    for (std::size_t k = 0; k < P; ++k)
      if (truth[i][k] < 0 || pred[i][k] < 0 || static_cast<std::size_t>(std::max(truth[i][k], pred[i][k])) >= o.class_names.size())
        throw std::invalid_argument("plot_segmentation_overlays: class index without a name");
    std::size_t right = 0;
    for (std::size_t k = 0; k < P; ++k) right += truth[i][k] == pred[i][k];
    // Pool for drawing: pixels averaged, each mask cell takes its block's most common class, and a
    // cell is drawn as an error when most of its block is wrong.
    const auto pooled = pool_image(im, std::max<std::size_t>(o.max_side, 1));
    const std::size_t f = (im.height + pooled.height - 1) / pooled.height;
    const auto majority = [&](const std::vector<int>& mask, std::size_t r, std::size_t c) {
      std::vector<std::size_t> count(o.class_names.size(), 0);
      for (std::size_t a = r * f; a < std::min(im.height, (r + 1) * f); ++a)
        for (std::size_t b = c * f; b < std::min(im.width, (c + 1) * f); ++b) ++count[std::size_t(mask[a * im.width + b])];
      return static_cast<int>(std::max_element(count.begin(), count.end()) - count.begin());
    };
    const auto mostly_wrong = [&](std::size_t r, std::size_t c) {
      std::size_t bad = 0, all = 0;
      for (std::size_t a = r * f; a < std::min(im.height, (r + 1) * f); ++a)
        for (std::size_t b = c * f; b < std::min(im.width, (c + 1) * f); ++b) bad += truth[i][a * im.width + b] != pred[i][a * im.width + b], ++all;
      return 2 * bad > all;
    };
    std::vector<RGB> base, t, p, e;
    for (std::size_t r = 0; r < pooled.height; ++r)
      for (std::size_t c = 0; c < pooled.width; ++c) {
        const RGB px = pixel(pooled, r, c, o.low, o.high);
        const int tc = f > 1 ? majority(truth[i], r, c) : truth[i][r * im.width + c], pc = f > 1 ? majority(pred[i], r, c) : pred[i][r * im.width + c];
        base.push_back(px);
        t.push_back(tc ? blend(px, colour(std::size_t(tc)), o.opacity) : px);
        p.push_back(pc ? blend(px, colour(std::size_t(pc)), o.opacity) : px);
        const bool bad = f > 1 ? mostly_wrong(r, c) : tc != pc;
        e.push_back(bad ? RGB{220, 38, 38} : blend(px, RGB{255, 255, 255}, 0.7));
      }
    const double sx = T / double(pooled.width), sy = T / double(pooled.height);
    std::vector<std::vector<RGB>> tiles{std::move(base), std::move(t), std::move(p), std::move(e)};
    for (int k = 0; k < 4; ++k) {
      const double left = x0 + k * (T + gap);
      d.raster({left, top}, sx, sy, pooled.width, std::move(tiles[static_cast<std::size_t>(k)]));
      frame(d, left, top, T, T);
    }
    d.label({x0 + 2 * (T + gap) + T / 2, top - T - 0.2}, std::format("pixels right {}%", format_value(100.0 * double(right) / double(P), 1)), 10,
            RGB{71, 85, 105});
    top -= T + gap + cap;
  }
  // Legend row of class colours (class 0 is left uncoloured).
  for (std::size_t c = 1; c < o.class_names.size(); ++c) {
    const double cx = x0 + (double(c) - 0.5) * width / double(o.class_names.size());
    d.polygon({{cx - 0.5, top + 0.1}, {cx - 0.3, top + 0.1}, {cx - 0.3, top - 0.1}, {cx - 0.5, top - 0.1}}, colour(c), DiagramStroke{colour(c), 0.5});
    // Label centred just right of its swatch (measure_text gives pixels; 64 pixels per unit).
    d.label({cx - 0.2 + Diagram::measure_text(o.class_names[c], 11) / 64.0 / 2 + 0.12, top}, o.class_names[c], 11);
  }
  return d;
}

} // namespace datamunge::graphics
