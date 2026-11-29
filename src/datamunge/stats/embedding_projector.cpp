/// @file embedding_projector.cpp
/// @brief Embedding projector.

#include <datamunge/stats/embedding_projector.hpp>

#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

namespace {
void check(const std::vector<std::vector<double>>& X) {
  if (X.empty() || X[0].empty()) throw std::invalid_argument("embedding: need nonempty points");
  for (const auto& p : X) {
    if (p.size() != X[0].size()) throw std::invalid_argument("embedding: points must have equal dimension");
    for (double v : p)
      if (!std::isfinite(v)) throw std::invalid_argument("embedding: values must be finite");
  }
}

double distance(const std::vector<double>& a, const std::vector<double>& b, EmbeddingMetric m) {
  double s = 0, na = 0, nb = 0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    if (m == EmbeddingMetric::Euclidean) s += (a[j] - b[j]) * (a[j] - b[j]);
    else s += a[j] * b[j], na += a[j] * a[j], nb += b[j] * b[j];
  }
  if (m == EmbeddingMetric::Euclidean) return std::sqrt(s);
  return na > 0 && nb > 0 ? 1 - s / std::sqrt(na * nb) : 2.0;
}
} // namespace

std::vector<std::size_t> embedding_neighbours(const std::vector<std::vector<double>>& X, std::size_t i, std::size_t k, EmbeddingMetric m) {
  check(X);
  if (i >= X.size() || k >= X.size()) throw std::invalid_argument("embedding_neighbours: index or k out of range");
  std::vector<std::size_t> idx;
  std::vector<double> d(X.size());
  for (std::size_t j = 0; j < X.size(); ++j)
    if (j != i) idx.push_back(j), d[j] = distance(X[i], X[j], m);
  std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return d[a] < d[b]; });
  idx.resize(k);
  return idx;
}

double neighbour_agreement(const std::vector<std::vector<double>>& X, const std::vector<std::string>& g, std::size_t k, EmbeddingMetric m) {
  if (g.size() != X.size()) throw std::invalid_argument("neighbour_agreement: one group per point");
  if (k == 0) throw std::invalid_argument("neighbour_agreement: k must be positive");
  std::size_t same = 0;
  for (std::size_t i = 0; i < X.size(); ++i)
    for (auto j : embedding_neighbours(X, i, k, m)) same += g[j] == g[i];
  return static_cast<double>(same) / static_cast<double>(X.size() * k);
}

EmbeddingProjection pca_projection(const std::vector<std::vector<double>>& X) {
  check(X);
  const std::size_t N = X.size(), D = X[0].size();
  if (N < 2 || D < 2) throw std::invalid_argument("pca_projection: need at least two points of dimension two");
  std::vector<double> mean(D, 0.0);
  for (const auto& p : X)
    for (std::size_t j = 0; j < D; ++j) mean[j] += p[j] / static_cast<double>(N);
  std::vector<double> C(D * D, 0.0);
  for (const auto& p : X)
    for (std::size_t a = 0; a < D; ++a)
      for (std::size_t b = 0; b < D; ++b) C[a * D + b] += (p[a] - mean[a]) * (p[b] - mean[b]) / static_cast<double>(N - 1);
  double trace = 0;
  for (std::size_t a = 0; a < D; ++a) trace += C[a * D + a];
  EmbeddingProjection out;
  double held = 0;
  for (int c = 0; c < 2; ++c) {
    std::vector<double> v(D);
    for (std::size_t j = 0; j < D; ++j) v[j] = 1.0 + 0.01 * static_cast<double>(j);  // deterministic start
    double lambda = 0;
    for (int it = 0; it < 1000; ++it) {
      std::vector<double> w(D, 0.0);
      for (std::size_t a = 0; a < D; ++a)
        for (std::size_t b = 0; b < D; ++b) w[a] += C[a * D + b] * v[b];
      double norm = 0;
      for (double x : w) norm += x * x;
      norm = std::sqrt(norm);
      if (norm == 0) break;
      double change = 0;
      for (std::size_t j = 0; j < D; ++j) change += std::abs(w[j] / norm - v[j]), v[j] = w[j] / norm;
      lambda = norm;
      if (change < 1e-13) break;
    }
    const auto big = std::max_element(v.begin(), v.end(), [](double a, double b) { return std::abs(a) < std::abs(b); }) - v.begin();
    if (v[static_cast<std::size_t>(big)] < 0)
      for (double& x : v) x = -x;
    held += lambda;
    auto& s = c == 0 ? out.x : out.y;
    for (const auto& p : X) {
      double t = 0;
      for (std::size_t j = 0; j < D; ++j) t += (p[j] - mean[j]) * v[j];
      s.push_back(t);
    }
    for (std::size_t a = 0; a < D; ++a)
      for (std::size_t b = 0; b < D; ++b) C[a * D + b] -= lambda * v[a] * v[b];
  }
  out.explained = trace > 0 ? held / trace : 0.0;
  return out;
}

graphics::RPlot plot_embedding_projector(const std::vector<std::vector<double>>& X, const EmbeddingProjectorOptions& o) {
  check(X);
  const std::size_t N = X.size();
  if (!o.groups.empty() && o.groups.size() != N) throw std::invalid_argument("plot_embedding_projector: one group per point");
  if (!o.names.empty() && o.names.size() != N) throw std::invalid_argument("plot_embedding_projector: one name per point");
  if (o.k == 0 || o.k >= N) throw std::invalid_argument("plot_embedding_projector: k must be in 1..N-1");
  for (auto q : o.queries)
    if (q >= N) throw std::invalid_argument("plot_embedding_projector: query out of range");
  std::vector<double> x = o.x, y = o.y;
  std::string sub;
  if (x.empty() && y.empty()) {
    const auto p = pca_projection(X);
    x = p.x, y = p.y;
    sub = std::format("PCA ({:.1f}% of variance)", 100 * p.explained);
  } else {
    if (x.size() != N || y.size() != N) throw std::invalid_argument("plot_embedding_projector: one coordinate pair per point");
    sub = o.method;
  }
  if (!o.groups.empty()) {
    std::vector<std::vector<double>> view;
    for (std::size_t i = 0; i < N; ++i) view.push_back({x[i], y[i]});
    sub += std::format("; {}-NN same group: {}-D {:.1f}%, 2-D {:.1f}%", o.k, X[0].size(), 100 * neighbour_agreement(X, o.groups, o.k, o.metric),
                       100 * neighbour_agreement(view, o.groups, o.k, EmbeddingMetric::Euclidean));
  }
  auto p = graphics::RPlot::create();
  // Neighbour links first, so points sit on top.
  for (auto q : o.queries) {
    std::vector<double> x0, y0, x1, y1;
    for (auto j : embedding_neighbours(X, q, o.k, o.metric)) x0.push_back(x[q]), y0.push_back(y[q]), x1.push_back(x[j]), y1.push_back(y[j]);
    p.segments(x0, y0, x1, y1, graphics::RGBA{100, 116, 139, 0.8}, 1.4);
  }
  const auto& pal = graphics::class_palette();
  if (o.groups.empty()) {
    p.points(x, y, "", pal[0], 6);
  } else {
    std::vector<std::string> order;
    for (const auto& g : o.groups)
      if (std::find(order.begin(), order.end(), g) == order.end()) order.push_back(g);
    for (std::size_t c = 0; c < order.size(); ++c) {
      std::vector<double> gx, gy;
      for (std::size_t i = 0; i < N; ++i)
        if (o.groups[i] == order[c]) gx.push_back(x[i]), gy.push_back(y[i]);
      p.points(gx, gy, order[c], pal[c % pal.size()], 6);
    }
  }
  for (auto q : o.queries) p.points({x[q]}, {y[q]}, "", graphics::RGBA{15, 23, 42}, 10), p.points({x[q]}, {y[q]}, "", graphics::RGBA{255, 255, 255}, 5);
  if (!o.names.empty()) {
    const double span = std::max(*std::max_element(x.begin(), x.end()) - *std::min_element(x.begin(), x.end()), 1e-12);
    for (std::size_t i = 0; i < N; ++i) p.text(x[i] + 0.02 * span, y[i], o.names[i], graphics::RGBA{30, 41, 59}, 12, 0.0);
  }
  // Room for names on the right and for the legend above the points.
  {
    const auto [xl, xh] = std::minmax_element(x.begin(), x.end());
    const auto [yl, yh] = std::minmax_element(y.begin(), y.end());
    const double sx = std::max(*xh - *xl, 1e-12), sy = std::max(*yh - *yl, 1e-12);
    p.x_limits(*xl - 0.06 * sx, *xh + 0.16 * sx).y_limits(*yl - 0.08 * sy, *yh + 0.4 * sy);
  }
  const bool pca = o.x.empty();
  p.title(o.title).subtitle(sub).x_label(pca ? "component 1" : o.method + " 1").y_label(pca ? "component 2" : o.method + " 2");
  return p;
}

} // namespace datamunge::stats
