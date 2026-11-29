/// @file source_separation_plots.cpp
/// @brief Mixing matrices, separation quality and stacked signal traces.

#include <datamunge/stats/source_separation_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

namespace {
double column_mean(const linalg::DenseMatrix<double>& A, std::size_t c, std::size_t rows) {
  double m = 0;
  for (std::size_t i = 0; i < rows; ++i) m += A(i, c);
  return m / static_cast<double>(rows);
}
double column_sd(const linalg::DenseMatrix<double>& A, std::size_t c, std::size_t rows) {
  const double m = column_mean(A, c, rows);
  double s = 0;
  for (std::size_t i = 0; i < rows; ++i) s += (A(i, c) - m) * (A(i, c) - m);
  return std::sqrt(s / static_cast<double>(rows));
}
std::vector<std::string> default_names(std::size_t k, const std::string& prefix) {
  std::vector<std::string> out;
  for (std::size_t q = 0; q < k; ++q) out.push_back(std::format("{}{}", prefix, q + 1));
  return out;
}
} // namespace

graphics::RPlot plot_mixing_matrix(const linalg::DenseMatrix<double>& A, const std::vector<std::string>& rn, const std::vector<std::string>& cn,
                                   const std::string& title) {
  if (A.rows() == 0 || A.cols() == 0) throw std::invalid_argument("plot_mixing_matrix: empty matrix");
  const auto rows = rn.empty() ? default_names(A.rows(), "x") : rn, cols = cn.empty() ? default_names(A.cols(), "s") : cn;
  if (rows.size() != A.rows() || cols.size() != A.cols()) throw std::invalid_argument("plot_mixing_matrix: label count differs from the matrix");
  std::vector<std::vector<double>> z(A.rows(), std::vector<double>(A.cols()));
  double big = 0;
  std::size_t bi = 0, bj = 0;
  for (std::size_t i = 0; i < A.rows(); ++i)
    for (std::size_t j = 0; j < A.cols(); ++j) {
      z[i][j] = A(i, j);
      if (std::abs(A(i, j)) > big) big = std::abs(A(i, j)), bi = i, bj = j;
    }
  graphics::HeatmapOptions o;
  o.row_labels = rows, o.col_labels = cols, o.show_values = true, o.digits = 2;
  o.scale = graphics::ColorScale::diverging(-std::max(big, 1e-12), std::max(big, 1e-12), 0.0);
  auto plot = graphics::heatmap(z, o);
  plot.title(title).subtitle(std::format("{} signals from {} sources; largest |entry| {} ({}, {})", A.rows(), A.cols(), graphics::format_value(big, 3), rows[bi], cols[bj]));
  return plot;
}

linalg::DenseMatrix<double> separation_matrix(const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& R) {
  const std::size_t n = S.rows();
  if (R.rows() != n) throw std::invalid_argument("separation_matrix: row counts differ");
  if (n < 2) throw std::invalid_argument("separation_matrix: need at least two rows");
  linalg::DenseMatrix<double> C(S.cols(), R.cols());
  for (std::size_t i = 0; i < S.cols(); ++i)
    for (std::size_t j = 0; j < R.cols(); ++j) {
      const double ms = column_mean(S, i, n), mr = column_mean(R, j, n);
      double sab = 0, saa = 0, sbb = 0;
      for (std::size_t r = 0; r < n; ++r) {
        const double a = S(r, i) - ms, b = R(r, j) - mr;
        sab += a * b, saa += a * a, sbb += b * b;
      }
      C(i, j) = saa > 0 && sbb > 0 ? sab / std::sqrt(saa * sbb) : 0.0;
    }
  return C;
}

double amari_index(const linalg::DenseMatrix<double>& P) {
  const std::size_t k = P.rows();
  if (P.cols() != k || k < 2) throw std::invalid_argument("amari_index: need a square matrix with k >= 2");
  double total = 0;
  for (std::size_t i = 0; i < k; ++i) {
    double s = 0, m = 0;
    for (std::size_t j = 0; j < k; ++j) s += std::abs(P(i, j)), m = std::max(m, std::abs(P(i, j)));
    if (m == 0) throw std::invalid_argument("amari_index: zero row");
    total += s / m - 1;
  }
  for (std::size_t j = 0; j < k; ++j) {
    double s = 0, m = 0;
    for (std::size_t i = 0; i < k; ++i) s += std::abs(P(i, j)), m = std::max(m, std::abs(P(i, j)));
    if (m == 0) throw std::invalid_argument("amari_index: zero column");
    total += s / m - 1;
  }
  return total / (2.0 * static_cast<double>(k) * static_cast<double>(k - 1));
}

graphics::RPlot plot_separation_matrix(const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& R, const std::string& title) {
  const auto C = separation_matrix(S, R);
  const double amari = amari_index(C);
  std::vector<std::vector<double>> z(C.rows(), std::vector<double>(C.cols()));
  std::string matched;
  for (std::size_t i = 0; i < C.rows(); ++i) {
    double m = 0;
    for (std::size_t j = 0; j < C.cols(); ++j) z[i][j] = C(i, j), m = std::max(m, std::abs(C(i, j)));
    matched += (i ? ", " : "") + graphics::format_value(m, 3);
  }
  graphics::HeatmapOptions o;
  o.row_labels = default_names(C.rows(), "source "), o.col_labels = default_names(C.cols(), "comp. ");
  o.show_values = true, o.digits = 2, o.scale = graphics::ColorScale::diverging(-1.0, 1.0, 0.0), o.color_bar_label = "r";
  auto plot = graphics::heatmap(z, o);
  plot.title(title).subtitle(std::format("Amari index {}; matched |r| {}", graphics::format_value(amari, 3), matched));
  return plot;
}

graphics::RPlot plot_signal_stack(const std::vector<double>& time, const linalg::DenseMatrix<double>& X, const std::vector<std::string>& nm,
                                  const std::string& title) {
  if (time.size() != X.rows()) throw std::invalid_argument("plot_signal_stack: one time per row");
  const auto names = nm.empty() ? default_names(X.cols(), "") : nm;
  if (names.size() != X.cols()) throw std::invalid_argument("plot_signal_stack: one name per signal");
  double range = 0;
  for (std::size_t c = 0; c < X.cols(); ++c) {
    double lo = 1e300, hi = -1e300;
    for (std::size_t i = 0; i < X.rows(); ++i) lo = std::min(lo, X(i, c)), hi = std::max(hi, X(i, c));
    if (X.rows() > 0) range = std::max(range, hi - lo);
  }
  const double step = 1.25 * (range > 0 ? range : 1.0);
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (std::size_t c = 0; c < X.cols(); ++c) {
    const double off = step * static_cast<double>(X.cols() - 1 - c);  // first signal on top
    const double mid = X.rows() ? column_mean(X, c, X.rows()) : 0.0;
    std::vector<double> y(X.rows());
    for (std::size_t i = 0; i < X.rows(); ++i) y[i] = X(i, c) - mid + off;
    plot.lines(time, y, pal[c % pal.size()], 1.5);
    ticks.push_back(off), labels.push_back(names[c]);
  }
  std::ranges::reverse(ticks), std::ranges::reverse(labels);
  plot.y_ticks(ticks, labels).title(title).x_label("time").y_label("");
  return plot;
}

graphics::RLayout plot_source_separation(const std::vector<double>& time, const linalg::DenseMatrix<double>& S, const linalg::DenseMatrix<double>& X,
                                         const linalg::DenseMatrix<double>& R, std::size_t max_samples) {
  const std::size_t n = X.rows();
  const bool truth = S.rows() > 0;
  if (time.size() != n || R.rows() != n || (truth && S.rows() != n)) throw std::invalid_argument("plot_source_separation: row counts differ");
  if (truth && S.cols() != R.cols()) throw std::invalid_argument("plot_source_separation: source and component counts differ");
  const std::size_t m = std::min(max_samples, n), k = R.cols();
  const std::vector<double> t(time.begin(), time.begin() + static_cast<std::ptrdiff_t>(m));
  const auto head = [&](const linalg::DenseMatrix<double>& A) {
    linalg::DenseMatrix<double> out(m, A.cols());
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t c = 0; c < A.cols(); ++c) out(i, c) = A(i, c);
    return out;
  };
  linalg::DenseMatrix<double> shown(n, k);
  std::vector<std::string> rnames;
  std::string sub;
  if (truth) {
    // Greedy one-to-one matching by |r|, then the source's sign, mean and scale.
    const auto C = separation_matrix(S, R);
    std::vector<bool> used_s(k, false), used_r(k, false);
    std::vector<std::size_t> match(k);
    std::vector<double> best_r(k);
    for (std::size_t step = 0; step < k; ++step) {
      double b = -1;
      std::size_t bi = 0, bj = 0;
      for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < k; ++j)
          if (!used_s[i] && !used_r[j] && std::abs(C(i, j)) > b) b = std::abs(C(i, j)), bi = i, bj = j;
      used_s[bi] = used_r[bj] = true, match[bi] = bj, best_r[bi] = C(bi, bj);
    }
    for (std::size_t i = 0; i < k; ++i) {
      const std::size_t j = match[i];
      const double ms = column_mean(S, i, n), ss = column_sd(S, i, n), mr = column_mean(R, j, n), sr = column_sd(R, j, n);
      const double sign = best_r[i] < 0 ? -1.0 : 1.0;
      for (std::size_t r = 0; r < n; ++r) shown(r, i) = ms + sign * ss * (sr > 0 ? (R(r, j) - mr) / sr : 0.0);
      rnames.push_back(std::format("comp. {} → s{}", j + 1, i + 1));
      sub += (i ? ", " : "") + graphics::format_value(std::abs(best_r[i]), 4);
    }
    sub = "matched |r|: " + sub;
  } else {
    for (std::size_t j = 0; j < k; ++j) {
      const double mr = column_mean(R, j, n), sr = column_sd(R, j, n);
      for (std::size_t r = 0; r < n; ++r) shown(r, j) = sr > 0 ? (R(r, j) - mr) / sr : 0.0;
      rnames.push_back(std::format("comp. {}", j + 1));
    }
    sub = "standardised; no true sources to match";
  }
  auto layout = graphics::RLayout::create(1, truth ? 3 : 2);
  if (truth) layout.add(plot_signal_stack(t, head(S), default_names(S.cols(), "s"), "True sources"));
  layout.add(plot_signal_stack(t, head(X), default_names(X.cols(), "x"), "Observed mixtures"));
  auto rec = plot_signal_stack(t, head(shown), rnames, truth ? "Recovered, matched to sources" : "Recovered components");
  rec.subtitle(sub);
  layout.add(rec);
  return layout;
}

} // namespace datamunge::stats
