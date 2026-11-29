/// @file copula_plots.cpp
/// @brief Pseudo-observation, density-contour and tail-dependence figures for copulas.

#include <datamunge/stats/copula_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/polychoric.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

void check_pair(const DenseMatrix<double>& u, std::size_t i, std::size_t j, const char* who) {
  if (i >= u.cols() || j >= u.cols() || i == j) throw std::invalid_argument(std::string(who) + ": need two distinct columns");
  for (std::size_t r = 0; r < u.rows(); ++r)
    for (std::size_t c = 0; c < u.cols(); ++c)
      if (!(u(r, c) > 0 && u(r, c) < 1)) throw std::invalid_argument(std::string(who) + ": pseudo-observations must lie in (0, 1)");
}

void check_fit(const CopulaFit& fit, std::size_t d, const char* who) {
  if (fit.correlation.rows() != d || fit.correlation.cols() != d)
    throw std::invalid_argument(std::string(who) + ": the fit's dimension differs from the data");
}

DenseMatrix<double> pair_correlation(const CopulaFit& fit, std::size_t i, std::size_t j) {
  const double r = fit.correlation(i, j);
  return DenseMatrix<double>(2, 2, {1, r, r, 1});
}

std::string fit_name(const CopulaFit& fit) {
  return fit.family == CopulaFamily::gaussian ? std::string("Gaussian copula")
                                              : std::format("t copula (ν = {:.1f})", fit.df);
}

RGBA faded(RGBA c, double a) {
  c.alpha = a;
  return c;
}

} // namespace

RLayout plot_copula_fit(const DenseMatrix<double>& u, const CopulaFit& fit, std::size_t first, std::size_t second,
                        const std::array<std::string, 2>& names) {
  check_pair(u, first, second, "plot_copula_fit");
  check_fit(fit, u.cols(), "plot_copula_fit");
  const std::size_t n = u.rows();
  std::vector<double> a(n), b(n), za(n), zb(n);
  for (std::size_t r = 0; r < n; ++r) {
    a[r] = u(r, first), b[r] = u(r, second);
    za[r] = random::normal_quantile(a[r]), zb[r] = random::normal_quantile(b[r]);
  }
  const double alpha = n > 500 ? 0.3 : 0.55;
  auto left = RPlot::create();
  left.points(a, b, faded(kBlue, alpha), 3.5);
  left.x_limits(0, 1).y_limits(0, 1).aspect(1.0);
  left.title("Pseudo-observations").subtitle("ranks / (n + 1): the empirical copula")
      .x_label(names[0]).y_label(names[1]);
  const auto r2 = pair_correlation(fit, first, second);
  const auto grid = linspace(-3.6, 3.6, 91);
  std::vector<std::vector<double>> dens(grid.size(), std::vector<double>(grid.size()));
  double peak = 0;
  for (std::size_t yi = 0; yi < grid.size(); ++yi)
    for (std::size_t xi = 0; xi < grid.size(); ++xi) {
      const double x = grid[xi], y = grid[yi];
      const double lc = copula_log_density({random::normal_cdf(x), random::normal_cdf(y)}, r2, fit.family, fit.df);
      dens[yi][xi] = std::exp(lc) * random::normal_pdf(x) * random::normal_pdf(y);
      peak = std::max(peak, dens[yi][xi]);
    }
  auto right = RPlot::create();
  right.points(za, zb, faded(kBlue, alpha), 3.5);
  for (double f : {0.02, 0.1, 0.3, 0.6, 0.9}) right.contour(grid, grid, dens, f * peak, kRed, 1.4);
  right.x_limits(-3.6, 3.6).y_limits(-3.6, 3.6).aspect(1.0);
  right.title("Normal scores")
      .subtitle(std::format("contours: fitted {} density, ρ = {:.2f}", fit_name(fit), fit.correlation(first, second)))
      .x_label("Normal score, " + names[0]).y_label("Normal score, " + names[1]);
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1100, 540).fit_panels();
  return layout;
}

RLayout plot_tail_dependence(const DenseMatrix<double>& u, const std::vector<CopulaFit>& fits, std::size_t first,
                             std::size_t second, std::size_t simulations, std::uint64_t seed) {
  check_pair(u, first, second, "plot_tail_dependence");
  if (fits.empty()) throw std::invalid_argument("plot_tail_dependence: need at least one fitted copula");
  for (const auto& f : fits) check_fit(f, u.cols(), "plot_tail_dependence");
  const std::size_t n = u.rows();
  if (n < 20) throw std::invalid_argument("plot_tail_dependence: need at least 20 rows");
  const auto qs = linspace(0.01, 0.5, 50);
  // Joint lower (both <= q) and joint upper (both > 1 - q) proportions; chi uses the complementary event.
  const auto chi_curve = [&](const std::vector<double>& x, const std::vector<double>& y, bool upper) {
    std::vector<double> chi(qs.size()), se(qs.size());
    for (std::size_t k = 0; k < qs.size(); ++k) {
      const double q = qs[k], v = 1 - q;
      double count = 0, joint_tail = 0;
      for (std::size_t r = 0; r < x.size(); ++r) {
        count += upper ? (x[r] <= v && y[r] <= v) : (x[r] > q && y[r] > q);
        joint_tail += upper ? (x[r] > v && y[r] > v) : (x[r] <= q && y[r] <= q);
      }
      const double p = count / x.size(), t = joint_tail / x.size();
      chi[k] = 2 - std::log(p) / std::log(v);
      // Pseudo-observations have fixed margins, so p = 1 - 2q + t up to rounding and only the
      // joint-tail proportion t varies.
      se[k] = std::sqrt(std::max(t * (1 - t), 1.0 / x.size()) / x.size()) / (p * std::abs(std::log(v)));
    }
    return std::pair{chi, se};
  };
  std::vector<double> a(n), b(n);
  for (std::size_t r = 0; r < n; ++r) a[r] = u(r, first), b[r] = u(r, second);
  std::array<RPlot, 2> panels{RPlot::create(), RPlot::create()};
  for (int side = 0; side < 2; ++side) {
    auto& p = panels[side];
    const bool upper = side == 1;
    const auto [chi, se] = chi_curve(a, b, upper);
    std::vector<double> qx, lo, hi, cy;
    for (std::size_t k = 0; k < qs.size(); ++k) {
      if (qs[k] * n < 10) continue;  // too few points in the tail
      qx.push_back(qs[k]), cy.push_back(chi[k]);
      lo.push_back(std::clamp(chi[k] - 1.96 * se[k], -0.05, 1.0)), hi.push_back(std::clamp(chi[k] + 1.96 * se[k], -0.05, 1.0));
    }
    std::vector<double> px(qx), py(hi);
    px.insert(px.end(), qx.rbegin(), qx.rend());
    py.insert(py.end(), lo.rbegin(), lo.rend());
    p.polygon(px, py, faded(kGrey, 0.25), true);
    p.points(qx, cy, "data (95% band)", kInk, 3.5);
    for (std::size_t f = 0; f < fits.size(); ++f) {
      // Both families are radially symmetric, so both tails share C(1-q, 1-q) = 1 - 2q + C(q, q).
      // The Gaussian C(q, q) is a bivariate normal probability; the t one is estimated from both
      // tails of a simulation, which is much less noisy than estimating C(1-q, 1-q) directly.
      const double rho = fits[f].correlation(first, second);
      std::vector<double> fc(qs.size());
      DenseMatrix<double> sim;
      if (fits[f].family != CopulaFamily::gaussian)
        sim = simulate_copula(pair_correlation(fits[f], first, second), fits[f].family, fits[f].df, simulations, seed + f);
      for (std::size_t k = 0; k < qs.size(); ++k) {
        const double q = qs[k];
        double c = 0;
        if (fits[f].family == CopulaFamily::gaussian) {
          const double z = random::normal_quantile(q);
          c = bivariate_normal_cdf(z, z, rho);
        } else {
          double count = 0;
          for (std::size_t r = 0; r < sim.rows(); ++r)
            count += (sim(r, 0) <= q && sim(r, 1) <= q) + (sim(r, 0) > 1 - q && sim(r, 1) > 1 - q);
          c = count / (2.0 * sim.rows());
        }
        fc[k] = 2 - std::log(1 - 2 * q + c) / std::log(1 - q);
      }
      p.line(qs, fc, fit_name(fits[f]), graphics::class_color(f), 2.0);
      if (fits[f].family == CopulaFamily::student_t)
        p.abline_h(fits[f].tail_dependence(first, second), faded(graphics::class_color(f), 0.6), 1.2);
    }
    p.x_limits(0, 0.5).y_limits(-0.05, 1.0);
    p.title(upper ? "Upper tail" : "Lower tail")
        .subtitle(upper ? "χ(q) = 2 − log C(1−q, 1−q) / log(1−q)" : "χ(q) = 2 − log P(both > q) / log(1−q)")
        .x_label("Tail probability q").y_label("χ(q)");
  }
  auto layout = RLayout::create(1, 2);
  layout.add(panels[0]).add(panels[1]).size(1150, 470).fit_panels();
  layout.title("Tail dependence: χ(q) tends to the tail-dependence coefficient as q → 0");
  return layout;
}

} // namespace datamunge::stats
