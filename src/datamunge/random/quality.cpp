#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <format>
#include <algorithm>
/// @file quality.cpp
/// @brief The pseudorandom-generator test battery, bit frequencies and bit periods.

#include <datamunge/algorithms/berlekamp_massey.hpp>
#include <datamunge/random/distributions.hpp>
#include <limits>
#include <datamunge/random/quality.hpp>
#include <datamunge/stats/chi_squared_test.hpp>
#include <datamunge/stats/ks_test.hpp>

#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::random {

/// @brief Two-sided normal p-value helper.
namespace {

/// @brief P(|Z| > |z|) for a standard normal Z.
double two_sided(double z) { return 2.0 * (1.0 - normal_cdf(std::fabs(z))); }

} // namespace

std::vector<double> uniform_sample(RandomGenerator& generator, std::size_t n) {
  std::vector<double> u(n);
  for (auto& v : u) v = generator.uniform01();
  return u;
}

std::vector<double> bit_frequencies(RandomGenerator& generator, std::size_t n) {
  if (n == 0) throw std::invalid_argument("bit_frequencies: n must be positive");
  std::vector<double> ones(64, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    const std::uint64_t v = generator.next_u64();
    for (int b = 0; b < 64; ++b) ones[static_cast<std::size_t>(b)] += static_cast<double>((v >> b) & 1U);
  }
  for (auto& f : ones) f /= static_cast<double>(n);
  return ones;
}

dstruct::DataFrame bit_linear_complexities(const std::vector<std::uint64_t>& outputs,
                                           std::size_t training_size,
                                           const std::vector<int>& positions) {
  if (training_size < 2 || training_size >= outputs.size())
    throw std::invalid_argument("bit_linear_complexities: need training prefix >=2 and nonempty suffix");
  if (training_size > static_cast<std::size_t>(std::numeric_limits<int>::max()/2))
    throw std::length_error("bit_linear_complexities: training prefix exceeds solver's index limit");
  for (const int bit : positions)
    if (bit < 0 || bit > 63) throw std::invalid_argument("bit_linear_complexities: invalid bit position");
  std::vector<double> bits, train, heldout, lengths, errors, rates, frequencies;
  for (const int bit : positions) {
    std::vector<int> prefix(training_size);
    for (std::size_t t=0; t<training_size; ++t) prefix[t] = (outputs[t] >> bit) & 1U;
    const auto fit = algorithms::berlekamp_massey(prefix);
    std::size_t mistakes=0, ones=0;
    for (const auto word : outputs) ones += (word >> bit) & 1U;
    for (std::size_t t=training_size; t<outputs.size(); ++t) {
      int predicted=0;
      for (int j=1; j<=fit.length; ++j)
        predicted ^= fit.polynomial[j] & ((outputs[t-j] >> bit) & 1U);
      mistakes += predicted != ((outputs[t] >> bit) & 1U);
    }
    bits.push_back(bit); train.push_back(training_size); heldout.push_back(outputs.size()-training_size);
    lengths.push_back(fit.length); errors.push_back(mistakes);
    rates.push_back(static_cast<double>(mistakes)/(outputs.size()-training_size));
    frequencies.push_back(static_cast<double>(ones)/outputs.size());
  }
  dstruct::DataFrame out;
  out.add_column("bit",bits); out.add_column("training_size",train); out.add_column("heldout_size",heldout);
  out.add_column("linear_complexity",lengths); out.add_column("heldout_errors",errors);
  out.add_column("error_rate",rates); out.add_column("one_frequency",frequencies);
  return out;
}

std::vector<std::uint64_t> bit_periods_of(const std::vector<std::uint64_t>& outputs, int bits) {
  if (bits < 1 || bits > 64) throw std::invalid_argument("bit_periods: bits must be in [1, 64]");
  const std::size_t n = outputs.size();
  std::vector<std::uint64_t> periods(static_cast<std::size_t>(bits), 0U);
  for (int b = 0; b < bits; ++b) {
    for (std::size_t p = 1; p <= n / 2; p *= 2) {
      bool periodic = true;
      for (std::size_t t = 0; t + p < n && periodic; ++t)
        periodic = ((outputs[t] ^ outputs[t + p]) >> b & 1U) == 0U;
      if (periodic) {
        periods[static_cast<std::size_t>(b)] = p;
        break;
      }
    }
  }
  return periods;
}

dstruct::DataFrame quality_tests(RandomGenerator& generator, std::size_t n) {
  if (n < 1000) throw std::invalid_argument("quality_tests: n must be at least 1000");
  const double dn = static_cast<double>(n);
  std::vector<std::string> names;
  std::vector<double> statistic, df, p_value;
  const auto add = [&](std::string name, double stat, double dof, double p) {
    names.push_back(std::move(name));
    statistic.push_back(stat);
    df.push_back(dof);
    p_value.push_back(p);
  };

  // 1. Uniformity in 100 cells.
  std::vector<double> cells(100, 0.0);
  for (std::size_t t = 0; t < n; ++t) cells[static_cast<std::size_t>(generator.uniform01() * 100.0)] += 1.0;
  auto chi = stats::chi_squared_goodness_of_fit(cells);
  add("Uniformity, chi-square (100 cells)", chi.statistic, chi.parameter1, chi.p_value);

  // 2. Kolmogorov-Smirnov against Uniform(0, 1).
  const auto ks = stats::ks_test_one_sample_uniform(uniform_sample(generator, n));
  add("Uniformity, Kolmogorov-Smirnov", ks.statistic, 0.0, ks.p_value);

  // 3. Non-overlapping pairs in a 10 x 10 grid.
  std::vector<double> grid(100, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    const auto a = static_cast<std::size_t>(generator.uniform01() * 10.0);
    const auto b = static_cast<std::size_t>(generator.uniform01() * 10.0);
    grid[a * 10 + b] += 1.0;
  }
  chi = stats::chi_squared_goodness_of_fit(grid);
  add("Serial pairs, chi-square (10 x 10 cells)", chi.statistic, chi.parameter1, chi.p_value);

  // 4. Lag-1 sample correlation of successive uniforms.
  const auto u = uniform_sample(generator, n);
  double mean = 0.0;
  for (double v : u) mean += v;
  mean /= dn;
  double num = 0.0, den = 0.0;
  for (std::size_t t = 0; t < n; ++t) {
    den += (u[t] - mean) * (u[t] - mean);
    if (t + 1 < n) num += (u[t] - mean) * (u[t + 1] - mean);
  }
  const double z_corr = num / den * std::sqrt(dn);
  add("Lag-1 correlation, z = r sqrt(n)", z_corr, 0.0, two_sided(z_corr));

  // 5-6. Monobit tests on the lowest and highest bits; 7. low byte.
  double low = 0.0, high = 0.0;
  std::vector<double> bytes(256, 0.0);
  for (std::size_t t = 0; t < n; ++t) {
    const std::uint64_t v = generator.next_u64();
    low += static_cast<double>(v & 1U);
    high += static_cast<double>(v >> 63U);
  }
  for (std::size_t t = 0; t < n; ++t) bytes[generator.next_u64() & 0xFFU] += 1.0;
  const double z_low = (low - dn / 2) / std::sqrt(dn / 4), z_high = (high - dn / 2) / std::sqrt(dn / 4);
  add("Monobit, lowest bit (z)", z_low, 0.0, two_sided(z_low));
  add("Monobit, highest bit (z)", z_high, 0.0, two_sided(z_high));
  chi = stats::chi_squared_goodness_of_fit(bytes);
  add("Lowest byte, chi-square (256 cells)", chi.statistic, chi.parameter1, chi.p_value);

  using DF = dstruct::DataFrame;
  return DF{{"test", DF::string_column_type(names)},
            {"statistic", DF::numeric_column_type(statistic)},
            {"df", DF::numeric_column_type(df)},
            {"p_value", DF::numeric_column_type(p_value)}};
}

std::vector<SeedPValues> quality_p_values(const GeneratorFactory& factory, std::size_t seeds,
                                          std::size_t n, std::uint64_t first_seed) {
  if (!factory || seeds < 2 || n < 1000)
    throw std::invalid_argument("quality_p_values: invalid factory or counts");
  std::vector<SeedPValues> out;
  for (std::size_t run=0; run<seeds; ++run) {
    auto generator=factory(first_seed+static_cast<std::uint64_t>(run));
    if (!generator) throw std::invalid_argument("quality_p_values: null generator");
    const auto battery=quality_tests(*generator,n);
    if (run==0) for (const auto& name:battery.get_column<std::string>("test").values()) out.push_back({name,{}});
    for (std::size_t t=0; t<out.size(); ++t) {
      const double p=battery.double_at("p_value",t);
      if (!std::isfinite(p) || p<0 || p>1) throw std::runtime_error("quality_p_values: invalid p-value");
      out[t].p.push_back(p);
    }
  }
  return out;
}

dstruct::DataFrame quality_tests_over_seeds(const GeneratorFactory& factory, std::size_t seeds,
                                            std::size_t n, std::uint64_t first_seed) {
  if (!factory || seeds < 2 || n < 1000)
    throw std::invalid_argument("quality_tests_over_seeds: invalid factory or counts");
  std::vector<std::string> names;
  std::vector<std::vector<double>> pvalues;
  try {
    for (auto& t:quality_p_values(factory,seeds,n,first_seed)) { names.push_back(t.test); pvalues.push_back(std::move(t.p)); }
  } catch (const std::invalid_argument&) {
    throw std::invalid_argument("quality_tests_over_seeds: null generator");
  } catch (const std::runtime_error&) {
    throw std::runtime_error("quality_tests_over_seeds: invalid p-value");
  }
  std::vector<double> mean, small, large, statistic, p;
  for (const auto& values:pvalues) {
    mean.push_back(std::accumulate(values.begin(),values.end(),0.0)/seeds);
    double lo=0,hi=0;
    for (double value:values) { lo+=value<0.05; hi+=value>0.95; }
    small.push_back(lo);large.push_back(hi);
    const auto ks=stats::ks_test_one_sample_uniform(values);
    statistic.push_back(ks.statistic);p.push_back(ks.p_value);
  }
  dstruct::DataFrame out;
  out.add_column("test",names);out.add_column("seeds",std::vector<double>(names.size(),seeds));
  out.add_column("draws_per_test",std::vector<double>(names.size(),n));out.add_column("mean_p",mean);
  out.add_column("small_p_count",small);out.add_column("large_p_count",large);
  out.add_column("ks_statistic",statistic);out.add_column("ks_p_value",p);
  return out;
}

graphics::RPlot bit_plot(const std::vector<std::uint64_t>& outputs, int bits, graphics::RGB color) {
  if (bits < 1 || bits > 64) throw std::invalid_argument("bit_plot: bits must be in [1, 64]");
  if (outputs.empty()) throw std::invalid_argument("bit_plot: outputs must not be empty");
  const double n = static_cast<double>(outputs.size());
  auto plot = graphics::RPlot::create();
  plot.x_limits(0, n).y_limits(0, bits).show_grid(false).x_label("output index t").y_label("bit position");
  // One rectangle per maximal run of ones in each row keeps the SVG small.
  for (int b = 0; b < bits; ++b) {
    std::size_t t = 0;
    while (t < outputs.size()) {
      if (((outputs[t] >> b) & 1U) == 0U) {
        ++t;
        continue;
      }
      const std::size_t start = t;
      while (t < outputs.size() && ((outputs[t] >> b) & 1U) != 0U) ++t;
      const double x0 = static_cast<double>(start), x1 = static_cast<double>(t), y0 = b, y1 = b + 0.9;
      plot.polygon({x0, x1, x1, x0}, {y0, y0, y1, y1}, color, true);
    }
  }
  return plot;
}

} // namespace datamunge::random

namespace datamunge::random {

namespace {
namespace g = graphics;
/// @brief Formats a p-value, in e-notation below 0.001.
std::string pv(double p) { return p != 0 && p < 1e-3 ? std::format("{:.2e}", p) : g::format_value(p, 3); }
/// @brief Formats a share in [0, 1] as a percentage with one decimal.
std::string pct(double share) { return std::format("{:.1f}%", 100 * share); }
}  // namespace

graphics::RLayout plot_p_value_uniformity(const std::vector<SeedPValues>& tests, std::size_t bins, const std::string& title) {
  if (tests.empty() || bins < 2) throw std::invalid_argument("plot_p_value_uniformity: need tests and at least two bins");
  std::vector<double> pooled;
  for (const auto& t : tests) {
    if (t.p.size() < 2) throw std::invalid_argument("plot_p_value_uniformity: each test needs at least two p-values");
    for (double p : t.p) {
      if (!(p >= 0 && p <= 1)) throw std::invalid_argument("plot_p_value_uniformity: p-values must lie in [0, 1]");
      pooled.push_back(p);
    }
  }
  std::vector<double> count(bins, 0), mid;
  for (double p : pooled) count[std::min(bins - 1, std::size_t(p * bins))] += 1;
  for (std::size_t b = 0; b < bins; ++b) mid.push_back((b + 0.5) / bins);
  const double expect = double(pooled.size()) / bins, sd = std::sqrt(expect * (1 - 1.0 / bins));
  const double top = std::max(*std::ranges::max_element(count), expect + 2 * sd);
  auto hist = g::RPlot::create();
  hist.ribbon({0, 1}, {std::max(0.0, expect - 2 * sd), std::max(0.0, expect - 2 * sd)}, {expect + 2 * sd, expect + 2 * sd}, g::RGBA{148, 163, 184, 0.3});
  hist.bars(mid, count, "count", g::class_color(0), 0.9 / bins);
  hist.line({0, 1}, {expect, expect}, "uniform expectation ± 2 sd", g::RGBA{71, 85, 105}, 1.5);
  hist.x_limits(0, 1).y_limits(0, top * 1.3).title("All p-values").x_label("p-value").y_label("count");
  hist.subtitle(std::format("{} p-values; pooled KS p = {}", pooled.size(), pv(stats::ks_test_one_sample_uniform(pooled).p_value)));
  auto qq = g::RPlot::create();
  qq.line({0, 1}, {0, 1}, "", g::RGBA{148, 163, 184}, 1.0);
  double worst = 2;
  std::string worst_name;
  for (std::size_t k = 0; k < tests.size(); ++k) {
    auto p = tests[k].p;
    std::ranges::sort(p);
    std::vector<double> q;
    for (std::size_t i = 0; i < p.size(); ++i) q.push_back((i + 0.5) / p.size());
    qq.line(q, p, tests[k].test, k < g::class_palette().size() ? g::class_color(k) : g::RGBA{71, 85, 105}, 1.5);
    const double kp = stats::ks_test_one_sample_uniform(tests[k].p).p_value;
    if (kp < worst) worst = kp, worst_name = tests[k].test;
  }
  qq.x_limits(0, 1).y_limits(0, tests.size() > 1 ? 1.0 + 0.09 * tests.size() : 1.1).title("Uniform Q–Q by test").x_label("uniform quantile").y_label("sorted p-value");
  qq.subtitle(std::format("smallest per-test KS p = {} ({})", pv(worst), worst_name));
  auto l = g::RLayout::create(1, 2);
  l.add(hist).add(qq).title(title).size(1200, 560).fit_panels();
  return l;
}

graphics::RPlot plot_lag(const std::vector<double>& u, const LagPlotOptions& o) {
  if (o.lag == 0 || u.size() <= o.lag) throw std::invalid_argument("plot_lag: need at least one pair at a positive lag");
  if (o.max_points == 0) throw std::invalid_argument("plot_lag: max_points must be positive");
  if (!o.window.empty() && (o.window.size() != 4 || !(o.window[0] < o.window[1]) || !(o.window[2] < o.window[3])))
    throw std::invalid_argument("plot_lag: window must be {x0, x1, y0, y1} with x0 < x1 and y0 < y1");
  const std::size_t n = u.size() - o.lag;
  double mx = 0, my = 0;
  for (std::size_t t = 0; t < n; ++t) mx += u[t], my += u[t + o.lag];
  mx /= n, my /= n;
  double sxy = 0, sxx = 0, syy = 0;
  for (std::size_t t = 0; t < n; ++t) {
    const double a = u[t] - mx, b = u[t + o.lag] - my;
    sxy += a * b, sxx += a * a, syy += b * b;
  }
  const double r = sxx > 0 && syy > 0 ? sxy / std::sqrt(sxx * syy) : 0;
  std::vector<std::pair<double, double>> pairs;
  std::vector<double> x, y;
  for (std::size_t t = 0; t < n; ++t) {
    pairs.push_back({u[t], u[t + o.lag]});
    const bool in = o.window.empty() || (u[t] >= o.window[0] && u[t] <= o.window[1] && u[t + o.lag] >= o.window[2] && u[t + o.lag] <= o.window[3]);
    if (in && x.size() < o.max_points) x.push_back(u[t]), y.push_back(u[t + o.lag]);
  }
  std::ranges::sort(pairs);
  const auto distinct = std::ranges::distance(pairs.begin(), std::unique(pairs.begin(), pairs.end()));
  auto p = g::RPlot::create();
  if (!x.empty()) p.points(x, y, g::class_color(0), x.size() > 2000 ? 1.5 : 2.5);
  if (o.window.empty()) p.x_limits(0, 1).y_limits(0, 1);
  else p.x_limits(o.window[0], o.window[1]).y_limits(o.window[2], o.window[3]);
  p.title(o.title).x_label("u(t)").y_label(std::format("u(t + {})", o.lag));
  p.subtitle(std::format("lag-{} correlation {}; {} distinct of {} pairs; {} drawn", o.lag, g::format_value(r, 3), distinct, n, x.size()));
  return p;
}

graphics::RLayout plot_lattice(const std::vector<double>& u, const std::vector<int>& c, const std::string& title) {
  const std::size_t d = c.size();
  if (d < 2 || u.size() < d) throw std::invalid_argument("plot_lattice: need at least two coefficients and one full tuple");
  const std::size_t n = u.size() - d + 1;
  std::vector<double> px, py, s;
  for (std::size_t t = 0; t < n; ++t) {
    double proj = 0, sum = 0;
    for (std::size_t k = 0; k < d; ++k) {
      sum += c[k] * u[t + k];
      if (k + 1 < d) proj += c[k] * u[t + k];
    }
    px.push_back(u[t + d - 1]), py.push_back(proj), s.push_back(sum);
  }
  std::vector<double> rounded;
  std::size_t at_integer = 0;
  for (double v : s) {
    rounded.push_back(std::round(v * 1e6) / 1e6);
    at_integer += std::abs(v - std::round(v)) < 1e-6;
  }
  std::ranges::sort(rounded);
  const auto distinct = std::ranges::distance(rounded.begin(), std::unique(rounded.begin(), rounded.end()));
  std::string coef;
  for (std::size_t k = 0; k < d; ++k) coef += std::format("{}{}", k ? ", " : "", c[k]);
  auto proj = g::RPlot::create();
  const std::size_t shown = std::min<std::size_t>(n, 4000);
  proj.points(std::vector<double>(px.begin(), px.begin() + shown), std::vector<double>(py.begin(), py.begin() + shown), g::class_color(0), shown > 2000 ? 1.5 : 2.5);
  proj.title("Projection").x_label(std::format("u(t + {})", d - 1)).y_label(d == 2 ? "c0 u(t)" : std::format("Σ c_k u(t + k), k < {}", d - 1));
  proj.subtitle(std::format("c = ({}); {} of {} tuples drawn", coef, shown, n));
  const auto [lo, hi] = std::ranges::minmax(s);
  const double a = std::floor(lo), b = std::max(std::ceil(hi), a + 1);
  const std::size_t bins = std::min<std::size_t>(400, std::size_t(40 * (b - a)));
  std::vector<double> count(bins, 0), mid;
  for (double v : s) count[std::min(bins - 1, std::size_t((v - a) / (b - a) * bins))] += 1;
  for (std::size_t k = 0; k < bins; ++k) mid.push_back(a + (k + 0.5) * (b - a) / bins);
  auto hist = g::RPlot::create();
  hist.bars(mid, count, "", g::class_color(0), 0.9 * (b - a) / bins);
  hist.x_limits(a - 0.5, b + 0.5).title("c · (u_t, …)").x_label("s = c · u").y_label("count");
  hist.subtitle(std::format("{} tuples; {} distinct values; {} at integers", n, distinct, pct(double(at_integer) / n)));
  auto l = g::RLayout::create(1, 2);
  l.add(proj).add(hist).title(title).size(1200, 560).fit_panels();
  return l;
}

}  // namespace datamunge::random
