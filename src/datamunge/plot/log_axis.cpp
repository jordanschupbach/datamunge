/// @file log_axis.cpp
/// @brief Decade ticks for log-transformed axes.

#include <datamunge/plot/log_axis.hpp>

#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

namespace {
std::string decade_label(double v, int k) {
  if (k >= -3 && k <= 4) {
    std::string s = std::format("{:.{}f}", v, k < 0 ? -k : 0);
    return s;
  }
  const double mant = v / std::pow(10.0, k);
  return std::abs(mant - 1) < 1e-9 ? std::format("1e{}", k) : std::format("{}e{}", static_cast<int>(std::lround(mant)), k);
}
} // namespace

AxisTicks log10_ticks(double lo, double hi) {
  if (!(lo > 0) || !(hi >= lo) || !std::isfinite(hi)) throw std::invalid_argument("log10_ticks: need 0 < min <= max, finite");
  const double a = std::log10(lo), b = std::log10(hi);
  const int k0 = static_cast<int>(std::ceil(a - 1e-9)), k1 = static_cast<int>(std::floor(b + 1e-9));
  const bool fine = k1 - k0 < 2;
  AxisTicks t;
  for (int k = static_cast<int>(std::floor(a)); k <= k1; ++k)
    for (double m : fine ? std::vector<double>{1, 2, 5} : std::vector<double>{1}) {
      const double v = m * std::pow(10.0, k), p = std::log10(v);
      if (p < a - 1e-9 || p > b + 1e-9) continue;
      t.positions.push_back(p);
      // Label multiples with the decade's number of decimals.
      t.labels.push_back(m == 1 ? decade_label(v, k) : (k >= -3 && k <= 4 ? std::format("{:.{}f}", v, k < 0 ? -k : 0) : std::format("{}e{}", static_cast<int>(m), k)));
    }
  return t;
}

} // namespace datamunge::graphics
