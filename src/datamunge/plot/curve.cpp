/// @file curve.cpp
/// @brief RPlot::curve() (moved unchanged out of plot.cpp): the one RPlot verb that needs the
/// facade's Callback class, kept apart so that plot.cpp does not include datamunge.hpp.
#include <datamunge/plot/plot.hpp>

#include <datamunge/datamunge.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {

RPlot RPlot::curve(datamunge::Callback& f, double from, double to, std::size_t n, std::string label, RGB color) {
  if (n < 2) {
    throw std::invalid_argument("RPlot::curve: n must be at least 2");
  }
  if (!(to > from)) {
    throw std::invalid_argument("RPlot::curve: require to > from");
  }
  std::vector<double> x(n);
  std::vector<double> y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = from + (to - from) * static_cast<double>(i) / static_cast<double>(n - 1);
    y[i] = f.call(x[i]);
  }
  RPlot p;
  p.line(std::move(x), std::move(y), std::move(label), color);
  return p;
}

} // namespace datamunge::graphics
