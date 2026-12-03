/// @file lowess.cpp
/// @brief R's `lowess()` smoother (wrapper over the C API in lowess.h).

#include <datamunge/stats/lowess.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/lowess.h>

#include <stdexcept>

namespace datamunge::stats {

LowessFit lowess(const std::vector<double>& x_in, const std::vector<double>& y_in, double f, int iter, double delta) {
    if (x_in.size() != y_in.size()) throw std::invalid_argument("lowess: x and y differ in length");
    LowessFit out;
    out.x.resize(x_in.size());
    out.y.resize(x_in.size());
    base::check(datamunge_stats_lowess(x_in.data(), y_in.data(), x_in.size(), f, iter, delta, out.x.data(),
                                       out.y.data()));
    return out;
}

} // namespace datamunge::stats
