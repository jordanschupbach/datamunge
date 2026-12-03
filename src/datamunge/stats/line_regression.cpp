/// @file line_regression.cpp
/// @brief Median slope estimators and Deming regression (wrappers over the C API in line_regression.h).

#include <datamunge/stats/line_regression.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/line_regression.h>

#include <stdexcept>

namespace datamunge::stats {

namespace {
/// @brief Unequal lengths fail the C API's pair check with the same message.
void check_lengths(const std::vector<double>& x, const std::vector<double>& y) {
    if (x.size() != y.size())
        throw std::invalid_argument("line regression: need at least two finite paired measurements");
}
} // namespace

LineCoefficients theil_sen_regression(const std::vector<double>& x, const std::vector<double>& y) {
    check_lengths(x, y);
    datamunge_stats_LineCoefficients out{};
    base::check(datamunge_stats_theil_sen_regression(x.data(), y.data(), x.size(), &out));
    return {out.intercept, out.slope};
}

LineCoefficients repeated_median_regression(const std::vector<double>& x, const std::vector<double>& y) {
    check_lengths(x, y);
    datamunge_stats_LineCoefficients out{};
    base::check(datamunge_stats_repeated_median_regression(x.data(), y.data(), x.size(), &out));
    return {out.intercept, out.slope};
}

DemingLine deming_regression(const std::vector<double>& x, const std::vector<double>& y,
                            double error_variance_ratio) {
    check_lengths(x, y);
    datamunge_stats_DemingLine out{};
    base::check(datamunge_stats_deming_regression(x.data(), y.data(), x.size(), error_variance_ratio, &out));
    DemingLine r{out.center_x, out.center_y, out.direction_x, out.direction_y, std::nullopt};
    if (out.has_coefficients)
        r.coefficients = LineCoefficients{out.coefficients.intercept, out.coefficients.slope};
    return r;
}

} // namespace datamunge::stats
