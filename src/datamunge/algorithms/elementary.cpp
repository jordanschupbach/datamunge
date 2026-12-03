/// @file elementary.cpp
/// @brief C++ wrappers over the C alpha max plus beta min API (elementary.h).

#include <datamunge/algorithms/elementary.h>
#include <datamunge/algorithms/elementary.hpp>
#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::algorithms {
namespace {
/// @brief C coefficients from the C++ record.
datamunge_algorithms_AlphaBetaCoefficients to_c(const AlphaBetaCoefficients& c) { return {c.alpha, c.beta}; }
/// @brief C++ coefficients from the C record.
AlphaBetaCoefficients from_c(const datamunge_algorithms_AlphaBetaCoefficients& c) { return {c.alpha, c.beta}; }
} // namespace

double alpha_max_beta_min(double x, double y) { return datamunge_algorithms_alpha_max_beta_min(x, y); }

double alpha_max_beta_min(double x, double y, const AlphaBetaCoefficients& c) {
    return datamunge_algorithms_alpha_max_beta_min_with_coefficients(x, y, to_c(c));
}

AlphaBetaCoefficients alpha_max_beta_min_minimax() { return from_c(datamunge_algorithms_alpha_max_beta_min_minimax()); }

AlphaBetaCoefficients alpha_max_beta_min_no_underestimate() {
    return from_c(datamunge_algorithms_alpha_max_beta_min_no_underestimate());
}

AlphaBetaCoefficients alpha_max_beta_min_least_squares() {
    return from_c(datamunge_algorithms_alpha_max_beta_min_least_squares());
}

AlphaBetaErrorRange alpha_max_beta_min_error(const AlphaBetaCoefficients& c) {
    const auto r = datamunge_algorithms_alpha_max_beta_min_error(to_c(c));
    return {r.min_ratio, r.max_ratio, r.peak_error};
}

std::vector<AlphaBetaCoefficients> alpha_max_beta_min_polygon(int lines) {
    std::vector<datamunge_algorithms_AlphaBetaCoefficients> c(lines > 0 ? static_cast<std::size_t>(lines) : 0);
    base::check(datamunge_algorithms_alpha_max_beta_min_polygon(lines, c.data()));
    std::vector<AlphaBetaCoefficients> out;
    out.reserve(c.size());
    for (const auto& k : c) out.push_back(from_c(k));
    return out;
}

double alpha_max_beta_min(double x, double y, const std::vector<AlphaBetaCoefficients>& lines) {
    std::vector<datamunge_algorithms_AlphaBetaCoefficients> c;
    c.reserve(lines.size());
    for (const auto& k : lines) c.push_back(to_c(k));
    double out;
    base::check(datamunge_algorithms_alpha_max_beta_min_lines(x, y, c.data(), c.size(), &out));
    return out;
}

} // namespace datamunge::algorithms
