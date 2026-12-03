/// @file rdd.cpp
/// @brief Local polynomial regression discontinuity estimates, MSE-optimal bandwidths and the McCrary
///        density test (C++ wrappers over rdd.h).
#include <datamunge/causal/rdd.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/causal/rdd.h>

namespace datamunge::causal {
/// @brief Implementation helpers local to this translation unit.
namespace {
/// @brief Converts the options to the C struct.
/// @param o C++ options.
/// @return C options.
datamunge_causal_RdOptions to_c(const RdOptions& o) {
    datamunge_causal_RdOptions c = datamunge_causal_RdOptions_default();
    c.cutoff = o.cutoff;
    c.order = o.order;
    c.bias_order = o.bias_order;
    c.derivative = o.derivative;
    c.kernel = static_cast<datamunge_causal_RdKernel>(o.kernel);
    c.variance = static_cast<datamunge_causal_RdVariance>(o.variance);
    c.matches = o.matches;
    c.bandwidth = o.bandwidth;
    c.bias_bandwidth = o.bias_bandwidth;
    c.confidence = o.confidence;
    c.mass_point_adjust = o.mass_point_adjust;
    c.sharp_bandwidth = o.sharp_bandwidth;
    return c;
}

static_assert(static_cast<int>(RdKernel::triangular) == DATAMUNGE_CAUSAL_RD_TRIANGULAR &&
              static_cast<int>(RdKernel::epanechnikov) == DATAMUNGE_CAUSAL_RD_EPANECHNIKOV &&
              static_cast<int>(RdKernel::uniform) == DATAMUNGE_CAUSAL_RD_UNIFORM);
static_assert(static_cast<int>(RdVariance::nearest_neighbor) == DATAMUNGE_CAUSAL_RD_NEAREST_NEIGHBOR &&
              static_cast<int>(RdVariance::hc0) == DATAMUNGE_CAUSAL_RD_HC0 &&
              static_cast<int>(RdVariance::hc1) == DATAMUNGE_CAUSAL_RD_HC1 &&
              static_cast<int>(RdVariance::hc2) == DATAMUNGE_CAUSAL_RD_HC2 &&
              static_cast<int>(RdVariance::hc3) == DATAMUNGE_CAUSAL_RD_HC3);

/// @brief Copies a C estimate.
/// @param c The C estimate.
/// @return The C++ estimate.
RdEstimate from_c(const datamunge_causal_RdEstimate& c) {
    return {c.estimate, c.standard_error, c.z, c.p_value, c.lower, c.upper};
}

/// @brief Owns a C density test.
struct DensityOwner {
    datamunge_causal_RdDensityTest t{};
    ~DensityOwner() { datamunge_causal_RdDensityTest_free(&t); }
};
} // namespace

RdBandwidths rd_bandwidths(const std::vector<double>& outcome, const std::vector<double>& running,
                           const RdOptions& options, const std::vector<double>& treatment) {
    const auto o = to_c(options);
    datamunge_causal_RdBandwidths c{};
    base::check(datamunge_causal_rd_bandwidths(outcome.data(), outcome.size(), running.data(), running.size(),
                                               treatment.data(), treatment.size(), &o, &c));
    RdBandwidths out;
    out.h = c.h;
    out.b = c.b;
    out.pilot = c.pilot;
    out.d = c.d;
    out.mass_points = c.mass_points;
    out.distinct_left = c.distinct_left;
    out.distinct_right = c.distinct_right;
    return out;
}

RdResult regression_discontinuity(const std::vector<double>& outcome, const std::vector<double>& running,
                                  const RdOptions& options, const std::vector<double>& treatment) {
    const auto o = to_c(options);
    datamunge_causal_RdResult c{};
    base::check(datamunge_causal_regression_discontinuity(outcome.data(), outcome.size(), running.data(),
                                                          running.size(), treatment.data(), treatment.size(), &o, &c));
    RdResult out;
    out.conventional = from_c(c.conventional);
    out.bias_corrected = from_c(c.bias_corrected);
    out.robust = from_c(c.robust);
    out.first_stage_conventional = from_c(c.first_stage_conventional);
    out.first_stage_robust = from_c(c.first_stage_robust);
    out.fuzzy = c.fuzzy;
    out.h_left = c.h_left;
    out.h_right = c.h_right;
    out.b_left = c.b_left;
    out.b_right = c.b_right;
    out.left_limit = c.left_limit;
    out.right_limit = c.right_limit;
    out.n_left = c.n_left;
    out.n_right = c.n_right;
    out.effective_left = c.effective_left;
    out.effective_right = c.effective_right;
    return out;
}

RdDensityTest rd_density_test(const std::vector<double>& running, double cutoff, double bin_width, double bandwidth) {
    DensityOwner c;
    base::check(datamunge_causal_rd_density_test(running.data(), running.size(), cutoff, bin_width, bandwidth, &c.t));
    RdDensityTest out;
    out.log_difference = c.t.log_difference;
    out.standard_error = c.t.standard_error;
    out.z = c.t.z;
    out.p_value = c.t.p_value;
    out.density_left = c.t.density_left;
    out.density_right = c.t.density_right;
    out.bin_width = c.t.bin_width;
    out.bandwidth = c.t.bandwidth;
    out.bin_centers.assign(c.t.bin_centers, c.t.bin_centers + c.t.bin_count);
    out.bin_heights.assign(c.t.bin_heights, c.t.bin_heights + c.t.bin_count);
    return out;
}

} // namespace datamunge::causal
