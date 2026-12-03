/// @file frank_wolfe.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/frank_wolfe.h).
#include <datamunge/algorithms/frank_wolfe.h>
#include <datamunge/algorithms/frank_wolfe.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {

/// @brief Owns a C fit for the duration of the conversion.
struct FitOwner {
    datamunge_algorithms_MixingWeightsFit f{};
    ~FitOwner() { datamunge_algorithms_MixingWeightsFit_free(&f); }
};

MixingWeightsFit convert(const datamunge_algorithms_MixingWeightsFit& c) {
    MixingWeightsFit fit;
    fit.grid.assign(c.grid, c.grid + c.grid_count);
    fit.weights.assign(c.weights, c.weights + c.grid_count);
    fit.log_likelihood = c.log_likelihood;
    fit.objective.assign(c.objective, c.objective + c.record_count);
    fit.gap.assign(c.gap, c.gap + c.record_count);
    fit.support.assign(c.support, c.support + c.record_count);
    fit.iterations = c.iterations;
    fit.converged  = c.converged;
    return fit;
}

} // namespace

MixingWeightsFit gaussian_location_npmle(const std::vector<double>& data, const std::vector<double>& grid,
                                         double sigma, const FrankWolfeOptions& options) {
    const auto c = frank_wolfe_detail::c_options(options);
    FitOwner   o;
    base::check(datamunge_algorithms_gaussian_location_npmle(data.data(), data.size(), grid.data(), grid.size(),
                                                             sigma, &c, &o.f));
    return convert(o.f);
}

MixingWeightsFit gaussian_location_em(const std::vector<double>& data, const std::vector<double>& grid,
                                      double sigma, int max_iter, double tolerance) {
    FitOwner o;
    base::check(datamunge_algorithms_gaussian_location_em(data.data(), data.size(), grid.data(), grid.size(), sigma,
                                                          max_iter, tolerance, &o.f));
    return convert(o.f);
}

} // namespace datamunge::algorithms
