/// @file stability_selection.cpp
/// @brief Stability selection (wrapper over the C API in stability_selection.h).

#include <datamunge/stats/stability_selection.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/stability_selection.h>

#include <cstring>
#include <new>

namespace datamunge::stats {

/// @brief Selector trampoline.
namespace {

/// @brief Calls the C++ selector on a copy of the subsample and hands its indices to C.
datamunge_status select_trampoline(datamunge_cmat_f64 predictors, const double* response, double level,
                                   std::size_t** selected, std::size_t* count, void* userdata) {
    return base::guard([&]() -> datamunge_status {
        const auto& select = *static_cast<const StabilitySelector*>(userdata);
        const linalg::DenseMatrix<double> x(predictors.rows, predictors.cols,
            std::vector<double>(predictors.data, predictors.data + predictors.rows * predictors.cols));
        const std::vector<double> y(response, response + predictors.rows);
        const auto chosen = select(x, y, level);
        std::size_t* copy = nullptr;
        if (!chosen.empty()) {
            copy = static_cast<std::size_t*>(datamunge_alloc(chosen.size() * sizeof(std::size_t)));
            if (!copy)
                throw std::bad_alloc();
            std::memcpy(copy, chosen.data(), chosen.size() * sizeof(std::size_t));
        }
        *selected = copy;
        *count = chosen.size();
        return DATAMUNGE_OK;
    });
}

} // namespace

StabilitySelectionResult stability_selection(
    const linalg::DenseMatrix<double>& predictors, const std::vector<double>& response,
    const std::vector<double>& levels, const StabilitySelector& select,
    const StabilitySelectionOptions& options) {
    const datamunge_stats_StabilitySelectionOptions o{options.subsamples, options.sample_fraction,
                                                      options.selection_threshold, options.seed};
    datamunge_stats_StabilitySelectionResult r{};
    base::check(datamunge_stats_stability_selection(
        datamunge_cmat_f64_of(predictors.data().data(), predictors.rows(), predictors.cols()), response.data(),
        response.size(), levels.data(), levels.size(), select ? select_trampoline : nullptr,
        const_cast<StabilitySelector*>(&select), &o, &r));
    struct Release {
        datamunge_stats_StabilitySelectionResult* p;
        ~Release() { datamunge_stats_StabilitySelectionResult_free(p); }
    } release{&r};
    const std::size_t cells = r.level_count * r.features;
    StabilitySelectionResult result;
    result.levels.assign(r.levels, r.levels + r.level_count);
    result.counts = linalg::DenseMatrix<std::uint64_t>(r.level_count, r.features,
                                                       std::vector<std::uint64_t>(r.counts, r.counts + cells));
    result.frequencies = linalg::DenseMatrix<double>(r.level_count, r.features,
                                                     std::vector<double>(r.frequencies, r.frequencies + cells));
    result.maximum_frequency.assign(r.maximum_frequency, r.maximum_frequency + r.features);
    result.stable_features.assign(r.stable_features, r.stable_features + r.stable_count);
    result.sample_size = r.sample_size;
    return result;
}

} // namespace datamunge::stats
