/// @file generators.cpp
/// @brief DataFrame and compatibility adapters for native synthetic datasets.
#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/generators.hpp>

#include "generators_impl.h"

#include <array>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::datasets {
/// @brief Native sample ownership adapters and legacy distribution state.
namespace {

/// @brief Copy one column from the native column-major allocation.
std::vector<double> column(datamunge_mat_f64 values, std::size_t index) {
    if (!values.rows) return {};
    const auto first = datamunge_mat_f64_at(values, 0, index);
    return {first, first + values.rows};
}

/// @brief Adopt a native roll and copy its named columns into an owning DataFrame.
dstruct::DataFrame roll_frame(datamunge_mat_f64 roll) {
    const base::CBuffer<double> owned(roll.data);
    constexpr std::array names{"x", "y", "z", "t", "height", "arc_length"};
    dstruct::DataFrame out;
    for (std::size_t j = 0; j < names.size(); ++j) out.add_column(names[j], column(roll, j));
    return out;
}

/// @brief Adopt native predictors and translate class IDs to the historical string column.
dstruct::DataFrame labelled_frame(datamunge_datasets_ClassificationSample sample) {
    const base::CBuffer<double> features(sample.features.data);
    const base::CBuffer<std::uint8_t> ids(sample.labels.data);
    dstruct::DataFrame out;
    for (std::size_t j = 0; j < sample.features.cols; ++j)
        out.add_column("x" + std::to_string(j + 1), column(sample.features, j));
    std::vector<std::string> labels(sample.labels.size);
    for (std::size_t i = 0; i < labels.size(); ++i) labels[i] = ids.get()[i] == 1 ? "1" : "2";
    out.add_column("class", std::move(labels));
    return out;
}

/// @brief Standard-library draw state for the legacy C++ MT overload.
struct LegacyMt {
    std::mt19937_64 engine;                              ///< Historical raw output stream.
    std::uniform_real_distribution<double> uniform;     ///< Implementation-dependent uniform mapping.
    std::normal_distribution<double> normal;             ///< Implementation-dependent normal mapping.
};

} // namespace

dstruct::DataFrame swiss_roll(std::size_t n, double noise, std::uint64_t seed) {
    datamunge_mat_f64 roll{};
    base::check(datamunge_datasets_swiss_roll(n, noise, seed, &roll));
    return roll_frame(roll);
}

dstruct::DataFrame swiss_roll(std::size_t n, double noise, std::uint64_t seed, SwissRollEngine engine) {
    datamunge_mat_f64 roll{};
    if (engine == SwissRollEngine::Mt19937) {
        LegacyMt source{std::mt19937_64(seed), std::uniform_real_distribution<double>(0, 1),
                        std::normal_distribution<double>(0, 1)};
        const auto uniform = [](void* state, double* value) {
            auto& draw = *static_cast<LegacyMt*>(state);
            return base::guard([&] { *value = draw.uniform(draw.engine); });
        };
        const auto normal = [](void* state, double* value) {
            auto& draw = *static_cast<LegacyMt*>(state);
            return base::guard([&] { *value = draw.normal(draw.engine); });
        };
        base::check(datamunge_datasets_swiss_roll_with_draws(n, noise, uniform, normal, &source, &roll));
    } else {
        if (!std::isfinite(noise) || noise < 0.0)
            throw std::invalid_argument("swiss_roll: finite nonnegative noise required");
        if (engine != SwissRollEngine::Xoshiro) throw std::invalid_argument("swiss_roll: unknown engine");
        base::check(datamunge_datasets_swiss_roll_engine(n, noise, seed, DATAMUNGE_DATASETS_SWISS_ROLL_XOSHIRO, &roll));
    }
    return roll_frame(roll);
}

dstruct::DataFrame twonorm(std::size_t n, std::size_t d, std::uint64_t seed) {
    datamunge_datasets_ClassificationSample sample{};
    base::check(datamunge_datasets_twonorm(n, d, seed, &sample));
    return labelled_frame(sample);
}

dstruct::DataFrame threenorm(std::size_t n, std::size_t d, std::uint64_t seed) {
    datamunge_datasets_ClassificationSample sample{};
    base::check(datamunge_datasets_threenorm(n, d, seed, &sample));
    return labelled_frame(sample);
}

dstruct::DataFrame ringnorm(std::size_t n, std::size_t d, std::uint64_t seed) {
    datamunge_datasets_ClassificationSample sample{};
    base::check(datamunge_datasets_ringnorm(n, d, seed, &sample));
    return labelled_frame(sample);
}

dstruct::DataFrame circle(std::size_t n, std::size_t d, double flip, std::uint64_t seed) {
    datamunge_datasets_ClassificationSample sample{};
    base::check(datamunge_datasets_circle(n, d, flip, seed, &sample));
    return labelled_frame(sample);
}

} // namespace datamunge::datasets
