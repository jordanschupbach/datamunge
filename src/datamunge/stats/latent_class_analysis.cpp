/// @file latent_class_analysis.cpp
/// @brief Latent class analysis (wrapper over the C API in latent_class_analysis.h).

#include <datamunge/stats/latent_class_analysis.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/latent_class_analysis.h>

namespace datamunge::stats {

LatentClassFit fit_latent_class_analysis(const linalg::DenseMatrix<std::int32_t>& responses,
    const std::vector<std::size_t>& levels, const LatentClassOptions& options) {
    const datamunge_stats_LatentClassOptions o{options.classes, options.starts, options.max_iterations,
                                               options.relative_tolerance, options.seed};
    datamunge_stats_LatentClassFit c{};
    base::check(datamunge_stats_fit_latent_class_analysis(
        datamunge_cmat_i32_of(responses.data().data(), responses.rows(), responses.cols()), levels.data(),
        levels.size(), &o, &c));
    struct Release {
        datamunge_stats_LatentClassFit* p;
        ~Release() { datamunge_stats_LatentClassFit_clear(p); }
    } release{&c};
    LatentClassFit result{std::vector<double>(c.class_probabilities, c.class_probabilities + c.classes), {},
                          linalg::DenseMatrix<double>(c.rows, c.classes,
                                                      std::vector<double>(c.posterior, c.posterior + c.rows * c.classes)),
                          c.log_likelihood, c.iterations, c.converged != 0};
    result.item_probabilities.reserve(levels.size());
    const double* block = c.item_probabilities;
    for (const auto count : levels) {
        result.item_probabilities.emplace_back(c.classes, count,
                                               std::vector<double>(block, block + c.classes * count));
        block += c.classes * count;
    }
    return result;
}

} // namespace datamunge::stats
