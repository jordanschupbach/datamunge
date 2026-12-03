/// @file bart.cpp
/// @brief BART wrappers over the C implementation (bart.h).
#include <datamunge/stats/bart.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/bart.hpp>

namespace datamunge::stats {
namespace {
/// @brief Read-only C view of a dense matrix.
/// @param x Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& x) {
    return datamunge_cmat_f64_of(x.data().data(), x.rows(), x.cols());
}
} // namespace

/// @brief Owned C chain and its cached noise draws.
struct BART::Impl {
    base::Handle<datamunge_stats_BART, datamunge_stats_BART_free> chain; ///< Fitted C chain.
    std::vector<double> noise_sd; ///< Residual SD per draw in response units.
};

BART::BART(const linalg::DenseMatrix<double>& x, const std::vector<double>& y, BARTOptions options) {
    datamunge_stats_BARTOptions c{options.num_trees, options.warmup, options.draws, options.min_leaf,
                                  options.max_depth, options.max_cutpoints, options.split_base, options.split_power,
                                  options.leaf_shrinkage, options.noise_prior_df, options.noise_prior_quantile,
                                  options.fixed_noise_sd ? 1 : 0, options.fixed_noise_sd.value_or(0.0), options.seed};
    auto impl = std::make_shared<Impl>();
    datamunge_stats_BART* chain = nullptr;
    base::check(datamunge_stats_BART_fit(view(x), y.data(), y.size(), &c, &chain));
    impl->chain.reset(chain);
    const double* sd = datamunge_stats_BART_noise_sd_draws(chain);
    impl->noise_sd.assign(sd, sd + datamunge_stats_BART_draws(chain));
    state_ = std::move(impl);
}

std::vector<double> BART::predict(const linalg::DenseMatrix<double>& x) const {
    std::vector<double> result(x.rows());
    base::check(datamunge_stats_BART_predict(state_->chain.get(), view(x), result.data()));
    return result;
}

linalg::DenseMatrix<double> BART::posterior_draws(const linalg::DenseMatrix<double>& x) const {
    const auto* chain = state_->chain.get();
    // Validate (and reject oversized requests) before allocating the result.
    base::check(datamunge_stats_BART_posterior_draws(chain, view(x), nullptr));
    linalg::DenseMatrix<double> result(datamunge_stats_BART_draws(chain), x.rows());
    base::check(datamunge_stats_BART_posterior_draws(chain, view(x), result.data().data()));
    return result;
}

BARTPrediction BART::predict_interval(const linalg::DenseMatrix<double>& x, double level,
                                     BARTPredictionTarget target, std::uint64_t seed) const {
    BARTPrediction result;
    result.mean.resize(x.rows());
    result.lower.resize(x.rows());
    result.upper.resize(x.rows());
    base::check(datamunge_stats_BART_predict_interval(state_->chain.get(), view(x), level,
                                                      static_cast<datamunge_stats_BARTPredictionTarget>(target), seed,
                                                      result.mean.data(), result.lower.data(), result.upper.data()));
    return result;
}

const std::vector<double>& BART::noise_sd_draws() const noexcept { return state_->noise_sd; }

std::vector<std::vector<std::size_t>> BART::tree_leaf_counts() const {
    const auto* chain = state_->chain.get();
    const std::size_t draws = datamunge_stats_BART_draws(chain), trees = datamunge_stats_BART_trees(chain);
    std::vector<std::size_t> flat(draws * trees);
    datamunge_stats_BART_tree_leaf_counts(chain, flat.data());
    std::vector<std::vector<std::size_t>> out(draws);
    for (std::size_t d = 0; d < draws; ++d) out[d].assign(flat.begin() + d * trees, flat.begin() + (d + 1) * trees);
    return out;
}

linalg::DenseMatrix<double> BART::variable_split_counts() const {
    const auto* chain = state_->chain.get();
    linalg::DenseMatrix<double> out(datamunge_stats_BART_draws(chain), datamunge_stats_BART_features(chain), 0.0);
    datamunge_stats_BART_variable_split_counts(chain, out.data().data());
    return out;
}

double BART::structure_acceptance_rate() const noexcept {
    return datamunge_stats_BART_structure_acceptance_rate(state_->chain.get());
}

} // namespace datamunge::stats
