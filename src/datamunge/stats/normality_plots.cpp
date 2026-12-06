/// @file normality_plots.cpp
/// @brief C++ value adapters and sampling for native normal Q-Q envelopes.
#include <datamunge/stats/normality_plots.hpp>
#include <datamunge/stats/normality_plots.h>

#include "../plot/detail/builder.hpp"

#include <random>

namespace datamunge::stats {
/// @brief Compatibility adapters for the C++ envelope API.
namespace {

/// @brief Holds the original standard-library normal stream for one envelope.
struct Sampler {
  std::mt19937_64 engine;                    ///< Original seeded engine.
  std::normal_distribution<double> normal;  ///< Original distribution and spare draw.
};

/// @brief Fills a simulated sample with the C++ normal stream.
/// @param values Output buffer.
/// @param n Number of observations.
/// @param context Borrowed Sampler.
/// @return DATAMUNGE_OK, or the status of a captured exception.
datamunge_status simulate(double* values, size_t n, void* context) noexcept {
  return base::guard([&] {
    auto& sampler = *static_cast<Sampler*>(context);
    for (size_t i = 0; i < n; ++i)
      values[i] = sampler.normal(sampler.engine);
  });
}

/// @brief Owns the native envelope until C++ has copied its arrays.
struct NativeEnvelope {
  datamunge_stats_NormalQqEnvelope value{}; ///< Native envelope.

  /// @brief Releases native arrays.
  ~NativeEnvelope() { datamunge_stats_NormalQqEnvelope_clear(&value); }
};

} // namespace

NormalQqEnvelope normal_qq_envelope(const std::vector<double>& sample, double confidence, std::size_t simulations,
                                    std::uint64_t seed) {
  Sampler sampler{std::mt19937_64(seed), {}};
  NativeEnvelope native;
  base::check(datamunge_stats_normal_qq_envelope(base::cview(sample), confidence, simulations, seed,
      simulate, &sampler, &native.value));
  const auto& fit = native.value;
  return {{fit.theoretical, fit.theoretical + fit.size}, {fit.sample, fit.sample + fit.size},
          {fit.lower, fit.lower + fit.size}, {fit.upper, fit.upper + fit.size},
          fit.pointwise_level, fit.outside, fit.coverage};
}

graphics::RPlot plot_normality(const std::vector<double>& sample, double confidence, std::size_t simulations,
                                std::uint64_t seed) {
  Sampler sampler{std::mt19937_64(seed), {}};
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder builder(plot);
    base::check(datamunge_stats_plot_normality(builder.c(), base::cview(sample), confidence, simulations,
        seed, simulate, &sampler));
  }
  return plot;
}

} // namespace datamunge::stats
