/// @file ziggurat.cpp
/// @brief C++ API over the C Ziggurat sampler (datamunge/algorithms/ziggurat.h).
#include <datamunge/algorithms/ziggurat.h>
#include <datamunge/algorithms/ziggurat.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Raw words from a caller's std::mt19937_64.
datamunge_status engine_next(void* engine, std::uint64_t* out) {
  *out = (*static_cast<std::mt19937_64*>(engine))();
  return DATAMUNGE_OK;
}
} // namespace

ZigguratNormal::ZigguratNormal(std::size_t layers) : n_(layers) {
  double x[257], ratio[256];
  base::check(datamunge_algorithms_ziggurat_tables(layers, x, ratio));
  x_.assign(x, x + n_ + 1);
  ratio_.assign(ratio, ratio + n_);
}

double ZigguratNormal::sample(std::mt19937_64& rng) const { return sample_impl(rng, nullptr); }

double ZigguratNormal::sample_impl(std::mt19937_64& rng, Counters* counts) const {
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  auto source = datamunge_random_source(engine_next, &rng);
  datamunge_algorithms_ZigguratCounters c{};
  if (counts) c = {counts->proposals, counts->fast, counts->wedge, counts->tail, counts->rejected, counts->tail_trials};
  double z = 0;
  base::check(datamunge_algorithms_ziggurat_sample(&t, &source, counts ? &c : nullptr, &z));
  if (counts) *counts = {c.proposals, c.fast, c.wedge, c.tail, c.rejected, c.tail_trials};
  return z;
}

std::vector<double> ZigguratNormal::draw(std::size_t count, std::uint64_t seed, double mean, double sd) const {
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  double* values = nullptr;
  base::check(datamunge_algorithms_ziggurat_draw(&t, count, seed, mean, sd, &values));
  base::CBuffer<double> owned(values);
  return count ? std::vector<double>(values, values + count) : std::vector<double>{};
}

dstruct::DataFrame ZigguratNormal::table() const {
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  std::vector<double> layer(n_), lower(n_), upper(n_), area(n_);
  datamunge_algorithms_ziggurat_table(&t, lower.data(), upper.data(), area.data());
  for (std::size_t i = 0; i < n_; ++i) layer[i] = static_cast<double>(i);
  dstruct::DataFrame out;
  out.add_column("layer", layer);
  out.add_column("outer", std::vector<double>(x_.begin(), x_.begin() + static_cast<std::ptrdiff_t>(n_)));
  out.add_column("inner", std::vector<double>(x_.begin() + 1, x_.end()));
  out.add_column("lower", lower);
  out.add_column("upper", upper);
  out.add_column("rectangle_area", area);
  out.add_column("fast_fraction", ratio_);
  return out;
}

graphics::RPlot ZigguratNormal::plot_envelope(std::size_t stride) const {
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_algorithms_ziggurat_plot_envelope(b.c(), &t, stride));
  }
  return plot;
}

dstruct::DataFrame ZigguratNormal::diagnostics(std::size_t count, std::uint64_t seed) const {
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  datamunge_algorithms_ZigguratDiagnostics d{};
  base::check(datamunge_algorithms_ziggurat_diagnostics(&t, count, seed, &d));
  dstruct::DataFrame out;
  out.add_column("layers", std::vector<double>{d.layers});
  out.add_column("draws", std::vector<double>{d.draws});
  out.add_column("proposals", std::vector<double>{d.proposals});
  out.add_column("fast", std::vector<double>{d.fast});
  out.add_column("wedge", std::vector<double>{d.wedge});
  out.add_column("tail", std::vector<double>{d.tail});
  out.add_column("rejected", std::vector<double>{d.rejected});
  out.add_column("tail_trials", std::vector<double>{d.tail_trials});
  out.add_column("fast_per_proposal", std::vector<double>{d.fast_per_proposal});
  out.add_column("expected_fast_per_proposal", std::vector<double>{d.expected_fast_per_proposal});
  out.add_column("expected_acceptance", std::vector<double>{d.expected_acceptance});
  return out;
}

dstruct::DataFrame ZigguratNormal::simulate_measurements(const dstruct::DataFrame& frame,
                                                        const std::string& mean_column,
                                                        const std::string& se_column, std::size_t count,
                                                        std::uint64_t seed) const {
  base::check(datamunge_algorithms_ziggurat_check_draws(count));
  for (const auto* name : {"mc_mean", "mc_sd", "mc_positive", "normal_positive", "mc_positive_se"})
    if (frame.has_column(name)) throw std::invalid_argument("simulate_measurements: output column exists");
  (void)frame.get_column(mean_column);
  (void)frame.get_column(se_column);
  const datamunge_algorithms_ZigguratTables t{n_, x_.data(), ratio_.data()};
  std::vector<double> means, sds, positive, theoretical, errors;
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_MersenneTwister64_seed(&engine, seed);
  auto source = datamunge_random_MersenneTwister64_source(&engine);
  for (std::size_t r = 0; r < frame.nrows(); ++r) {
    const double mu = frame.double_at(mean_column, r), sd = frame.double_at(se_column, r);
    datamunge_algorithms_ZigguratMeasurement m{};
    base::check(datamunge_algorithms_ziggurat_measure(&t, &source, mu, sd, count, &m));
    means.push_back(m.mc_mean);
    sds.push_back(m.mc_sd);
    positive.push_back(m.mc_positive);
    theoretical.push_back(m.normal_positive);
    errors.push_back(m.mc_positive_se);
  }
  auto out = frame;
  out.add_column("mc_mean", means);
  out.add_column("mc_sd", sds);
  out.add_column("mc_positive", positive);
  out.add_column("normal_positive", theoretical);
  out.add_column("mc_positive_se", errors);
  return out;
}
} // namespace datamunge::algorithms
