/// @file coefficient_function_plots.cpp
/// @brief Bootstrap bands and coefficient-function plots (wrapper over coefficient_function_plots.h).

#include <datamunge/fda/coefficient_function_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/coefficient_function_plots.h>

#include "../plot/detail/builder.hpp"

#include <stdexcept>
#include <string_view>

namespace datamunge::fda {

namespace {

/// @brief The refit callback and the last refit's values (handed to C until the next call).
struct RefitContext {
  const std::function<std::vector<double>(const std::vector<std::size_t>&)>* refit;
  std::vector<std::size_t> rows;
  std::vector<double> last;
};

/// @brief Runs one refit. A std::invalid_argument naming bootstrap_function_band and any
///        non-std exception stop the bootstrap; other std::exceptions skip the refit.
datamunge_status refit_trampoline(void* user, const std::size_t* rows, std::size_t n, const double** values,
                                  std::size_t* m, bool* failed) {
  auto& ctx = *static_cast<RefitContext*>(user);
  return base::guard([&] {
    try {
      ctx.rows.assign(rows, rows + n);
      ctx.last = (*ctx.refit)(ctx.rows);
      *values = ctx.last.data();
      *m = ctx.last.size();
    } catch (const std::invalid_argument& e) {
      if (std::string_view(e.what()).starts_with("bootstrap_function_band")) throw;
      *failed = true;
    } catch (const std::exception&) {
      *failed = true;
    }
  });
}

} // namespace

FunctionBand bootstrap_function_band(std::size_t n, const std::function<std::vector<double>(const std::vector<std::size_t>&)>& refit,
                                     std::size_t replicates, double level, std::uint64_t seed) {
  RefitContext ctx{&refit, {}, {}};
  datamunge_fda_FunctionBand c{};
  base::check(datamunge_fda_bootstrap_function_band(n, refit_trampoline, &ctx, replicates, level, seed, &c));
  const base::CBuffer<double> lower(c.lower), upper(c.upper);
  FunctionBand band;
  band.lower.assign(c.lower, c.lower + c.n);
  band.upper.assign(c.upper, c.upper + c.n);
  band.level = c.level;
  band.replicates = c.replicates;
  band.failures = c.failures;
  return band;
}

graphics::RPlot plot_coefficient_function(const std::vector<double>& t, const std::vector<double>& est, const FunctionBand& band,
                                          const std::vector<double>& truth, const std::string& title) {
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_fda_plot_coefficient_function(b.c(), t.data(), t.size(), est.data(), est.size(), band.lower.data(),
                                                      band.lower.size(), band.upper.data(), band.upper.size(), band.level,
                                                      truth.data(), truth.size(), base::text(title)));
  return plot;
}

} // namespace datamunge::fda
