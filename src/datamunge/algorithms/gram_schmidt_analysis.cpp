/// @file gram_schmidt_analysis.cpp
/// @brief Gram-Schmidt score plot (wrapper over datamunge/algorithms/gram_schmidt_analysis.h).
#include <datamunge/algorithms/gram_schmidt_analysis.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
graphics::RPlot gram_schmidt_scores_plot(const GramSchmidtRun& run, const std::vector<std::string>& labels) {
  const graphics::detail::TextArray l(labels);
  const std::vector<double>         none;
  const auto&                       q1 = run.basis.size() > 0 ? run.basis[0] : none;
  const auto&                       q2 = run.basis.size() > 1 ? run.basis[1] : none;
  auto                              p  = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_gram_schmidt_scores_plot(b.c(), q1.data(), q1.size(), q2.data(), q2.size(),
                                                              run.basis.size(), l.data(), l.size()));
  }
  return p;
}
} // namespace datamunge::algorithms
