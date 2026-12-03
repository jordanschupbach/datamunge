/// @file
/// @brief iterated_lin_kernighan wrapper over the C implementation (iterated_lin_kernighan.h).

#include <datamunge/optim/iterated_lin_kernighan.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/iterated_lin_kernighan.hpp>

#include <utility>

namespace datamunge::optim {

LinKernighanResult iterated_lin_kernighan(const std::vector<std::vector<double>>& distances,
                                          std::vector<std::size_t> initial,
                                          const LinKernighanOptions& options) {
  std::vector<const double*> rows;
  std::vector<std::size_t> sizes;
  rows.reserve(distances.size());
  sizes.reserve(distances.size());
  for (const auto& row : distances) {
    rows.push_back(row.data());
    sizes.push_back(row.size());
  }
  const datamunge_optim_LinKernighanOptions c_options{options.evaluations, options.seed, options.max_depth,
                                                      options.candidate_limit};
  datamunge_optim_LinKernighanResult c_result{};
  base::check(datamunge_optim_iterated_lin_kernighan(rows.data(), sizes.data(), rows.size(), initial.data(),
                                                     initial.size(), &c_options, &c_result));
  const base::CBuffer<std::size_t> tour(c_result.tour);
  LinKernighanResult result{std::vector<std::size_t>(c_result.tour, c_result.tour + c_result.size), c_result.length,
                            c_result.evaluations, c_result.kicks, c_result.deepest_improvement};
  return result;
}

} // namespace datamunge::optim
