/// @file mean_shift.cpp
/// @brief C++ API over the C implementation (datamunge/stats/mean_shift.h).

#include <datamunge/stats/mean_shift.h>
#include <datamunge/stats/mean_shift.hpp>

#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {

MeanShiftFit fit_mean_shift(const linalg::DenseMatrix<double>& observations, double bandwidth,
                            const MeanShiftOptions& options) {
  const datamunge_stats_MeanShiftOptions c{options.max_iterations, options.tolerance, options.merge_tolerance};
  struct Owner {
    datamunge_stats_MeanShiftFit fit{};
    ~Owner() { datamunge_stats_MeanShiftFit_free(&fit); }
  } owner;
  base::check(datamunge_stats_fit_mean_shift(
      datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()), bandwidth, &c,
      &owner.fit));
  const auto& f = owner.fit;
  MeanShiftFit fit;
  fit.modes = linalg::DenseMatrix<double>(f.mode_count, f.dimension);
  for (std::size_t i = 0; i < f.mode_count; ++i)
    for (std::size_t j = 0; j < f.dimension; ++j) fit.modes(i, j) = f.modes[i * f.dimension + j];
  fit.log_density.assign(f.log_density, f.log_density + f.mode_count);
  fit.labels.assign(f.labels, f.labels + f.n);
  fit.converged.assign(f.converged, f.converged + f.n);
  fit.iterations.assign(f.iterations, f.iterations + f.n);
  return fit;
}

} // namespace datamunge::stats
