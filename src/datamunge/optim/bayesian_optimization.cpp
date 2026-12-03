/// @file bayesian_optimization.cpp
/// @brief BayesianOptimization wrapper over the C implementation (bayesian_optimization.h).
#include <datamunge/optim/bayesian_optimization.h>

#include <datamunge/optim/bayesian_optimization.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {
/// @brief Surrogate adapter for the C loop.
namespace {

/// @brief Exposes a BayesianSurrogate as C callbacks, mirroring the observation history.
class SurrogateBridge {
 public:
  /// @brief Borrows @p surrogate for one run.
  explicit SurrogateBridge(BayesianSurrogate& surrogate) : surrogate_(surrogate) {}
  /// @brief The C callback table.
  datamunge_optim_BayesianSurrogate table() noexcept { return {this, &fit, &acquisition}; }

 private:
  static datamunge_status fit(
      void*         self,
      const double* points,
      std::size_t   count,
      std::size_t   dimension,
      const double* values) {
    auto& b = *static_cast<SurrogateBridge*>(self);
    return base::guard([&] {
      // The C loop only appends observations: extend the mirrored history.
      if (b.points_.size() > count)
        b.points_.clear();
      for (std::size_t i = b.points_.size(); i < count; ++i)
        b.points_.emplace_back(points + i * dimension, points + (i + 1) * dimension);
      b.values_.assign(values, values + count);
      b.surrogate_.fit(b.points_, b.values_);
    });
  }
  static datamunge_status acquisition(
      void*         self,
      const double* point,
      std::size_t   dimension,
      double        incumbent,
      double*       value) {
    auto& b = *static_cast<SurrogateBridge*>(self);
    return base::guard([&] {
      b.point_.assign(point, point + dimension);
      *value = b.surrogate_.acquisition(b.point_, incumbent);
    });
  }

  BayesianSurrogate&               surrogate_; ///< Borrowed model.
  std::vector<std::vector<double>> points_;    ///< Observed points so far.
  std::vector<double>              values_;    ///< Observed values so far.
  std::vector<double>              point_;     ///< Candidate passed to acquisition().
};

/// @brief C settings from the C++ ones.
datamunge_optim_BayesianOptimizationOptions c_options(
    const BayesianOptimizationOptions& o) noexcept {
  return {o.initial_samples, o.max_iterations, o.seed, o.candidates, o.refine_iterations};
}

} // namespace

BayesianOptimization::BayesianOptimization(BayesianOptimizationOptions options)
    : options_(options) {}

BayesianOptimizationResult BayesianOptimization::run(
    ArbitraryFunction&         function,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    BayesianSurrogate&         surrogate) const {
  const auto                                 options = c_options(options_);
  detail::FunctionBridge                     bridge;
  const auto                                 table = bridge.arbitrary(function);
  SurrogateBridge                            model(surrogate);
  const auto                                 model_table = model.table();
  datamunge_optim_BayesianOptimizationResult c{};
  base::check(datamunge_optim_BayesianOptimization_run(
      &options, &table, lower.data(), lower.size(), upper.data(), upper.size(), &model_table, &c));
  struct Release {
    datamunge_optim_BayesianOptimizationResult* r;
    ~Release() { datamunge_optim_BayesianOptimizationResult_free(r); }
  } release{&c};
  const std::size_t          d = c.dimension;
  BayesianOptimizationResult r;
  r.best_point.assign(c.best_point, c.best_point + d);
  r.best_value = c.best_value;
  r.points.reserve(c.count);
  for (std::size_t i = 0; i < c.count; ++i)
    r.points.emplace_back(c.points + i * d, c.points + (i + 1) * d);
  r.values.assign(c.values, c.values + c.count);
  r.best_values.assign(c.best_values, c.best_values + c.count);
  r.acquisition_values.assign(c.acquisition_values, c.acquisition_values + c.acquisition_count);
  return r;
}

double BayesianOptimization::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower,
    const std::vector<double>& upper,
    BayesianSurrogate&         surrogate) const {
  const auto             options = c_options(options_);
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  SurrogateBridge        model(surrogate);
  const auto             model_table = model.table();
  double                 value       = 0.0;
  base::check(datamunge_optim_BayesianOptimization_optimize(
      &options,
      &table,
      coordinates.data(),
      coordinates.size(),
      lower.data(),
      lower.size(),
      upper.data(),
      upper.size(),
      &model_table,
      &value));
  return value;
}

} // namespace datamunge::optim
