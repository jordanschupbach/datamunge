/// @file rvm.cpp
/// @brief C++ wrapper over the C relevance vector machine (rvm.h).
#include <datamunge/algorithms/rvm.h>
#include <datamunge/algorithms/rvm.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {

namespace {

/// @brief Borrowed row pointers and lengths of a ragged matrix.
struct Rows {
  std::vector<const double*> data;  ///< Row pointers.
  std::vector<std::size_t>   sizes; ///< Row lengths.
  /// @brief Borrows the rows of @p rows.
  explicit Rows(const std::vector<std::vector<double>>& rows) {
    data.reserve(rows.size());
    sizes.reserve(rows.size());
    for (const auto& r : rows) {
      data.push_back(r.data());
      sizes.push_back(r.size());
    }
  }
};

/// @brief A borrowed C view of @p m whose centers are @p centers.
datamunge_algorithms_RVMModelView view(const RVMModel& m, const Rows& centers) {
  return {centers.data.data(), centers.sizes.data(), m.centers.size(), m.weights.data(), m.weights.size(),
          m.relevant.data(), m.relevant.size(), m.gamma, m.beta, m.num_relevance_vectors};
}

/// @brief The C options of @p o.
datamunge_algorithms_RVMOptions to_c(const RVMOptions& o) {
  return {o.gamma, o.max_iterations, o.prune_threshold, o.tolerance, o.max_samples, o.max_matrix_entries,
          o.max_updates, o.max_trace_entries};
}

/// @brief Trains through C and converts the run.
RVMRun train(const std::vector<std::vector<double>>& x, const std::vector<double>& t, const RVMOptions& o,
             bool capture) {
  const Rows rows(x);
  const auto options = to_c(o);
  datamunge_algorithms_RVMRun c{};
  base::check(datamunge_algorithms_rvm_train(rows.data.data(), rows.sizes.data(), x.size(), t.data(), t.size(),
                                             &options, capture ? 1 : 0, &c));
  /// @brief Releases the C run when this scope ends.
  struct Release {
    datamunge_algorithms_RVMRun* p; ///< Owned run.
    ~Release() { datamunge_algorithms_RVMRun_clear(p); }
  } release{&c};
  const auto n = c.sample_count, d = c.dimension, m = c.basis_size;
  RVMRun out;
  out.model.centers.reserve(n);
  for (std::size_t i = 0; i < n; ++i)
    out.model.centers.emplace_back(c.centers + i * d, c.centers + (i + 1) * d);
  out.model.weights.assign(c.weights, c.weights + m);
  out.model.relevant.assign(c.relevant, c.relevant + n);
  out.model.gamma = c.gamma;
  out.model.beta = c.beta;
  out.model.iterations = c.iterations;
  out.model.num_relevance_vectors = c.num_relevance_vectors;
  out.alpha.assign(c.alpha, c.alpha + m);
  out.covariance.reserve(m);
  for (std::size_t i = 0; i < m; ++i)
    out.covariance.emplace_back(c.covariance + i * m, c.covariance + (i + 1) * m);
  out.posterior_solves = c.posterior_solves;
  out.converged = c.converged != 0;
  out.steps.reserve(c.step_count);
  for (std::size_t s = 0; s < c.step_count; ++s) {
    const auto& cs = c.steps[s];
    RVMStep step;
    step.iteration = cs.iteration;
    step.alpha_before.assign(cs.alpha_before, cs.alpha_before + m);
    step.alpha_after.assign(cs.alpha_after, cs.alpha_after + m);
    step.mean.assign(cs.mean, cs.mean + m);
    step.covariance_diagonal.assign(cs.covariance_diagonal, cs.covariance_diagonal + m);
    step.effective_parameters.assign(cs.effective_parameters, cs.effective_parameters + m);
    step.beta_before = cs.beta_before;
    step.beta_after = cs.beta_after;
    step.squared_error = cs.squared_error;
    step.maximum_log_change = cs.maximum_log_change;
    out.steps.push_back(std::move(step));
  }
  return out;
}

} // namespace

RVMRun rvm_train_run(
    const std::vector<std::vector<double>>& x,
    const std::vector<double>&              t,
    const RVMOptions&                       o) {
  return train(x, t, o, false);
}

RVMRun rvm_train_trace(
    const std::vector<std::vector<double>>& x,
    const std::vector<double>&              t,
    const RVMOptions&                       o) {
  return train(x, t, o, true);
}

RVMModel rvm_train(
    const std::vector<std::vector<double>>& x,
    const std::vector<double>&              t,
    double                                  gamma,
    std::size_t                             iterations,
    double                                  threshold,
    double                                  tolerance) {
  RVMOptions o;
  o.gamma           = gamma;
  o.max_iterations  = iterations;
  o.prune_threshold = threshold;
  o.tolerance       = tolerance;
  return rvm_train_run(x, t, o).model;
}

double rvm_predict(const RVMModel& m, const std::vector<double>& x) {
  const Rows centers(m.centers);
  const auto v = view(m, centers);
  double out = 0;
  base::check(datamunge_algorithms_rvm_predict(&v, x.data(), x.size(), &out));
  return out;
}

RVMPrediction rvm_predictive(const RVMRun& r, const std::vector<double>& x) {
  const Rows centers(r.model.centers), covariance(r.covariance);
  const auto v = view(r.model, centers);
  datamunge_algorithms_RVMPrediction p{};
  base::check(datamunge_algorithms_rvm_predictive(&v, covariance.data.data(), covariance.sizes.data(),
                                                  r.covariance.size(), x.data(), x.size(), &p));
  return {p.mean, p.latent_variance, p.noise_variance, p.variance};
}

RVMExample rvm_sine_example() {
  double inputs[41], targets[41], grid[201], truth[201];
  datamunge_algorithms_rvm_sine_example(inputs, targets, grid, truth);
  RVMExample e;
  for (int i = 0; i <= 40; ++i) {
    e.inputs.push_back({inputs[i]});
    e.targets.push_back(targets[i]);
  }
  for (int i = 0; i <= 200; ++i) {
    e.grid.push_back({grid[i]});
    e.truth.push_back(truth[i]);
  }
  return e;
}

} // namespace datamunge::algorithms
