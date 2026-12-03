/// @file structured_svm.cpp
/// @brief C++ wrapper over the C loss-augmented subgradient trainer (structured_svm.h).
#include <datamunge/algorithms/structured_svm.h>
#include <datamunge/algorithms/structured_svm.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed row pointers and lengths of nested vectors.
struct Rows {
  std::vector<const double*> rows;
  std::vector<std::size_t>   sizes;
  explicit Rows(const std::vector<std::vector<double>>& x) {
    rows.reserve(x.size());
    sizes.reserve(x.size());
    for (const auto& row : x) {
      rows.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
  datamunge_algorithms_StructuredSVMRows view() const { return {rows.data(), sizes.data(), rows.size()}; }
};
/// @brief Borrowed C view of a model.
struct ModelView {
  Rows                                        weights;
  datamunge_algorithms_StructuredSVMModelView view;
  explicit ModelView(const StructuredSVMModel& m)
      : weights(m.weights), view{weights.view(), m.num_classes, m.dim} {}
};
/// @brief Copy a C objective.
StructuredSVMObjective objective(const datamunge_algorithms_StructuredSVMObjective& o) {
  return {o.regularizer, o.mean_hinge, o.value, o.correct, o.violations};
}
/// @brief Rows of a flat K x (dim + 1) weight block.
std::vector<std::vector<double>> weights(const double* w, std::size_t k, std::size_t width) {
  std::vector<std::vector<double>> out;
  out.reserve(k);
  for (std::size_t c = 0; c < k; ++c) out.emplace_back(w + c * width, w + (c + 1) * width);
  return out;
}
/// @brief Run the C trainer and convert its owned result.
StructuredSVMRun run(
    const std::vector<std::vector<double>>& X,
    const std::vector<int>&                 y,
    std::size_t                             k,
    const StructuredSVMParameters&          p,
    const StructuredSVMOptions&             o,
    bool                                    capture) {
  const Rows                                         rows(X);
  const datamunge_algorithms_StructuredSVMParameters cp{p.lambda, p.epochs, p.seed};
  const datamunge_algorithms_StructuredSVMOptions    co{
      o.max_model_values, o.max_updates, o.max_selected_operations, o.max_history_values};
  datamunge_algorithms_StructuredSVMRun c{};
  base::check(capture ? datamunge_algorithms_structured_svm_trace(rows.view(), y.data(), y.size(), k, &cp, &co, &c)
                      : datamunge_algorithms_structured_svm_run(rows.view(), y.data(), y.size(), k, &cp, &co, &c));
  struct Guard {
    datamunge_algorithms_StructuredSVMRun* p;
    ~Guard() { datamunge_algorithms_StructuredSVMRun_free(p); }
  } guard{&c};
  const auto       width = c.dim + 1;
  StructuredSVMRun r;
  r.model.num_classes    = c.num_classes;
  r.model.dim            = c.dim;
  r.model.weights        = weights(c.weights, c.num_classes, width);
  r.updates              = c.updates;
  r.score_terms          = c.score_terms;
  r.shrink_assignments   = c.shrink_assignments;
  r.hinge_assignments    = c.hinge_assignments;
  r.objective_norm_terms = c.objective_norm_terms;
  r.epochs.reserve(c.epoch_count);
  for (std::size_t e = 0; e < c.epoch_count; ++e)
    r.epochs.push_back({c.epochs[e].epoch, c.epochs[e].updates, objective(c.epochs[e].objective)});
  r.steps.reserve(c.step_count);
  for (std::size_t s = 0; s < c.step_count; ++s) {
    const auto& t = c.steps[s];
    r.steps.push_back({t.iteration, t.example, t.truth, t.violator, t.rate, t.shrink, t.hinge_before,
                       weights(t.after, c.num_classes, width)});
  }
  return r;
}
} // namespace
double StructuredSVMModel::score(std::size_t c, const std::vector<double>& x) const {
  const ModelView m(*this);
  double          out = 0;
  base::check(datamunge_algorithms_StructuredSVMModel_score(&m.view, c, x.data(), x.size(), &out));
  return out;
}
StructuredSVMRun structured_svm_run(
    const std::vector<std::vector<double>>& X,
    const std::vector<int>&                 y,
    std::size_t                             k,
    const StructuredSVMParameters&          p,
    const StructuredSVMOptions&             o) {
  return run(X, y, k, p, o, false);
}
StructuredSVMRun structured_svm_trace(
    const std::vector<std::vector<double>>& X,
    const std::vector<int>&                 y,
    std::size_t                             k,
    const StructuredSVMParameters&          p,
    const StructuredSVMOptions&             o) {
  return run(X, y, k, p, o, true);
}
StructuredSVMModel structured_svm_train(
    const std::vector<std::vector<double>>& X,
    const std::vector<int>&                 y,
    std::size_t                             k,
    const StructuredSVMParameters&          p) {
  return structured_svm_run(X, y, k, p).model;
}
std::size_t structured_svm_predict(const StructuredSVMModel& m, const std::vector<double>& x) {
  const ModelView v(m);
  std::size_t     out = 0;
  base::check(datamunge_algorithms_structured_svm_predict(&v.view, x.data(), x.size(), &out));
  return out;
}
StructuredSVMObjective structured_svm_objective(
    const StructuredSVMModel&               m,
    const std::vector<std::vector<double>>& X,
    const std::vector<int>&                 y,
    double                                  lambda) {
  const ModelView                             v(m);
  const Rows                                  rows(X);
  datamunge_algorithms_StructuredSVMObjective out{};
  base::check(datamunge_algorithms_structured_svm_objective(&v.view, rows.view(), y.data(), y.size(), lambda, &out));
  return objective(out);
}
} // namespace datamunge::algorithms
