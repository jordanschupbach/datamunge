/// @file self_organizing_map.cpp
/// @brief C++ wrappers over the C checked SOM plan and scalar reference trainer (self_organizing_map.h).
#include <cmath>
#include <datamunge/algorithms/self_organizing_map.h>
#include <datamunge/algorithms/self_organizing_map.hpp>
#include <datamunge/base/bridge.hpp>
#include <limits>
#include <stdexcept>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
/// @brief Private invocation-local checked helpers.
namespace {
/// @brief Convert options to the C struct.
datamunge_algorithms_SOMOptions c_options(const SOMOptions& o) {
  return {o.max_samples, o.max_units, o.max_iterations, o.max_elements, o.max_scalar_updates, o.max_trace_entries};
}
/// @brief Convert parameters to the C struct.
datamunge_algorithms_SOMParameters c_params(const SOMParameters& p) {
  return {p.rows, p.cols, p.iterations, p.learning_rate, p.radius, p.seed};
}
/// @brief Admit complete size geometry without arithmetic overflow (ragged-input fallback only).
std::size_t geometry(std::size_t a, std::size_t b, std::size_t cap) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::length_error("SOM: geometry capacity");
  const auto n = a * b;
  if (cap && n > cap)
    throw std::length_error("SOM: complete geometry policy");
  return n;
}
/// @brief Whether every row has length @p dim (the flat C API's precondition).
bool regular(const std::vector<std::vector<double>>& x, std::size_t dim) {
  for (const auto& row : x)
    if (row.size() != dim)
      return false;
  return true;
}
/// @brief The original data validation, reached only for ragged rows (always throws there).
void data_fallback(
    const std::vector<std::vector<double>>& x,
    std::size_t                             dim,
    const SOMOptions&                       o,
    bool                                    empty) {
  if (!dim || (!empty && x.empty()))
    throw std::invalid_argument("SOM: positive nonempty data geometry");
  geometry(x.size(), 1, o.max_samples);
  geometry(x.size(), dim, o.max_elements);
  for (const auto& row : x) {
    if (row.size() != dim)
      throw std::invalid_argument("SOM: ragged input");
    for (double v : row)
      if (!std::isfinite(v))
        throw std::invalid_argument("SOM: finite data required");
  }
}
/// @brief The original codebook validation, reached only for irregular codebooks (always throws there).
void model_fallback(const SelfOrganizingMap& m, const SOMOptions& o) {
  if (!m.rows || !m.cols || !m.dim)
    throw std::invalid_argument("SOM: positive model geometry");
  const auto units = geometry(m.rows, m.cols, o.max_units);
  geometry(units, m.dim, o.max_elements);
  if (m.weights.size() != units)
    throw std::invalid_argument("SOM: codebook units");
  for (const auto& row : m.weights) {
    if (row.size() != m.dim)
      throw std::invalid_argument("SOM: codebook dimension");
    for (double v : row)
      if (!std::isfinite(v))
        throw std::invalid_argument("SOM: finite codebook required");
  }
  throw std::logic_error("SOM: irregular codebook");
}
/// @brief Concatenate rows.
std::vector<double> flatten(const std::vector<std::vector<double>>& x) {
  std::vector<double> flat;
  for (const auto& row : x)
    flat.insert(flat.end(), row.begin(), row.end());
  return flat;
}
/// @brief Flatten a codebook, reproducing the original validation errors for irregular shapes.
std::vector<double> flat_model(const SelfOrganizingMap& m, const SOMOptions& o) {
  const bool overflow = m.cols && m.rows > std::numeric_limits<std::size_t>::max() / m.cols;
  if (overflow || m.weights.size() != m.rows * m.cols || !regular(m.weights, m.dim))
    if (m.rows && m.cols && m.dim)
      model_fallback(m, o);
  return flatten(m.weights);
}
/// @brief Rebuild a row-major codebook.
std::vector<std::vector<double>> grid(const double* p, std::size_t units, std::size_t dim) {
  std::vector<std::vector<double>> out;
  out.reserve(units);
  for (std::size_t k = 0; k < units; ++k)
    out.emplace_back(p + k * dim, p + (k + 1) * dim);
  return out;
}
/// @brief Convert a C codebook.
SelfOrganizingMap model_of(const datamunge_algorithms_SelfOrganizingMap& c) {
  return {c.rows, c.cols, c.dim, grid(c.weights, c.rows * c.cols, c.dim)};
}
/// @brief Validate data shape for the plan/trainer, reproducing the original order for ragged rows.
void plan_shape(const std::vector<std::vector<double>>& data, const SOMParameters& p, const SOMOptions& o) {
  if (data.empty() || regular(data, data.front().size()))
    return;
  if (data.front().empty() || !p.rows || !p.cols || !std::isfinite(p.learning_rate) ||
      p.learning_rate <= 0 || p.learning_rate > 1 || !std::isfinite(p.radius))
    throw std::invalid_argument("SOM: data/controls");
  data_fallback(data, data.front().size(), o, false);
}
/// @brief Run the C trainer and convert the owned result.
SOMRun train(
    const std::vector<std::vector<double>>& data,
    const SOMParameters&                    p,
    const SOMOptions&                       o,
    bool                                    capture) {
  plan_shape(data, p, o);
  const auto                  flat = flatten(data);
  datamunge_algorithms_SOMRun c{};
  base::check(datamunge_algorithms_som_train_run(
      flat.data(), data.size(), data.empty() ? 0 : data.front().size(), c_params(p), c_options(o), capture ? 1 : 0,
      &c));
  struct Free {
    datamunge_algorithms_SOMRun* r;
    ~Free() { datamunge_algorithms_SOMRun_free(r); }
  } guard{&c};
  SOMRun out;
  out.model              = model_of(c.model);
  out.updates            = c.updates;
  out.distance_terms     = c.distance_terms;
  out.coordinate_updates = c.coordinate_updates;
  const auto units = c.model.rows * c.model.cols, entries = units * c.model.dim;
  out.steps.reserve(c.steps_size);
  for (std::size_t t = 0; t < c.steps_size; ++t) {
    const auto& s = c.steps[t];
    SOMStep     step;
    step.iteration     = s.iteration;
    step.sample        = s.sample;
    step.winner        = s.winner;
    step.learning_rate = s.learning_rate;
    step.radius        = s.radius;
    step.before        = grid(c.before + t * entries, units, c.model.dim);
    step.after         = grid(c.after + t * entries, units, c.model.dim);
    step.influence.assign(c.influence + t * units, c.influence + (t + 1) * units);
    out.steps.push_back(std::move(step));
  }
  return out;
}
} // namespace
std::size_t SelfOrganizingMap::index(std::size_t r, std::size_t c) const {
  std::size_t out = 0;
  base::check(datamunge_algorithms_som_index(rows, cols, r, c, &out));
  return out;
}
double som_sq_dist(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size())
    throw std::invalid_argument("SOM: distance dimensions");
  double out = 0;
  base::check(datamunge_algorithms_som_sq_dist(a.data(), b.data(), a.size(), &out));
  return out;
}
std::pair<std::size_t, std::size_t> som_bmu(
    const SelfOrganizingMap&   m,
    const std::vector<double>& x) {
  auto                                         weights = flat_model(m, {});
  const datamunge_algorithms_SelfOrganizingMap c{m.rows, m.cols, m.dim, weights.data()};
  if (x.size() != m.dim) {
    base::check(datamunge_algorithms_som_check_model(&c, c_options({})));
    throw std::invalid_argument("SOM: ragged input");
  }
  std::size_t r = 0, col = 0;
  base::check(datamunge_algorithms_som_bmu(&c, x.data(), &r, &col));
  return {r, col};
}
SOMPlan som_training_plan(
    const std::vector<std::vector<double>>& data,
    const SOMParameters&                    p,
    const SOMOptions&                       o) {
  plan_shape(data, p, o);
  const auto                   flat = flatten(data);
  datamunge_algorithms_SOMPlan c{};
  base::check(datamunge_algorithms_som_training_plan(
      flat.data(), data.size(), data.empty() ? 0 : data.front().size(), c_params(p), c_options(o), &c));
  struct Free {
    datamunge_algorithms_SOMPlan* p;
    ~Free() { datamunge_algorithms_SOMPlan_free(p); }
  } guard{&c};
  SOMPlan out;
  out.initial = model_of(c.initial);
  out.initialization_indices.assign(
      c.initialization_indices, c.initialization_indices + c.initial.rows * c.initial.cols);
  out.sample_indices.assign(c.sample_indices, c.sample_indices + c.iterations);
  out.learning_rates.assign(c.learning_rates, c.learning_rates + c.iterations);
  out.radii.assign(c.radii, c.radii + c.iterations);
  return out;
}
SOMRun som_train_run(
    const std::vector<std::vector<double>>& d,
    const SOMParameters&                    p,
    const SOMOptions&                       o) {
  return train(d, p, o, false);
}
SOMRun som_train_trace(
    const std::vector<std::vector<double>>& d,
    const SOMParameters&                    p,
    const SOMOptions&                       o) {
  return train(d, p, o, true);
}
SelfOrganizingMap som_train(const std::vector<std::vector<double>>& d, const SOMParameters& p) {
  return som_train_run(d, p).model;
}
double som_quantization_error(
    const SelfOrganizingMap&                m,
    const std::vector<std::vector<double>>& data) {
  const SOMOptions                             o;
  auto                                         weights = flat_model(m, o);
  const datamunge_algorithms_SelfOrganizingMap c{m.rows, m.cols, m.dim, weights.data()};
  if (!regular(data, m.dim)) {
    base::check(datamunge_algorithms_som_check_model(&c, c_options(o)));
    data_fallback(data, m.dim, o, true);
  }
  const auto flat = flatten(data);
  double     out  = 0;
  base::check(datamunge_algorithms_som_quantization_error(&c, flat.data(), data.size(), &out));
  return out;
}
SOMExample som_three_blob_example() {
  double inputs[480], centers[6];
  int    labels[240];
  base::check(datamunge_algorithms_som_three_blob_example(inputs, labels, centers));
  SOMExample out;
  out.centers = grid(centers, 3, 2);
  out.inputs  = grid(inputs, 240, 2);
  out.labels.assign(labels, labels + 240);
  return out;
}
} // namespace datamunge::algorithms
