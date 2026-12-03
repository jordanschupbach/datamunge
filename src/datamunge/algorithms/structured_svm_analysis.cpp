/// @file structured_svm_analysis.cpp
/// @brief C++ API over the C cohort and decision-grid helpers (structured_svm_analysis.h).
#include <datamunge/algorithms/structured_svm_analysis.h>
#include <datamunge/algorithms/structured_svm_analysis.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
StructuredSVMCohort structured_svm_example_cohort(std::size_t per_class, std::uint64_t seed) {
  datamunge_algorithms_StructuredSVMCohort c{};
  base::check(datamunge_algorithms_structured_svm_example_cohort(per_class, seed, &c));
  struct Owner {
    datamunge_algorithms_StructuredSVMCohort* p;
    ~Owner() { datamunge_algorithms_StructuredSVMCohort_free(p); }
  } owner{&c};
  StructuredSVMCohort r;
  r.features.reserve(c.rows);
  for (std::size_t i = 0; i < c.rows; ++i) r.features.push_back({c.features[2 * i], c.features[2 * i + 1]});
  r.labels.assign(c.labels, c.labels + c.rows);
  return r;
}
StructuredSVMRegions structured_svm_regions(
    const StructuredSVMModel& model,
    double                    low,
    double                    high,
    std::size_t               points) {
  std::vector<const double*> rows;
  std::vector<std::size_t>   sizes;
  rows.reserve(model.weights.size());
  sizes.reserve(model.weights.size());
  for (const auto& w : model.weights) {
    rows.push_back(w.data());
    sizes.push_back(w.size());
  }
  const datamunge_algorithms_StructuredSVMModelView view{
      {rows.data(), sizes.data(), rows.size()}, model.num_classes, model.dim};
  datamunge_algorithms_StructuredSVMRegions c{};
  base::check(datamunge_algorithms_structured_svm_regions(&view, low, high, points, &c));
  struct Owner {
    datamunge_algorithms_StructuredSVMRegions* p;
    ~Owner() { datamunge_algorithms_StructuredSVMRegions_free(p); }
  } owner{&c};
  StructuredSVMRegions r;
  r.x.resize(c.num_classes);
  r.y.resize(c.num_classes);
  std::size_t at = 0;
  for (std::size_t k = 0; k < c.num_classes; ++k) {
    r.x[k].assign(c.x + at, c.x + at + c.counts[k]);
    r.y[k].assign(c.y + at, c.y + at + c.counts[k]);
    at += c.counts[k];
  }
  return r;
}
} // namespace datamunge::algorithms
