/// @file heterogeneity.cpp
/// @brief C++ wrappers for subgroup effects and the linear projection of CATE.

#include <datamunge/causal/heterogeneity.h>
#include <datamunge/causal/heterogeneity.hpp>

#include <datamunge/base/bridge.hpp>
#include <memory>

namespace datamunge::causal {

std::vector<double> aipw_pseudo_outcomes(const AipwResult& fit) {
  std::vector<double> out(fit.influence.size());
  base::check(datamunge_causal_aipw_pseudo_outcomes(fit.ate, base::cview(fit.influence), base::view(out)));
  return out;
}

std::vector<SubgroupEffect> subgroup_effects(const std::vector<double>& pseudo_outcome, const std::vector<std::string>& group,
                                             double confidence) {
  std::vector<datamunge_text> labels;
  labels.reserve(group.size());
  for (const auto& s : group) labels.push_back(base::text(s));
  datamunge_causal_SubgroupEffect* native = nullptr;
  std::size_t count = 0;
  base::check(datamunge_causal_subgroup_effects(base::cview(pseudo_outcome), labels.data(), labels.size(), confidence,
                                              &native, &count));
  const auto release = [count](datamunge_causal_SubgroupEffect* p) { datamunge_causal_SubgroupEffect_array_free(p, count); };
  const std::unique_ptr<datamunge_causal_SubgroupEffect, decltype(release)> owned(native, release);
  std::vector<SubgroupEffect> groups;
  groups.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& s = native[i];
    groups.push_back({std::string(s.group.data, s.group.size), s.size, s.estimate, s.standard_error, s.lower, s.upper});
  }
  return groups;
}

LinearCate best_linear_projection(const std::vector<double>& pseudo_outcome, const linalg::DenseMatrix<double>& covariates,
                                  double confidence) {
  datamunge_causal_LinearCate result{};
  base::check(datamunge_causal_best_linear_projection(base::cview(pseudo_outcome),
      datamunge_cmat_f64_of(covariates.data().data(), covariates.rows(), covariates.cols()), confidence, &result));
  const base::Handle<datamunge_causal_LinearCate, datamunge_causal_LinearCate_free> owned(&result);
  const auto p = result.n_coefficients, n = result.n_cases;
  return {{result.coefficients, result.coefficients + p}, {result.standard_errors, result.standard_errors + p},
          {result.cate, result.cate + n}, {result.cate_lower, result.cate_lower + n},
          {result.cate_upper, result.cate_upper + n}};
}

} // namespace datamunge::causal
