/// @file moead_examples.cpp
/// @brief ZDT1 objective, analytic reference and decomposition illustration (wrapper over
///        datamunge/optim/moead_examples.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/moead.hpp>
#include <datamunge/optim/moead_examples.h>
namespace datamunge::optim {
ZDT1Objective::ZDT1Objective(std::size_t n) : variables_(n) {
  datamunge_optim_ZDT1Objective f;
  base::check(datamunge_optim_ZDT1Objective_init(&f, n));
}
std::vector<double> ZDT1Objective::evaluate(const std::vector<double>& x) {
  datamunge_optim_ZDT1Objective f{};
  f.variables = variables_;
  std::vector<double> out(2);
  base::check(datamunge_optim_ZDT1Objective_evaluate(&f, x.data(), x.size(), out.data()));
  return out;
}
ZDT1FrontSummary zdt1_front_summary(const std::vector<ParetoPoint>& front) {
  std::vector<const double*> objectives;
  std::vector<std::size_t>   sizes;
  objectives.reserve(front.size());
  sizes.reserve(front.size());
  for (const auto& p : front) {
    objectives.push_back(p.objectives.data());
    sizes.push_back(p.objectives.size());
  }
  datamunge_optim_ZDT1FrontSummary s{};
  base::check(datamunge_optim_zdt1_front_summary(objectives.data(), sizes.data(), front.size(), &s));
  return {s.points, s.min_f1, s.max_f1, s.mean_gap, s.max_gap};
}
std::vector<ParetoPoint> zdt1_front(std::size_t n) {
  double* p = nullptr;
  base::check(datamunge_optim_zdt1_front(n, &p));
  const base::CBuffer<double> owned(p);
  std::vector<ParetoPoint>    out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.push_back({{}, {p[2 * i], p[2 * i + 1]}});
  return out;
}
std::vector<MOEADDiscreteChoice> moead_original_choices() {
  datamunge_optim_MOEADDiscreteChoice c[DATAMUNGE_OPTIM_MOEAD_ORIGINAL_CHOICES];
  datamunge_optim_moead_original_choices(c);
  std::vector<MOEADDiscreteChoice> out;
  for (const auto& k : c)
    out.push_back({{k.weight[0], k.weight[1]}, {k.objectives[0], k.objectives[1]}, k.score});
  return out;
}
} // namespace datamunge::optim
