/// @file fem1d.cpp
/// @brief P1 interval solves (wrapper over datamunge/fem/fem1d.h).
#include <datamunge/fem/fem1d.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/fem/fem1d.h>

#include <stdexcept>
#include <type_traits>

namespace datamunge::fem {

static_assert(static_cast<int>(BCType::Dirichlet) == DATAMUNGE_FEM_BCTYPE_DIRICHLET);
static_assert(static_cast<int>(BCType::Neumann) == DATAMUNGE_FEM_BCTYPE_NEUMANN);
static_assert(static_cast<int>(BCType::Robin) == DATAMUNGE_FEM_BCTYPE_ROBIN);

namespace {
/// @brief C source callback over ScalarField1D::evaluate (exceptions cross via base::guard).
datamunge_status call(void* self, double x, double* out) {
  return base::guard([&] { *out = static_cast<ScalarField1D*>(self)->evaluate(x); });
}
/// @brief C copy of a boundary condition.
datamunge_fem_BoundaryCondition1D bc(const BoundaryCondition1D& b) {
  return {static_cast<datamunge_fem_BCType>(b.type), b.value, b.robin_coefficient};
}
/// @brief Frees library-allocated arrays on scope exit.
struct Owned {
  double* p{nullptr}; ///< Owned array.
  ~Owned() { datamunge_free(p); }
};
/// @brief Resolves a built-in source, keeping the C++ message for unknown names.
datamunge_fem_BuiltinSource1D builtin(const std::string& source, const std::vector<double>& params) {
  datamunge_fem_BuiltinSource1D s{};
  if (datamunge_fem_builtin_source1d(source.data(), source.size(), params.data(), params.size(), &s) != DATAMUNGE_OK)
    throw std::invalid_argument("FEM1D: unknown source '" + source + "'");
  return s;
}
} // namespace

FEM1DResult FEM1D::solve(
    const Mesh1D&              mesh,
    const std::vector<double>& p,
    const std::vector<double>& q,
    ScalarField1D&             f,
    const BoundaryCondition1D& left,
    const BoundaryCondition1D& right) {
  const auto l = bc(left), r = bc(right);
  FEM1DResult result;
  result.nodes = mesh.nodes;
  Owned u;
  base::check(datamunge_fem_fem1d_solve(mesh.nodes.data(), mesh.nodes.size(), p.data(), p.size(), q.data(),
                                        q.size(), &call, &f, &l, &r, &u.p));
  result.u.assign(u.p, u.p + mesh.nodes.size());
  return result;
}

FEM1DResult FEM1D::solve_builtin(
    const Mesh1D&              mesh,
    const std::vector<double>& p,
    const std::vector<double>& q,
    const std::string&         source,
    const std::vector<double>& source_params,
    const BoundaryCondition1D& left,
    const BoundaryCondition1D& right) {
  auto       s = builtin(source, source_params);
  const auto l = bc(left), r = bc(right);
  FEM1DResult result;
  result.nodes = mesh.nodes;
  Owned u;
  base::check(datamunge_fem_fem1d_solve(mesh.nodes.data(), mesh.nodes.size(), p.data(), p.size(), q.data(),
                                        q.size(), &datamunge_fem_builtin_source1d_evaluate, &s, &l, &r, &u.p));
  result.u.assign(u.p, u.p + mesh.nodes.size());
  return result;
}

namespace {
/// @brief Shared transient call for any C source callback.
FEM1DTimeSeries transient(const Mesh1D& mesh, const std::vector<double>& p, const std::vector<double>& q,
                          datamunge_fem_ScalarField1DFn fn, void* self, const BoundaryCondition1D& left,
                          const BoundaryCondition1D& right, const std::vector<double>& u0, double t_end,
                          double dt) {
  const auto  l = bc(left), r = bc(right);
  const auto  n = mesh.nodes.size();
  Owned       times, u;
  std::size_t frames = 0;
  base::check(datamunge_fem_fem1d_solve_transient(mesh.nodes.data(), n, p.data(), p.size(), q.data(), q.size(),
                                                  fn, self, &l, &r, u0.data(), u0.size(), t_end, dt, &times.p,
                                                  &u.p, &frames));
  FEM1DTimeSeries series;
  series.nodes = mesh.nodes;
  series.times.assign(times.p, times.p + frames);
  series.u.reserve(frames);
  for (std::size_t k = 0; k < frames; ++k) series.u.emplace_back(u.p + k * n, u.p + (k + 1) * n);
  return series;
}
} // namespace

FEM1DTimeSeries FEM1D::solve_transient(
    const Mesh1D&              mesh,
    const std::vector<double>& p,
    const std::vector<double>& q,
    ScalarField1D&             f,
    const BoundaryCondition1D& left,
    const BoundaryCondition1D& right,
    const std::vector<double>& u0,
    double                     t_end,
    double                     dt) {
  return transient(mesh, p, q, &call, &f, left, right, u0, t_end, dt);
}

FEM1DTimeSeries FEM1D::solve_transient_builtin(
    const Mesh1D&              mesh,
    const std::vector<double>& p,
    const std::vector<double>& q,
    const std::string&         source,
    const std::vector<double>& source_params,
    const BoundaryCondition1D& left,
    const BoundaryCondition1D& right,
    const std::vector<double>& u0,
    double                     t_end,
    double                     dt) {
  auto s = builtin(source, source_params);
  return transient(mesh, p, q, &datamunge_fem_builtin_source1d_evaluate, &s, left, right, u0, t_end, dt);
}

} // namespace datamunge::fem
