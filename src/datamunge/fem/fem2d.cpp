/// @file fem2d.cpp
/// @brief FEM2D solves (wrappers over datamunge/fem/fem2d.h).
#include <datamunge/fem/fem2d.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/fem/fem2d.h>

namespace datamunge::fem {

namespace {

static_assert(sizeof(datamunge::geometry::Point2D) == sizeof(datamunge_geometry_Point2D));
static_assert(sizeof(datamunge::geometry::Triangle) == sizeof(datamunge_geometry_Triangle));

/// @brief C source callback over ScalarField2D::evaluate (exceptions cross via base::guard).
datamunge_status evaluate_field(void* self, double x, double y, double* out) {
    return base::guard([&] { *out = static_cast<ScalarField2D*>(self)->evaluate(x, y); });
}

/// @brief Runs the C solve with callback @p fn and packages the nodal result.
FEM2DResult run(const Mesh2D& mesh, double k, datamunge_fem_ScalarField2DFn fn, void* self,
                const std::vector<int>& dirichlet_nodes, const std::vector<double>& dirichlet_values) {
    FEM2DResult result;
    result.nodes = mesh.nodes;
    result.u.reserve(mesh.nodes.size());
    double* u = nullptr;
    const auto st = datamunge_fem_fem2d_solve(
        reinterpret_cast<const datamunge_geometry_Point2D*>(mesh.nodes.data()), mesh.nodes.size(),
        reinterpret_cast<const datamunge_geometry_Triangle*>(mesh.triangles.data()), mesh.triangles.size(), k, fn,
        self, dirichlet_nodes.data(), dirichlet_nodes.size(), dirichlet_values.data(), dirichlet_values.size(), &u);
    const base::CBuffer<double> owned(u);
    base::check(st);
    result.u.assign(u, u + mesh.nodes.size());
    return result;
}

} // namespace

FEM2DResult FEM2D::solve(const Mesh2D& mesh, double k, ScalarField2D& f, const std::vector<int>& dirichlet_nodes,
                          const std::vector<double>& dirichlet_values) {
    return run(mesh, k, &evaluate_field, &f, dirichlet_nodes, dirichlet_values);
}

FEM2DResult FEM2D::solve_builtin(const Mesh2D& mesh, double k, const std::string& source,
                                  const std::vector<double>& source_params, const std::vector<int>& dirichlet_nodes,
                                  const std::vector<double>& dirichlet_values) {
    datamunge_fem_BuiltinSource2D s{};
    base::check(datamunge_fem_builtin_source2d(source.data(), source.size(), source_params.data(),
                                               source_params.size(), &s));
    return run(mesh, k, &datamunge_fem_builtin_source2d_evaluate, &s, dirichlet_nodes, dirichlet_values);
}

} // namespace datamunge::fem
