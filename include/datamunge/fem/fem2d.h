/** @file fem2d.h
 *  @brief P1 (piecewise-linear) Galerkin finite elements for the 2D Poisson equation
 *         -k (u_xx + u_yy) = f on a triangular mesh with Dirichlet conditions, plus built-in
 *         named sources (zero, constant, sine).
 *
 *  Loads use edge-midpoint quadrature (weight area/3 per midpoint); constrained rows and columns
 *  are eliminated into the load vector and replaced by identity rows, and the sparse system
 *  (compressed COO -> CSR) is solved by conjugate gradients (tolerance 1e-8, at most n
 *  iterations) from a zero start.
 *
 *  C++: datamunge/fem/fem2d.hpp wraps this API (datamunge::fem::FEM2D).
 */
#ifndef DATAMUNGE_FEM_FEM2D_H
#define DATAMUNGE_FEM_FEM2D_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/delaunay.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Spatial source f(x, y) (C++ ScalarField2D::evaluate); writes the value to @p out. */
typedef datamunge_status (*datamunge_fem_ScalarField2DFn)(void* self, double x, double y, double* out);

/** @brief Solves -k Laplacian(u) = f with u = dirichlet_values[i] at node dirichlet_nodes[i].
 *  @param nodes Mesh nodes (@p node_count of them).
 *  @param triangles Mesh faces (@p triangle_count; indices must be < node_count).
 *  @param k Constant isotropic diffusion coefficient.
 *  @param f Source, called for the midpoints of edges (0,1), (0,2), (1,2) of each face in order.
 *  @param self Passed to @p f.
 *  @param dirichlet_nodes Constrained node indices (@p dirichlet_count).
 *  @param dirichlet_values Their values (@p value_count).
 *  @param u Receives node_count nodal values (datamunge_alloc(); release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("FEM2D::solve: dirichlet_nodes and
 *          dirichlet_values must have the same size", "FEM2D::solve: dirichlet_nodes contains an
 *          out-of-range index", "FEM2D::solve: at least one node must be free (unconstrained)");
 *          the callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fem_fem2d_solve(const datamunge_geometry_Point2D* nodes, size_t node_count,
                                                           const datamunge_geometry_Triangle* triangles,
                                                           size_t triangle_count, double k,
                                                           datamunge_fem_ScalarField2DFn f, void* self,
                                                           const int* dirichlet_nodes, size_t dirichlet_count,
                                                           const double* dirichlet_values, size_t value_count,
                                                           double** u);

/** @brief A built-in named 2D source: its kind and resolved parameters. */
typedef struct datamunge_fem_BuiltinSource2D {
  int kind;       /**< Internal source kind. */
  double a, b, c; /**< Resolved parameters. */
} datamunge_fem_BuiltinSource2D;

/** @brief Resolves @p name ("zero"; "constant" {c = 1}: f = c; "sine" {amplitude = 1, fx = 1,
 *         fy = 1}: f = amplitude sin(fx x) sin(fy y)) with positional @p params (defaults past
 *         the end).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("FEM2D::solve_builtin: unknown source
 *          '<name>'"). */
DATAMUNGE_C_API datamunge_status datamunge_fem_builtin_source2d(const char* name, size_t name_size,
                                                                const double* params, size_t count,
                                                                datamunge_fem_BuiltinSource2D* out);

/** @brief Evaluates a resolved built-in source (a datamunge_fem_ScalarField2DFn; @p self is a
 *         datamunge_fem_BuiltinSource2D). */
DATAMUNGE_C_API datamunge_status datamunge_fem_builtin_source2d_evaluate(void* self, double x, double y, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FEM_FEM2D_H */
