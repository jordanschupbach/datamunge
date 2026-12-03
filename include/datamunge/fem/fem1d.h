/** @file fem1d.h
 *  @brief P1 finite elements for -(p u')' + q u = f on an interval mesh: steady solves and
 *         backward-Euler transients, with Dirichlet, Neumann or Robin endpoint conditions and
 *         built-in named sources (zero, constant, linear, polynomial, sine).
 *
 *  Loads use 3-point Gauss-Legendre quadrature per element; systems are solved by the Thomas
 *  algorithm without pivoting.
 *
 *  C++: datamunge/fem/fem1d.hpp wraps this API (datamunge::fem::FEM1D).
 */
#ifndef DATAMUNGE_FEM_FEM1D_H
#define DATAMUNGE_FEM_FEM1D_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Endpoint condition kind (C++ BCType). */
typedef enum datamunge_fem_BCType {
  DATAMUNGE_FEM_BCTYPE_DIRICHLET = 0, /**< u = value. */
  DATAMUNGE_FEM_BCTYPE_NEUMANN = 1,   /**< Outward conormal p du/dn = value. */
  DATAMUNGE_FEM_BCTYPE_ROBIN = 2      /**< p du/dn + robin_coefficient (u - value) = 0. */
} datamunge_fem_BCType;

/** @brief One endpoint condition (C++ BoundaryCondition1D). */
typedef struct datamunge_fem_BoundaryCondition1D {
  datamunge_fem_BCType type; /**< Condition kind. */
  double value;              /**< Prescribed value, conormal or Robin reference. */
  double robin_coefficient;  /**< Robin alpha; ignored otherwise. */
} datamunge_fem_BoundaryCondition1D;

/** @brief Spatial source f(x) (C++ ScalarField1D::evaluate); writes the value to @p out. */
typedef datamunge_status (*datamunge_fem_ScalarField1DFn)(void* self, double x, double* out);

/** @brief Steady solve on the mesh @p nodes.
 *  @param nodes Mesh coordinates (@p n of them, at least one).  @param p Diffusion coefficient
 *         (length 1 or n - 1).  @param q Reaction coefficient (same rule).  @param f Source,
 *         called three times per element in element order.  @param self Passed to @p f.
 *  @param u Receives n nodal values (datamunge_alloc(); release with datamunge_free()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("FEM1D: p must have size 1 (constant) or
 *          mesh.num_elements()", same for q, "FEM1D: mesh must have at least one node"); the
 *          callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fem_fem1d_solve(const double* nodes, size_t n, const double* p,
                                                           size_t p_size, const double* q, size_t q_size,
                                                           datamunge_fem_ScalarField1DFn f, void* self,
                                                           const datamunge_fem_BoundaryCondition1D* left,
                                                           const datamunge_fem_BoundaryCondition1D* right,
                                                           double** u);

/** @brief Backward-Euler transient solve of u_t - (p u')' + q u = f from @p u0 to @p t_end.
 *
 *  Step k ends at min(k dt, t_end) (the last step at t_end exactly).
 *  @param u0 Initial values (@p u0_size must equal n).  @param t_end Positive finite end time.
 *  @param dt Positive finite step.  @param times Receives the frame times, starting at 0.
 *  @param u Receives frames x n values, row-major.  @param frames Receives the frame count.
 *  @return As datamunge_fem_fem1d_solve(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("FEM1D::solve_transient: u0 must have one value per mesh node", "FEM1D transient needs
 *          at least two nodes and positive finite times"), DATAMUNGE_LENGTH_ERROR (frame ratio,
 *          frame count or total scalar count) and DATAMUNGE_OVERFLOW ("FEM1D transient rounded time
 *          cannot advance"). */
DATAMUNGE_C_API datamunge_status datamunge_fem_fem1d_solve_transient(
    const double* nodes, size_t n, const double* p, size_t p_size, const double* q, size_t q_size,
    datamunge_fem_ScalarField1DFn f, void* self, const datamunge_fem_BoundaryCondition1D* left,
    const datamunge_fem_BoundaryCondition1D* right, const double* u0, size_t u0_size, double t_end, double dt,
    double** times, double** u, size_t* frames);

/** @brief A built-in named source: the callback and its state (borrowing the parameters). */
typedef struct datamunge_fem_BuiltinSource1D {
  int kind;              /**< Internal source kind. */
  double a, b, c;        /**< Resolved parameters. */
  const double* coeffs;  /**< Polynomial coefficients (borrowed). */
  size_t count;          /**< Their number. */
} datamunge_fem_BuiltinSource1D;

/** @brief Resolves @p name ("zero", "constant" [1], "linear" [1, 0], "polynomial" (ascending
 *         powers), "sine" [amplitude 1, frequency 1, phase 0]) with positional @p params.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("FEM1D: unknown source '<name>'"). */
DATAMUNGE_C_API datamunge_status datamunge_fem_builtin_source1d(const char* name, size_t name_size,
                                                                const double* params, size_t count,
                                                                datamunge_fem_BuiltinSource1D* out);

/** @brief Evaluates a resolved built-in source (a datamunge_fem_ScalarField1DFn; @p self is a
 *         datamunge_fem_BuiltinSource1D). */
DATAMUNGE_C_API datamunge_status datamunge_fem_builtin_source1d_evaluate(void* self, double x, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FEM_FEM1D_H */
