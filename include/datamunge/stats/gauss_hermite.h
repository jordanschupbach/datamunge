/** @file gauss_hermite.h
 *  @brief Gauss-Hermite rules for expectations under a standard normal distribution
 *         (Golub-Welsch: eigenvalues of the probabilists' Hermite Jacobi matrix).
 *
 *  C++: datamunge/stats/gauss_hermite.hpp wraps this API.
 *
 *  Reference: G. H. Golub and J. H. Welsch (1969), Calculation of Gauss quadrature rules,
 *  Math. Comp. 23, 221-230.
 */
#ifndef DATAMUNGE_STATS_GAUSS_HERMITE_H
#define DATAMUNGE_STATS_GAUSS_HERMITE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A @p points-point rule with E[f(Z)] ~ sum w_j f(z_j), Z ~ N(0, 1).
 *
 *  Nodes are increasing and symmetrised about 0; weights are positive, normalised to sum to 1
 *  and symmetrised.
 *  @param points Number of nodes (positive).
 *  @param nodes Receives @p points nodes.
 *  @param weights Receives @p points weights.
 *  @return DATAMUNGE_INVALID_ARGUMENT for zero points, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_normal_gauss_hermite(size_t points, double* nodes, double* weights);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GAUSS_HERMITE_H */
