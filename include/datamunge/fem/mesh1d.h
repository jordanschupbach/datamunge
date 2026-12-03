/** @file mesh1d.h
 *  @brief Uniform node coordinates of a 1D finite-element mesh.
 *
 *  C++: datamunge/fem/mesh1d.hpp wraps this API (datamunge::fem::make_uniform_mesh1d); the
 *  Mesh1D accessors stay inline C++ over its public node vector.
 */
#ifndef DATAMUNGE_FEM_MESH1D_H
#define DATAMUNGE_FEM_MESH1D_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Nodes of a uniform mesh of @p num_elements equal-length elements on [a, b].
 *
 *  Node i is a + i (b - a) / num_elements; the last node is exactly b.
 *  @param a Left end.  @param b Right end, greater than @p a.
 *  @param num_elements Positive element count.
 *  @param nodes Receives num_elements + 1 nodes, allocated with datamunge_alloc() (release with
 *         datamunge_free()).
 *  @param count Receives num_elements + 1.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("make_uniform_mesh1d: num_elements must be
 *          positive", "make_uniform_mesh1d: b must be greater than a") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fem_make_uniform_mesh1d(double a, double b, size_t num_elements,
                                                                   double** nodes, size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FEM_MESH1D_H */
