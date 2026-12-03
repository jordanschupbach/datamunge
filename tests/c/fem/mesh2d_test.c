/** @file mesh2d_test.c
 *  @brief C tests for fem/mesh2d.h: rectangular and Delaunay meshes, boundary nodes. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/fem/mesh2d.h>

int main(void) {
  datamunge_geometry_Point2D*  nodes = NULL;
  datamunge_geometry_Triangle* tris  = NULL;
  int*                         bnd   = NULL;
  size_t                       nn = 0, nt = 0, nb = 0, i;
  const datamunge_geometry_Point2D square[5] = {{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 2}};

  /* 2 x 1 cells on [0, 2] x [0, 1]. */
  CHECK_OK(datamunge_fem_make_rectangular_mesh2d(0.0, 0.0, 2.0, 1.0, 2, 1, &nodes, &nn, &tris, &nt));
  CHECK(nn == 6 && nt == 4);
  CHECK(nodes[1].x == 1.0 && nodes[1].y == 0.0 && nodes[5].x == 2.0 && nodes[5].y == 1.0);
  CHECK(tris[0].a == 0 && tris[0].b == 1 && tris[0].c == 4);
  CHECK(tris[1].a == 0 && tris[1].b == 4 && tris[1].c == 3);
  CHECK(tris[3].a == 1 && tris[3].b == 5 && tris[3].c == 4);
  CHECK_OK(datamunge_fem_boundary_nodes(tris, nt, &bnd, &nb));
  CHECK(nb == 6);
  for (i = 0; i < nb; ++i) CHECK(bnd[i] == (int)i);
  datamunge_free(bnd);
  datamunge_free(nodes);
  datamunge_free(tris);

  /* 3 x 3 cells: the centre-free ring has 12 of 16 nodes. */
  CHECK_OK(datamunge_fem_make_rectangular_mesh2d(-1.0, -1.0, 1.0, 1.0, 3, 3, &nodes, &nn, &tris, &nt));
  CHECK_OK(datamunge_fem_boundary_nodes(tris, nt, &bnd, &nb));
  CHECK(nn == 16 && nt == 18 && nb == 12 && bnd[4] == 4 && bnd[5] == 7);
  datamunge_free(bnd);
  datamunge_free(nodes);
  datamunge_free(tris);

  /* Delaunay mesh of a square plus centre: 4 faces, hull = the 4 corners. */
  CHECK_OK(datamunge_fem_make_mesh2d_from_points(square, 5, &tris, &nt));
  CHECK(nt == 4);
  CHECK_OK(datamunge_fem_boundary_nodes(tris, nt, &bnd, &nb));
  CHECK(nb == 4 && bnd[0] == 0 && bnd[3] == 3);
  datamunge_free(bnd);
  datamunge_free(tris);
  CHECK_OK(datamunge_fem_make_mesh2d_from_points(square, 2, &tris, &nt));
  CHECK(nt == 0);
  CHECK_OK(datamunge_fem_boundary_nodes(NULL, 0, &bnd, &nb));
  CHECK(nb == 0 && bnd == NULL);

  CHECK_STATUS(datamunge_fem_make_rectangular_mesh2d(0, 0, 1, 1, 0, 1, &nodes, &nn, &tris, &nt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_rectangular_mesh2d: nx and ny must be positive");
  CHECK_STATUS(datamunge_fem_make_rectangular_mesh2d(0, 0, 1, 0, 1, 1, &nodes, &nn, &tris, &nt),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "make_rectangular_mesh2d: upper bounds must exceed lower bounds");
  return check_finish();
}
