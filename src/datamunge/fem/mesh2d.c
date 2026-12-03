/** @file mesh2d.c
 *  @brief Rectangular and Delaunay 2D meshes and boundary nodes (mesh2d.h). */
#include <datamunge/base/alloc.h>
#include <datamunge/fem/mesh2d.h>
#include <stdlib.h>
#include <string.h>

datamunge_status datamunge_fem_make_rectangular_mesh2d(double x0, double y0, double x1, double y1, size_t nx,
                                                       size_t ny, datamunge_geometry_Point2D** nodes,
                                                       size_t* node_count, datamunge_geometry_Triangle** triangles,
                                                       size_t* triangle_count) {
  size_t                       nodes_x, nodes_y, i, j, k = 0;
  double                       dx, dy;
  datamunge_geometry_Point2D*  p;
  datamunge_geometry_Triangle* t;
  *nodes          = NULL;
  *node_count     = 0;
  *triangles      = NULL;
  *triangle_count = 0;
  if (nx == 0 || ny == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_rectangular_mesh2d: nx and ny must be positive");
  if (x1 <= x0 || y1 <= y0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_rectangular_mesh2d: upper bounds must exceed lower bounds");
  nodes_x = nx + 1;
  nodes_y = ny + 1;
  if (nodes_x == 0 || nodes_y == 0 || nodes_x > (size_t)-1 / nodes_y ||
      nodes_x * nodes_y > (size_t)-1 / sizeof *p || nx > (size_t)-1 / ny / 2 / sizeof *t)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "make_rectangular_mesh2d: mesh too large");
  p = (datamunge_geometry_Point2D*)datamunge_alloc(nodes_x * nodes_y * sizeof *p);
  t = (datamunge_geometry_Triangle*)datamunge_alloc(nx * ny * 2 * sizeof *t);
  if (!p || !t) {
    datamunge_free(p);
    datamunge_free(t);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "make_rectangular_mesh2d: out of memory");
  }
  dx = (x1 - x0) / (double)nx;
  dy = (y1 - y0) / (double)ny;
  for (j = 0; j < nodes_y; ++j)
    for (i = 0; i < nodes_x; ++i, ++k) {
      p[k].x = x0 + (double)i * dx;
      p[k].y = y0 + (double)j * dy;
    }
  k = 0;
  for (j = 0; j < ny; ++j)
    for (i = 0; i < nx; ++i) {
      const size_t v00 = j * nodes_x + i, v10 = j * nodes_x + i + 1;
      const size_t v01 = (j + 1) * nodes_x + i, v11 = (j + 1) * nodes_x + i + 1;
      t[k].a   = v00;
      t[k].b   = v10;
      t[k++].c = v11;
      t[k].a   = v00;
      t[k].b   = v11;
      t[k++].c = v01;
    }
  *nodes          = p;
  *node_count     = nodes_x * nodes_y;
  *triangles      = t;
  *triangle_count = k;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_fem_make_mesh2d_from_points(const datamunge_geometry_Point2D* points, size_t n,
                                                       datamunge_geometry_Triangle** triangles, size_t* count) {
  datamunge_geometry_DelaunayTrace tr;
  *triangles = NULL;
  *count     = 0;
  DATAMUNGE_TRY(datamunge_geometry_delaunay_run(points, n, 0, 0, 0, 0, &tr));
  *triangles   = tr.triangles; /* take ownership of the face array */
  *count       = tr.triangle_count;
  tr.triangles = NULL;
  datamunge_geometry_DelaunayTrace_free(&tr);
  return DATAMUNGE_OK;
}

/** @brief An undirected edge (u <= v). */
typedef struct MeshEdge {
  size_t u; /**< Smaller endpoint. */
  size_t v; /**< Larger endpoint. */
} MeshEdge;

/** @brief qsort order of edges by (u, v). */
static int edge_cmp(const void* pa, const void* pb) {
  const MeshEdge* a = (const MeshEdge*)pa;
  const MeshEdge* b = (const MeshEdge*)pb;
  if (a->u != b->u) return a->u < b->u ? -1 : 1;
  if (a->v != b->v) return a->v < b->v ? -1 : 1;
  return 0;
}

/** @brief qsort order of ints. */
static int int_cmp(const void* pa, const void* pb) {
  const int a = *(const int*)pa, b = *(const int*)pb;
  return (a > b) - (a < b);
}

datamunge_status datamunge_fem_boundary_nodes(const datamunge_geometry_Triangle* triangles, size_t count, int** out,
                                              size_t* out_count) {
  MeshEdge* edges;
  int*      nodes;
  size_t    m, i, j, used = 0, uniq = 0;
  *out       = NULL;
  *out_count = 0;
  if (count == 0) return DATAMUNGE_OK;
  if (count > (size_t)-1 / 3 / sizeof(MeshEdge)) return datamunge_error(DATAMUNGE_NO_MEMORY, "boundary_nodes: out of memory");
  m     = 3 * count;
  edges = (MeshEdge*)datamunge_alloc(m * sizeof *edges);
  nodes = (int*)datamunge_alloc(2 * m * sizeof *nodes);
  if (!edges || !nodes) {
    datamunge_free(edges);
    datamunge_free(nodes);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "boundary_nodes: out of memory");
  }
  for (i = 0; i < count; ++i) {
    const size_t vs[3] = {triangles[i].a, triangles[i].b, triangles[i].c};
    int          k;
    for (k = 0; k < 3; ++k) {
      const size_t a = vs[k], b = vs[(k + 1) % 3];
      edges[3 * i + (size_t)k].u = b < a ? b : a;
      edges[3 * i + (size_t)k].v = a < b ? b : a;
    }
  }
  qsort(edges, m, sizeof *edges, edge_cmp);
  for (i = 0; i < m; i = j) {
    for (j = i + 1; j < m && edges[j].u == edges[i].u && edges[j].v == edges[i].v; ++j) {
    }
    if (j - i == 1) {
      nodes[used++] = (int)edges[i].u;
      nodes[used++] = (int)edges[i].v;
    }
  }
  datamunge_free(edges);
  qsort(nodes, used, sizeof *nodes, int_cmp);
  for (i = 0; i < used; ++i)
    if (uniq == 0 || nodes[i] != nodes[uniq - 1]) nodes[uniq++] = nodes[i];
  if (uniq == 0) {
    datamunge_free(nodes);
    return DATAMUNGE_OK;
  }
  *out       = nodes;
  *out_count = uniq;
  return DATAMUNGE_OK;
}
