#include "../check.h"
#include "../../../src/datamunge/cad/detail/primitives.h"

#include <limits.h>

static void check_indices(const unsigned int* indices, datamunge_cad_PrimitiveCounts counts) {
  for (size_t i = 0; i < counts.triangles * 3; ++i) {
    CHECK(indices[i] < counts.vertices);
  }
}

static void check_counts(datamunge_cad_PrimitiveCounts counts, size_t vertices, size_t triangles) {
  CHECK(counts.vertices == vertices);
  CHECK(counts.triangles == triangles);
}

int main(void) {
  float positions[24 * 3], normals[24 * 3], uv[24 * 2];
  unsigned int indices[24 * 3];
  const datamunge_cad_PrimitiveBuffers buffers = {positions, normals, uv, indices, {24, 24}};
  datamunge_cad_PrimitiveCounts counts = {0};

  CHECK_OK(datamunge_cad_primitive_cube(2, 4, 6, NULL, &counts));
  check_counts(counts, 24, 12);
  CHECK_OK(datamunge_cad_primitive_cube(2, 4, 6, &buffers, &counts));
  check_indices(indices, counts);
  CHECK(positions[0] == -1 && positions[1] == -2 && positions[2] == 3);
  CHECK(normals[0] == 0 && normals[1] == 0 && normals[2] == 1);
  CHECK(uv[0] == 0 && uv[1] == 0 && uv[6] == 0 && uv[7] == 1);
  CHECK(indices[0] == 0 && indices[1] == 1 && indices[2] == 2);

  CHECK_OK(datamunge_cad_primitive_sphere(2, 0, -4, &buffers, &counts));
  check_counts(counts, 12, 12);
  check_indices(indices, counts);
  CHECK_NEAR(positions[1], -2, 1e-6);
  CHECK_NEAR(positions[(counts.vertices - 1) * 3 + 1], 2, 1e-6);
  CHECK(uv[0] == 0 && uv[1] == 0 && uv[6] == 1 && uv[7] == 0);
  CHECK(indices[0] == 0 && indices[1] == 4 && indices[2] == 1);

  CHECK_OK(datamunge_cad_primitive_cylinder(2, 5, 3, &buffers, &counts));
  check_counts(counts, 18, 12);
  check_indices(indices, counts);
  CHECK(positions[0] == 2 && positions[1] == 0 && positions[4] == 5);
  CHECK(normals[8 * 3 + 1] == -1 && normals[13 * 3 + 1] == 1);
  CHECK(indices[18] == 8 && indices[19] == 10 && indices[20] == 9);
  CHECK(indices[27] == 13 && indices[28] == 14 && indices[29] == 15);

  CHECK_OK(datamunge_cad_primitive_cone(2, 5, 3, &buffers, &counts));
  check_counts(counts, 14, 6);
  check_indices(indices, counts);
  CHECK(positions[0] == 2 && positions[6] == 0 && positions[7] == 5 && positions[8] == 0);
  CHECK(normals[9 * 3 + 1] == -1);
  CHECK(indices[9] == 9 && indices[10] == 11 && indices[11] == 10);

  CHECK_OK(datamunge_cad_primitive_plane(4, 8, -32768, 0, &buffers, &counts));
  check_counts(counts, 4, 2);
  check_indices(indices, counts);
  CHECK(positions[0] == -2 && positions[1] == 0 && positions[2] == -4);
  CHECK(positions[9] == 2 && positions[10] == 0 && positions[11] == 4);
  CHECK(normals[1] == 1 && indices[0] == 0 && indices[1] == 2 && indices[2] == 1);

  CHECK_OK(datamunge_cad_primitive_torus(2, 0.25f, 3, 3, &buffers, &counts));
  check_counts(counts, 16, 18);
  check_indices(indices, counts);
  CHECK(positions[0] == 2.25f && positions[1] == 0 && positions[2] == 0);
  CHECK(normals[0] == 1 && uv[30] == 1 && uv[31] == 1);
  CHECK(indices[0] == 0 && indices[1] == 1 && indices[2] == 4);

  positions[0] = 127;
  indices[0] = 481;
  counts = (datamunge_cad_PrimitiveCounts){99, 88};
  datamunge_cad_PrimitiveBuffers too_short = buffers;
  too_short.capacity.triangles = 11;
  CHECK_STATUS(datamunge_cad_primitive_cube(2, 4, 6, &too_short, &counts), DATAMUNGE_INVALID_ARGUMENT);
  check_counts(counts, 99, 88);
  CHECK(positions[0] == 127 && indices[0] == 481);
  too_short = buffers;
  too_short.uv = NULL;
  CHECK_STATUS(datamunge_cad_primitive_plane(1, 1, 1, 1, &too_short, &counts), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_primitive_cube(1, 1, 1, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_cad_primitive_sphere(1, INT_MAX, INT_MAX, NULL, &counts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_cad_primitive_torus(1, 1, INT_MAX, 3, NULL, &counts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_cad_primitive_plane(1, 1, 32768, 65536, NULL, &counts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_cad_primitive_cylinder(1, 1, INT_MAX, NULL, &counts), DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_cad_primitive_cone(1, 1, INT_MAX, NULL, &counts), DATAMUNGE_LENGTH_ERROR);
  check_counts(counts, 99, 88);
  CHECK(positions[0] == 127 && indices[0] == 481);
  return check_finish();
}
