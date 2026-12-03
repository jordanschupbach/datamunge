/** @file mesh1d.c
 *  @brief Uniform 1D mesh nodes. */
#include <datamunge/base/alloc.h>
#include <datamunge/fem/mesh1d.h>
#include <stdint.h>

datamunge_status datamunge_fem_make_uniform_mesh1d(double a, double b, size_t num_elements, double** nodes,
                                                   size_t* count) {
  if (num_elements == 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_uniform_mesh1d: num_elements must be positive");
  if (b <= a) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "make_uniform_mesh1d: b must be greater than a");
  if (num_elements >= SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "make_uniform_mesh1d: too many elements");
  double* out = (double*)datamunge_alloc((num_elements + 1) * sizeof(double));
  if (!out) return datamunge_error(DATAMUNGE_NO_MEMORY, "make_uniform_mesh1d: out of memory");
  const double h = (b - a) / (double)num_elements;
  for (size_t i = 0; i <= num_elements; ++i) out[i] = a + (double)i * h;
  out[num_elements] = b; /* avoid float drift on the last node */
  *nodes = out;
  *count = num_elements + 1;
  return DATAMUNGE_OK;
}
