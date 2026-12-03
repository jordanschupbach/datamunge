/** @file symmetric_eigen_detail.c
 *  @brief Classical Jacobi eigensolver for symmetric matrices. */
#include "symmetric_eigen_detail.h"

#include <math.h>

void datamunge_optim_detail_symmetric_eigensystem(double* matrix, size_t n, double floor, double* values,
                                                  double* vectors) {
  for (size_t i = 0; i < n * n; ++i) vectors[i] = 0.0;
  for (size_t i = 0; i < n; ++i) vectors[i * n + i] = 1.0;
  const size_t max_sweeps = 20 * n * n + 1;
  for (size_t sweep = 0; sweep < max_sweeps; ++sweep) {
    size_t p = 0, q = 0;
    double largest = 0.0;
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) {
        const double candidate = fabs(matrix[i * n + j]);
        if (candidate > largest) {
          largest = candidate;
          p = i;
          q = j;
        }
      }
    }
    if (largest <= 1e-14) break;
    const double app = matrix[p * n + p];
    const double aqq = matrix[q * n + q];
    const double apq = matrix[p * n + q];
    const double angle = 0.5 * atan2(2.0 * apq, aqq - app);
    const double cosine = cos(angle);
    const double sine = sin(angle);
    for (size_t k = 0; k < n; ++k) {
      const double mkp = matrix[k * n + p];
      const double mkq = matrix[k * n + q];
      matrix[k * n + p] = cosine * mkp - sine * mkq;
      matrix[k * n + q] = sine * mkp + cosine * mkq;
    }
    for (size_t k = 0; k < n; ++k) {
      const double mpk = matrix[p * n + k];
      const double mqk = matrix[q * n + k];
      matrix[p * n + k] = cosine * mpk - sine * mqk;
      matrix[q * n + k] = sine * mpk + cosine * mqk;
    }
    matrix[p * n + q] = matrix[q * n + p] = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const double vkp = vectors[k * n + p];
      const double vkq = vectors[k * n + q];
      vectors[k * n + p] = cosine * vkp - sine * vkq;
      vectors[k * n + q] = sine * vkp + cosine * vkq;
    }
  }
  for (size_t i = 0; i < n; ++i) {
    const double d = matrix[i * n + i];
    values[i] = d < floor ? floor : d;
  }
}
