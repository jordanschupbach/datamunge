/** @file tour_cost_detail.c
 *  @brief Symmetric tour cost validation and tour length. */
#include "tour_cost_detail.h"

#include <float.h>

datamunge_status datamunge_optim_detail_validate_tour_costs(const double* const* distances, const size_t* sizes,
                                                            size_t n, long double* minimum) {
  if (n < 3) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tour costs require at least three cities");
  for (size_t i = 0; i < n; ++i)
    if (sizes[i] != n) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Distances must be a square matrix");
  long double lowest = DBL_MAX;
  for (size_t i = 0; i < n; ++i) {
    if (distances[i][i] != 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Distance diagonal must be zero");
    for (size_t j = i + 1; j < n; ++j) {
      const double cost = distances[i][j];
      if (!(cost > 0 && (long double)cost * n <= DBL_MAX) || cost != distances[j][i])
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Distances must be positive, symmetric and finite for a tour");
      const long double c = (long double)cost;
      lowest = c < lowest ? c : lowest;
    }
  }
  *minimum = lowest;
  return DATAMUNGE_OK;
}

long double datamunge_optim_detail_tour_cost(const double* const* distances, const size_t* tour, size_t size) {
  long double total = 0;
  size_t previous = tour[size - 1];
  for (size_t i = 0; i < size; ++i) {
    total += distances[previous][tour[i]];
    previous = tour[i];
  }
  return total;
}
