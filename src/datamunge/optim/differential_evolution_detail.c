/** @file differential_evolution_detail.c
 *  @brief Distinct donor indices for differential evolution. */
#include "differential_evolution_detail.h"

datamunge_status datamunge_optim_random_distinct_indices(datamunge_random_Source* source, size_t population_size,
                                                         size_t exclude, size_t count, size_t out[5]) {
  for (size_t i = 0; i < 5; ++i) out[i] = 0;
  const size_t available = population_size - (exclude < population_size ? 1 : 0);
  if (count > 5 || population_size == 0 || count > available)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "random_distinct_indices: population too small for the requested indices");
  size_t used = 0;
  while (used < count) {
    uint64_t r = 0;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(source, 0, population_size - 1, &r));
    if (r == exclude) continue;
    int seen = 0;
    for (size_t k = 0; k < used && !seen; ++k) seen = out[k] == r;
    if (seen) continue;
    out[used++] = (size_t)r;
  }
  return DATAMUNGE_OK;
}
