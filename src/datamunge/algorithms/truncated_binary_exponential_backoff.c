/** @file truncated_binary_exponential_backoff.c
 *  @brief Capped binary contention windows. */
#include <datamunge/algorithms/truncated_binary_exponential_backoff.h>
#include <math.h>

datamunge_status datamunge_algorithms_contention_window(int collisions, int* out) {
  if (collisions < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative collisions");
  *out = 1 << (10 < collisions ? 10 : collisions);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_max_backoff_slots(int collisions, int* out) {
  int w = 0;
  DATAMUNGE_TRY(datamunge_algorithms_contention_window(collisions, &w));
  *out = w - 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_backoff_give_up(int collisions, int* out) {
  int w = 0;
  DATAMUNGE_TRY(datamunge_algorithms_contention_window(collisions, &w));
  *out = collisions >= 16;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_backoff_slot(int collisions, double u, int* out) {
  int w = 0;
  DATAMUNGE_TRY(datamunge_algorithms_contention_window(collisions, &w));
  if (!isfinite(u) || u < 0 || u >= 1) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "u outside [0,1)");
  *out = (int)(u * w);
  return DATAMUNGE_OK;
}
