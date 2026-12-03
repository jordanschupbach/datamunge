/** @file tour_result.c
 *  @brief Release of datamunge_algorithms_TourResult (see tour_result.h). */
#include <datamunge/algorithms/tour_result.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algorithms_TourResult_free(datamunge_algorithms_TourResult* r) {
  if (!r) return;
  datamunge_free(r->tour);
  memset(r, 0, sizeof *r);
}
