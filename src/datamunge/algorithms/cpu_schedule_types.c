/** @file cpu_schedule_types.c
 *  @brief Release of scheduling results (see cpu_schedule_types.h). */
#include <datamunge/algorithms/cpu_schedule_types.h>
#include <datamunge/base/alloc.h>
#include <string.h>

void datamunge_algorithms_ScheduleResult_free(datamunge_algorithms_ScheduleResult* result) {
  if (!result) return;
  datamunge_free(result->metrics);
  datamunge_free(result->gantt);
  memset(result, 0, sizeof *result);
}
