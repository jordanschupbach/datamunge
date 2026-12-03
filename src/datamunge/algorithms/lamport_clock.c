/** @file lamport_clock.c
 *  @brief Atomic checked logical-clock update (see lamport_clock.h). */
#include <datamunge/algorithms/lamport_clock.h>

datamunge_status datamunge_algorithms_LamportClock_step(datamunge_algorithms_LamportClock* self,
                                                        datamunge_algorithms_LamportEventKind kind, int64_t message,
                                                        datamunge_algorithms_LamportEvent* event) {
  const int receive = kind == DATAMUNGE_ALGORITHMS_LAMPORT_RECEIVE;
  if (receive && message < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Lamport negative message stamp");
  const int64_t base = receive ? (self->time < message ? message : self->time) : self->time;
  if (base == INT64_MAX) return datamunge_error(DATAMUNGE_OVERFLOW, "Lamport timestamp overflow");
  const datamunge_algorithms_LamportEvent out = {kind, self->time, message, base + 1};
  self->time = out.after;
  if (event) *event = out;
  return DATAMUNGE_OK;
}
