/** @file karn.c
 *  @brief Atomic checked ACK and timeout transitions for the Karn estimator (see karn.h). */
#include <datamunge/algorithms/karn.h>
#include <math.h>

datamunge_status datamunge_algorithms_KarnEstimator_init(datamunge_algorithms_KarnEstimator* self, double initial) {
  if (!isfinite(initial) || initial <= 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karn positive finite initial RTO");
  self->state.srtt = 0;
  self->state.rttvar = 0;
  self->state.rto = initial;
  self->state.initialized = false;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_KarnEstimator_ack(datamunge_algorithms_KarnEstimator* self, double sample,
                                                        bool retransmitted, datamunge_algorithms_KarnEvent* event) {
  datamunge_algorithms_KarnEvent e;
  e.action = DATAMUNGE_ALGORITHMS_KARN_IGNORED_ACK;
  e.sample = sample;
  e.before = self->state;
  e.after = self->state;
  if (retransmitted) {
    if (event) *event = e;
    return DATAMUNGE_OK;
  }
  if (!isfinite(sample) || sample < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karn clean sample");
  const datamunge_algorithms_KarnState* s = &self->state;
  if (!s->initialized) {
    e.action = DATAMUNGE_ALGORITHMS_KARN_FIRST_SAMPLE;
    e.after.srtt = sample;
    e.after.rttvar = sample / 2.;
    e.after.initialized = true;
  } else {
    e.action = DATAMUNGE_ALGORITHMS_KARN_CLEAN_SAMPLE;
    e.after.rttvar = .75 * s->rttvar + .25 * fabs(s->srtt - sample);
    e.after.srtt = .875 * s->srtt + .125 * sample;
  }
  e.after.rto = e.after.srtt + 4. * e.after.rttvar;
  if (!isfinite(e.after.srtt) || !isfinite(e.after.rttvar) || !isfinite(e.after.rto))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Karn estimate overflow");
  self->state = e.after;
  if (event) *event = e;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_KarnEstimator_timeout(datamunge_algorithms_KarnEstimator* self,
                                                            datamunge_algorithms_KarnEvent* event) {
  datamunge_algorithms_KarnEvent e;
  e.action = DATAMUNGE_ALGORITHMS_KARN_TIMEOUT;
  e.sample = 0;
  e.before = self->state;
  e.after = self->state;
  e.after.rto *= 2.;
  if (!isfinite(e.after.rto)) return datamunge_error(DATAMUNGE_OVERFLOW, "Karn timeout overflow");
  self->state = e.after;
  if (event) *event = e;
  return DATAMUNGE_OK;
}
