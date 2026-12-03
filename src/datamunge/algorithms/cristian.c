/** @file cristian.c
 *  @brief Ideal-rate Cristian observation validation, controlled exchanges and selection (see cristian.h). */
#include <datamunge/algorithms/cristian.h>
#include <datamunge/base/alloc.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

/** @brief Stores @p value when it fits finite double storage. */
static datamunge_status cristian_finite(long double value, double* out) {
  if (!isfinite(value) || fabsl(value) > DBL_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: unrepresentable duration or timestamp");
  if (out) *out = (double)value;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cristian_estimate(double server_time, double round_trip_time, double* out) {
  if (!isfinite(server_time) || !isfinite(round_trip_time) || round_trip_time < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cristian: invalid timestamp or RTT");
  const double half = round_trip_time / 2;
  if (round_trip_time > 0 && half == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: half-duration underflow");
  const double result = server_time + half;
  if (!isfinite(result)) return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: timestamp overflow");
  *out = result;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cristian_error_bound(double round_trip_time, double min_one_way_latency,
                                                           double* out) {
  if (!isfinite(round_trip_time) || round_trip_time < 0 || !isfinite(min_one_way_latency) || min_one_way_latency < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cristian: invalid delay parameters");
  const double other = round_trip_time - min_one_way_latency;
  if (min_one_way_latency > other) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cristian: infeasible minimum latency");
  const double half = round_trip_time / 2;
  if (round_trip_time > 0 && half == 0) return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: half-duration underflow");
  const double radius = half - min_one_way_latency;
  if (min_one_way_latency < other && radius == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: positive radius underflow");
  *out = radius;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cristian_analyze(const datamunge_algorithms_CristianProbe* p,
                                                       datamunge_algorithms_CristianAnalysis* out) {
  if (!isfinite(p->server_time) || !isfinite(p->round_trip_time) || p->round_trip_time < 0 ||
      !isfinite(p->min_one_way_latency) || p->min_one_way_latency < 0 || !isfinite(p->server_processing) ||
      p->server_processing < 0 || p->server_processing > p->round_trip_time)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cristian: invalid observation");
  datamunge_algorithms_CristianAnalysis r;
  memset(&r, 0, sizeof r);
  r.probe = *p;
  r.network_round_trip = p->round_trip_time - p->server_processing;
  DATAMUNGE_TRY(datamunge_algorithms_cristian_error_bound(r.network_round_trip, p->min_one_way_latency, &r.error_bound));
  r.lower_delay = p->min_one_way_latency;
  r.estimate_delay = r.network_round_trip / 2;
  r.upper_delay = r.network_round_trip - p->min_one_way_latency;
  DATAMUNGE_TRY(datamunge_algorithms_cristian_estimate(p->server_time, r.network_round_trip, &r.estimate));
  DATAMUNGE_TRY(cristian_finite((long double)p->server_time + r.lower_delay, NULL));
  DATAMUNGE_TRY(cristian_finite((long double)p->server_time + r.upper_delay, NULL));
  const double lower = p->server_time + r.lower_delay;
  DATAMUNGE_TRY(cristian_finite(lower, &r.lower_time));
  const double upper = p->server_time + r.upper_delay;
  DATAMUNGE_TRY(cristian_finite(upper, &r.upper_time));
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cristian_exchange(double server_time, double outbound_delay,
                                                        double server_processing, double return_delay,
                                                        double min_one_way_latency,
                                                        datamunge_algorithms_CristianExchange* out) {
  if (!isfinite(server_time) || !isfinite(outbound_delay) || outbound_delay < 0 || !isfinite(server_processing) ||
      server_processing < 0 || !isfinite(return_delay) || return_delay < 0 || !isfinite(min_one_way_latency) ||
      min_one_way_latency < 0 || outbound_delay < min_one_way_latency || return_delay < min_one_way_latency)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Cristian: invalid controlled exchange");
  double rtt = 0;
  DATAMUNGE_TRY(cristian_finite((long double)outbound_delay + server_processing + return_delay, &rtt));
  if ((outbound_delay > 0 || return_delay > 0) && rtt == server_processing)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: residence hides network duration");
  if (min_one_way_latency > (rtt - server_processing) - min_one_way_latency)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: rounding invalidates network interval");
  datamunge_algorithms_CristianExchange r;
  memset(&r, 0, sizeof r);
  r.outbound_delay = outbound_delay;
  r.return_delay = return_delay;
  const datamunge_algorithms_CristianProbe probe = {server_time, rtt, min_one_way_latency, server_processing};
  DATAMUNGE_TRY(datamunge_algorithms_cristian_analyze(&probe, &r.analysis));
  DATAMUNGE_TRY(cristian_finite((long double)server_time + return_delay, NULL));
  const double receipt = server_time + return_delay;
  DATAMUNGE_TRY(cristian_finite(receipt, &r.receipt_time));
  DATAMUNGE_TRY(cristian_finite(((long double)outbound_delay - return_delay) / 2, &r.model_error));
  if (outbound_delay != return_delay && r.model_error == 0)
    return datamunge_error(DATAMUNGE_OVERFLOW, "Cristian: nonzero model error underflow");
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_cristian_select(const datamunge_algorithms_CristianProbe* probes, size_t count,
                                                      size_t max_probes, datamunge_algorithms_CristianSelection* out) {
  memset(out, 0, sizeof *out);
  datamunge_algorithms_CristianAnalysis scratch;
  for (size_t i = 0; i < count; ++i) DATAMUNGE_TRY(datamunge_algorithms_cristian_analyze(&probes[i], &scratch));
  if (max_probes && count > max_probes) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Cristian: complete probe cap exceeded");
  if (count == 0) return DATAMUNGE_OK;
  if (count > SIZE_MAX / sizeof *out->probes) return DATAMUNGE_NO_MEMORY;
  out->probes = datamunge_alloc(count * sizeof *out->probes);
  if (!out->probes) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < count; ++i) {
    datamunge_status s = datamunge_algorithms_cristian_analyze(&probes[i], &out->probes[i]);
    if (s != DATAMUNGE_OK) {
      datamunge_algorithms_CristianSelection_free(out);
      return s;
    }
    out->probe_count = i + 1;
    if (!out->has_probe || out->probes[i].error_bound < out->probes[out->index].error_bound) {
      out->has_probe = true;
      out->index = i;
    }
  }
  return DATAMUNGE_OK;
}

void datamunge_algorithms_CristianSelection_free(datamunge_algorithms_CristianSelection* selection) {
  if (!selection) return;
  datamunge_free(selection->probes);
  memset(selection, 0, sizeof *selection);
}
