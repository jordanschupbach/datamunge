/* C tests for datamunge/stats/process_capability.h. */
#include <datamunge/stats/process_capability.h>

#include "../check.h"

#include <math.h>

static datamunge_stats_CapabilityOptions defaults(void) {
  datamunge_stats_CapabilityOptions o = {NAN, NAN, NAN, DATAMUNGE_STATS_WITHIN_SIGMA_POOLED_SD, 2, 0, .95};
  return o;
}

int main(void) {
  double v = 0;
  CHECK_OK(datamunge_stats_range_constant_d2(2, &v));
  CHECK_NEAR(v, 2 / sqrt(3.14159265358979323846), 1e-10); /* d2(2) = 2 / sqrt(pi) */
  CHECK_OK(datamunge_stats_range_constant_d2(5, &v));
  CHECK_NEAR(v, 2.326, 1e-3);
  CHECK_OK(datamunge_stats_sd_constant_c4(2, &v));
  CHECK_NEAR(v, sqrt(2 / 3.14159265358979323846), 1e-14);
  CHECK_STATUS(datamunge_stats_sd_constant_c4(1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sd_constant_c4: n must be at least 2");

  /* Two subgroups {9, 11} and {9, 11}: mean 10, pooled s = sqrt(2), c4(3). */
  const double x[] = {9, 11, 9, 11};
  const size_t sizes[] = {2, 2};
  datamunge_stats_CapabilityOptions o = defaults();
  o.lsl = 4, o.usl = 16;
  datamunge_stats_ProcessCapability c;
  CHECK_OK(datamunge_stats_process_capability(x, sizes, 2, &o, &c));
  double c4 = 0;
  datamunge_stats_sd_constant_c4(3, &c4);
  CHECK(c.n == 4 && c.subgroups == 2 && c.mean == 10);
  CHECK_NEAR(c.sigma_within, sqrt(2.0) / c4, 1e-14);
  CHECK_NEAR(c.cp.value, 12 / (6 * c.sigma_within), 1e-14);
  CHECK_NEAR(c.cpk.value, c.cp.value, 1e-14); /* centred */
  CHECK(c.cp.lower < c.cp.value && c.cp.value < c.cp.upper);
  CHECK_NEAR(c.cpm.value, c.pp.value, 1e-14); /* on target */
  CHECK(c.observed_ppm == 0);
  /* One-sided: Cp and Cpu missing. */
  o.usl = NAN;
  CHECK_OK(datamunge_stats_process_capability(x, sizes, 2, &o, &c));
  CHECK(isnan(c.cp.value) && isnan(c.cpu.value) && c.cpk.value == c.cpl.value && isnan(c.cpm.value));
  /* Individuals with moving ranges: 9, 11, 9, 11 has moving range 2 throughout. */
  o.usl = 16;
  CHECK_OK(datamunge_stats_process_capability_individuals(x, 4, &o, &c));
  double d2 = 0;
  datamunge_stats_range_constant_d2(2, &d2);
  CHECK_NEAR(c.sigma_within, 2 / d2, 1e-14);
  CHECK(c.subgroups == 4);
  /* Errors. */
  o = defaults();
  CHECK_STATUS(datamunge_stats_process_capability(x, sizes, 2, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "process_capability: need at least one specification limit");
  o.lsl = 4;
  const size_t singles[] = {1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_process_capability(x, singles, 4, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "process_capability: this within-SD estimator needs subgroups of size >= 2");
  const double flat[] = {1, 1, 1, 1};
  CHECK_STATUS(datamunge_stats_process_capability(flat, sizes, 2, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "process_capability: the data show no spread");
  CHECK_STATUS(datamunge_stats_process_capability_individuals(x, 2, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "process_capability: need at least three observations");
  o.moving_range_span = 5;
  CHECK_STATUS(datamunge_stats_process_capability_individuals(x, 4, &o, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "process_capability: invalid moving-range span");
  return check_finish();
}
