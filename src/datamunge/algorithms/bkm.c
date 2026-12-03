/** @file bkm.c
 *  @brief Positive-digit BKM-style logarithms and exponentials (see bkm.h).
 */
#include <datamunge/algorithms/bkm.h>

#include "../base/platform/thread.h"

#include <math.h>
#include <string.h>

static double table[DATAMUNGE_ALGORITHMS_BKM_TERMS];
static datamunge_algorithms_BkmDomain domain;
static datamunge_once table_once = DATAMUNGE_ONCE_INIT;

static void init_table(void) {
  for (int k = 0; k < DATAMUNGE_ALGORITHMS_BKM_TERMS; ++k) table[k] = log1p(ldexp(1., -k));
  domain.terms = DATAMUNGE_ALGORITHMS_BKM_TERMS;
  domain.max_argument = 1;
  domain.max_exponent = 0;
  for (int k = 0; k < domain.terms; ++k) {
    domain.max_argument += ldexp(domain.max_argument, -k);
    domain.max_exponent += table[k];
  }
}

const double* datamunge_algorithms_bkm_table(void) {
  datamunge_call_once(&table_once, init_table);
  return table;
}

datamunge_algorithms_BkmDomain datamunge_algorithms_bkm_domain(void) {
  datamunge_call_once(&table_once, init_table);
  return domain;
}

datamunge_status datamunge_algorithms_bkm_run(double input, bool logarithm, int terms,
                                              datamunge_algorithms_BkmStep* steps, double* product_out,
                                              double* log_sum_out) {
  const datamunge_algorithms_BkmDomain d = datamunge_algorithms_bkm_domain();
  if (terms < 1 || terms > d.terms) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "BKM terms must be in [1,53]");
  if (!isfinite(input) || input < (logarithm ? 1. : 0.) || input > (logarithm ? d.max_argument : d.max_exponent))
    return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "BKM input outside the unreduced positive-digit domain");
  double product = 1, log_sum = 0;
  for (int k = 0; k < terms; ++k) {
    const double candidate_product = product + ldexp(product, -k);
    const double candidate_log = log_sum + table[k];
    const bool accepted = logarithm ? candidate_product <= input : candidate_log <= input;
    if (accepted) {
      product = candidate_product;
      log_sum = candidate_log;
    }
    if (steps) {
      steps[k].shift = k;
      steps[k].candidate_product = candidate_product;
      steps[k].candidate_log = candidate_log;
      steps[k].accepted = accepted;
      steps[k].product = product;
      steps[k].log_sum = log_sum;
    }
  }
  *product_out = product;
  *log_sum_out = log_sum;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bkm_ln(double v, double* out) {
  double product = 1;
  return datamunge_algorithms_bkm_run(v, true, DATAMUNGE_ALGORITHMS_BKM_TERMS, NULL, &product, out);
}

datamunge_status datamunge_algorithms_bkm_exp(double y, double* out) {
  double log_sum = 0;
  return datamunge_algorithms_bkm_run(y, false, DATAMUNGE_ALGORITHMS_BKM_TERMS, NULL, out, &log_sum);
}

static datamunge_status trace(double x, bool logarithm, int terms, datamunge_algorithms_BkmTrace* out) {
  memset(out, 0, sizeof *out);
  out->input = x;
  out->logarithm = logarithm;
  double product = 1, log_sum = 0;
  DATAMUNGE_TRY(datamunge_algorithms_bkm_run(x, logarithm, terms, out->steps, &product, &log_sum));
  out->value = logarithm ? log_sum : product;
  out->step_count = (size_t)terms;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_bkm_ln_trace(double v, int terms, datamunge_algorithms_BkmTrace* out) {
  return trace(v, true, terms, out);
}

datamunge_status datamunge_algorithms_bkm_exp_trace(double y, int terms, datamunge_algorithms_BkmTrace* out) {
  return trace(y, false, terms, out);
}
