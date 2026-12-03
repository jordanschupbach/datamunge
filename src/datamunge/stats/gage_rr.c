/** @file gage_rr.c
 *  @brief Two-way crossed random-effects ANOVA for gage R&R studies. */
#include <datamunge/stats/gage_rr.h>

#include <datamunge/base/alloc.h>
#include <datamunge/random/distributions.h>

#include <math.h>
#include <string.h>

static double max0(double x) { return 0.0 < x ? x : 0.0; }

/* Upper-tail F probability; 0 for an infinite positive F, NaN otherwise when not finite. */
static datamunge_status f_p(double f, double d1, double d2, double* out) {
  if (isfinite(f)) {
    double c = 0;
    DATAMUNGE_TRY(datamunge_random_f_cdf(f, d1, d2, &c));
    *out = 1 - c;
  } else {
    *out = f > 0 ? 0.0 : NAN;
  }
  return DATAMUNGE_OK;
}

static datamunge_status row(datamunge_stats_GageAnovaRow* r, const char* source, double df, double ss, double ms,
                            double f, double p) {
  r->source = source;
  r->df = df;
  r->sum_of_squares = ss;
  r->mean_square = ms;
  r->f = f;
  r->p_value = p;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_gage_rr(const double* values, size_t n, size_t parts, size_t operators,
                                         size_t replicates, const datamunge_stats_GageOptions* options,
                                         datamunge_stats_GageStudy* out) {
  const size_t p = parts, o = operators, r = replicates;
  if (p < 2 || o < 2 || r < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gage_rr: need at least 2 parts, 2 operators and 2 replicates");
  int ok = n == p * o * r;
  for (size_t i = 0; i < n && ok; ++i) ok = isfinite(values[i]);
  if (!ok) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gage_rr: need parts x operators x replicates finite values");
  if (!(options->study_multiplier > 0) || (!isnan(options->tolerance) && !(options->tolerance > 0)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gage_rr: multiplier and tolerance must be positive");
  const double pd = (double)p, od = (double)o, rd = (double)r;
  double* buf = (double*)datamunge_calloc(p + o + p * o, sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "gage_rr: out of memory");
  double *part = buf, *op = part + p, *cell = op + o;
  double grand = 0;
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < o; ++j)
      for (size_t k = 0; k < r; ++k) {
        const double y = values[(i * o + j) * r + k];
        part[i] += y / (od * rd), op[j] += y / (pd * rd), cell[i * o + j] += y / rd;
        grand += y / (pd * od * rd);
      }
  double ssp = 0, sso = 0, sspo = 0, sse = 0;
  for (size_t i = 0; i < p; ++i) ssp += od * rd * (part[i] - grand) * (part[i] - grand);
  for (size_t j = 0; j < o; ++j) sso += pd * rd * (op[j] - grand) * (op[j] - grand);
  for (size_t i = 0; i < p; ++i)
    for (size_t j = 0; j < o; ++j) {
      const double d = cell[i * o + j] - part[i] - op[j] + grand;
      sspo += rd * d * d;
      for (size_t k = 0; k < r; ++k) {
        const double e = values[(i * o + j) * r + k] - cell[i * o + j];
        sse += e * e;
      }
    }
  datamunge_free(buf);
  const double dfp = pd - 1, dfo = od - 1, dfpo = dfp * dfo, dfe = pd * od * (rd - 1);
  const double msp = ssp / dfp, mso = sso / dfo, mspo = sspo / dfpo, mse = sse / dfe;
  if (!(msp + mso + mspo + mse > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gage_rr: the measurements do not vary");
  datamunge_stats_GageStudy g;
  memset(&g, 0, sizeof g);
  g.parts = p, g.operators = o, g.replicates = r;
  const double f_int = mspo / mse;
  double p_int = 0.0;
  if (mse > 0) DATAMUNGE_TRY(f_p(f_int, dfpo, dfe, &p_int));
  g.interaction_pooled = p_int > options->pool_interaction_above;
  double var_e = 0, var_po = 0, var_o = 0, var_p = 0, pv = 0;
  if (!g.interaction_pooled) {
    DATAMUNGE_TRY(f_p(msp / mspo, dfp, dfpo, &pv));
    row(&g.anova[0], "Part", dfp, ssp, msp, msp / mspo, pv);
    DATAMUNGE_TRY(f_p(mso / mspo, dfo, dfpo, &pv));
    row(&g.anova[1], "Operator", dfo, sso, mso, mso / mspo, pv);
    row(&g.anova[2], "Part x Operator", dfpo, sspo, mspo, f_int, p_int);
    row(&g.anova[3], "Repeatability", dfe, sse, mse, NAN, NAN);
    g.anova_count = 4;
    var_e = mse;
    var_po = max0((mspo - mse) / rd);
    var_o = max0((mso - mspo) / (pd * rd));
    var_p = max0((msp - mspo) / (od * rd));
  } else {
    const double dfr = dfpo + dfe, msr = (sspo + sse) / dfr;
    DATAMUNGE_TRY(f_p(msp / msr, dfp, dfr, &pv));
    row(&g.anova[0], "Part", dfp, ssp, msp, msp / msr, pv);
    DATAMUNGE_TRY(f_p(mso / msr, dfo, dfr, &pv));
    row(&g.anova[1], "Operator", dfo, sso, mso, mso / msr, pv);
    row(&g.anova[2], "Repeatability", dfr, sspo + sse, msr, NAN, NAN);
    g.anova_count = 3;
    var_e = msr;
    var_o = max0((mso - msr) / (pd * rd));
    var_p = max0((msp - msr) / (od * rd));
  }
  const double reproducibility = var_o + var_po, gage = var_e + reproducibility, total = gage + var_p;
  static const char* const names[7] = {"Total Gage R&R", "Repeatability", "Reproducibility", "Operator",
                                       "Operator x Part", "Part-to-Part", "Total Variation"};
  const double vs[7] = {gage, var_e, reproducibility, var_o, var_po, var_p, total};
  for (int i = 0; i < 7; ++i) {
    datamunge_stats_GageComponent* c = &g.components[i];
    const double v = vs[i];
    c->source = names[i];
    c->variance = v;
    c->percent_contribution = 100 * v / total;
    c->sd = sqrt(v);
    c->study_variation = options->study_multiplier * c->sd;
    c->percent_study_variation = 100 * c->sd / sqrt(total);
    c->percent_tolerance = isnan(options->tolerance) ? NAN : 100 * c->study_variation / options->tolerance;
  }
  if (gage > 0) {
    const double cats = floor(1.41 * sqrt(var_p) / sqrt(gage));
    g.distinct_categories = 1.0 < cats ? cats : 1.0;
  } else {
    g.distinct_categories = INFINITY;
  }
  *out = g;
  return DATAMUNGE_OK;
}
