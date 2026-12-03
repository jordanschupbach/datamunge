/** @file acceptance_plots.c
 *  @brief OC, AOQ, ATI and ASN curves (C port of acceptance_plots.cpp).
 */
#include <datamunge/stats/acceptance_plots.h>

#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "detail/model_plot_helpers.h"

#include <math.h>
#include <string.h>

#define TRY_GOTO(expr)                            \
  do {                                            \
    if ((st = (expr)) != DATAMUNGE_OK) goto done; \
  } while (0)

static const datamunge_plot_RGB kBlue = {37, 99, 235, 1.0};
static const datamunge_plot_RGB kLight = {156, 163, 175, 0.8};
static const datamunge_plot_RGB kInk = {17, 24, 39, 1.0};

static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_acceptance_sampling: out of memory");
}

static datamunge_status set_buffer(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, datamunge_text_buffer* b) {
  datamunge_status st;
  if (b->failed) {
    datamunge_text_buffer_free(b);
    return no_memory();
  }
  st = datamunge_plot_set_text(p, f, datamunge_text_n(b->data ? b->data : "", b->size));
  datamunge_text_buffer_free(b);
  return st;
}

static datamunge_status set_str(datamunge_plot_PlotBuilder* p, datamunge_plot_TextField f, const char* s) {
  return datamunge_plot_set_text(p, f, datamunge_text_of(s));
}

/** Labels and limits shared by the four panels. */
static datamunge_status finish(datamunge_plot_PlotBuilder* p, const char* title, datamunge_text_buffer* sub,
                               const char* q, const char* ylab, double pmax, double ytop) {
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_TITLE, title));
  DATAMUNGE_TRY(set_buffer(p, DATAMUNGE_PLOT_SUBTITLE, sub));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_X_LABEL, q));
  DATAMUNGE_TRY(set_str(p, DATAMUNGE_PLOT_Y_LABEL, ylab));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(datamunge_plot_settings(p), 0, pmax));
  return datamunge_plot_PlotSettings_set_y_limits(datamunge_plot_settings(p), 0, ytop);
}

static size_t peak(const double* v, size_t n) {
  size_t i, k = 0;
  for (i = 1; i < n; ++i)
    if (v[k] < v[i]) k = i;
  return k;
}

static datamunge_status dp_acceptance(const datamunge_stats_DoublePlan* dp, double p,
                                      const datamunge_stats_SamplingOptions* so, double* out) {
  datamunge_stats_DoublePerformance d;
  DATAMUNGE_TRY(datamunge_stats_double_plan_performance(*dp, p, 0, so, &d));
  *out = d.acceptance;
  return DATAMUNGE_OK;
}

#define NP 301

datamunge_status datamunge_stats_plot_acceptance_sampling(datamunge_plot_PlotBuilder* oc,
                                                         datamunge_plot_PlotBuilder* aq,
                                                         datamunge_plot_PlotBuilder* at,
                                                         datamunge_plot_PlotBuilder* as,
                                                         datamunge_stats_AttributePlan single,
                                                         const datamunge_stats_DoublePlan* dp,
                                                         const datamunge_stats_AcceptancePlotOptions* o) {
  static const datamunge_plot_RGB c2 = {220, 38, 38, 1.0};
  static const datamunge_plot_RGB blue_half = {37, 99, 235, 0.5}, red_half = {220, 38, 38, 0.5};
  const datamunge_text empty = {"", 0};
  datamunge_stats_SamplingOptions so;
  int poisson;
  double pmax, N, top, amax, v;
  double* buf = NULL;
  double *ps, *oc1, *aoq1, *ati1, *asn1, *oc2, *aoq2, *ati2, *asn2;
  datamunge_text_buffer l1 = {0}, l2 = {0}, risk = {0}, t = {0};
  const char* q;
  size_t i, k1;
  datamunge_status st;
  if (o->model == DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_acceptance_sampling: use the binomial or Poisson model");
  if (o->lot_size < single.n || (dp && o->lot_size < dp->n1 + dp->n2))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_acceptance_sampling: lot size smaller than the sample");
  so.model = o->model, so.lot_size = 0, so.max_sample = 1000000;
  poisson = o->model == DATAMUNGE_STATS_SAMPLING_POISSON;
  pmax = o->max_quality;
  if (!isfinite(pmax)) {
    pmax = 1e-4;
    for (;;) {
      double a;
      int more;
      if (!(pmax < (poisson ? 50.0 : 1.0))) break;
      DATAMUNGE_TRY(datamunge_stats_acceptance_probability(single, pmax, &so, &a));
      more = a > 0.01;
      if (!more && dp) {
        DATAMUNGE_TRY(dp_acceptance(dp, pmax, &so, &a));
        more = a > 0.01;
      }
      if (!more) break;
      pmax *= 1.05;
    }
    if (!poisson) pmax = 1.0 < pmax ? 1.0 : pmax;
  }
  if (!(pmax > 0)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_acceptance_sampling: maximum quality must be positive");
  buf = (double*)datamunge_alloc(9 * NP * sizeof(double));
  if (!buf) return no_memory();
  ps = buf, oc1 = buf + NP, aoq1 = buf + 2 * NP, ati1 = buf + 3 * NP, asn1 = buf + 4 * NP;
  oc2 = buf + 5 * NP, aoq2 = buf + 6 * NP, ati2 = buf + 7 * NP, asn2 = buf + 8 * NP;
  datamunge_stats_detail_linspace(0.0, pmax, NP, ps);
  N = (double)o->lot_size;
  for (i = 0; i < NP; ++i) {
    const double p = ps[i];
    double pa;
    TRY_GOTO(datamunge_stats_acceptance_probability(single, p, &so, &pa));
    oc1[i] = pa, aoq1[i] = p * pa * (N - (double)single.n) / N;
    ati1[i] = (double)single.n + (1 - pa) * (N - (double)single.n);
    asn1[i] = (double)single.n;
    if (dp) {
      datamunge_stats_DoublePerformance d;
      TRY_GOTO(datamunge_stats_double_plan_performance(*dp, p, o->lot_size, &so, &d));
      oc2[i] = d.acceptance, aoq2[i] = d.aoq, ati2[i] = d.ati, asn2[i] = d.asn;
    }
  }
  datamunge_text_appendf(&l1, "single n=%zu, c=%zu", single.n, single.c);
  if (dp) datamunge_text_appendf(&l2, "double (%zu,%zu,%zu; %zu,%zu)", dp->n1, dp->c1, dp->r1, dp->n2, dp->c2);
  if (l1.failed || l2.failed) {
    st = no_memory();
    goto done;
  }
  q = poisson ? "Defects per unit" : "Incoming fraction nonconforming";
  /* OC. */
  TRY_GOTO(datamunge_plot_line(oc, ps, NP, oc1, NP, datamunge_text_n(l1.data, l1.size), kBlue, 2.2));
  if (dp) TRY_GOTO(datamunge_plot_line(oc, ps, NP, oc2, NP, datamunge_text_n(l2.data, l2.size), c2, 2.2));
  if (isfinite(o->aql)) {
    const double y = 1 - o->producer_risk;
    TRY_GOTO(datamunge_plot_points(oc, &o->aql, 1, &y, 1, empty, kInk, 7));
    TRY_GOTO(datamunge_plot_abline_v(oc, o->aql, kLight, 1.0));
    TRY_GOTO(datamunge_stats_acceptance_probability(single, o->aql, &so, &v));
    datamunge_text_appendf(&risk, "P(accept) at AQL %g: %.3f", o->aql, v);
    if (dp) {
      TRY_GOTO(dp_acceptance(dp, o->aql, &so, &v));
      datamunge_text_appendf(&risk, " / %.3f", v);
    }
  }
  if (isfinite(o->rql)) {
    TRY_GOTO(datamunge_plot_points(oc, &o->rql, 1, &o->consumer_risk, 1, empty, kInk, 7));
    TRY_GOTO(datamunge_plot_abline_v(oc, o->rql, kLight, 1.0));
    TRY_GOTO(datamunge_stats_acceptance_probability(single, o->rql, &so, &v));
    datamunge_text_appendf(&risk, "%sat RQL %g: %.3f", risk.size == 0 ? "P(accept) " : "; ", o->rql, v);
    if (dp) {
      TRY_GOTO(dp_acceptance(dp, o->rql, &so, &v));
      datamunge_text_appendf(&risk, " / %.3f", v);
    }
  }
  if (risk.size == 0 && !risk.failed) datamunge_text_append(&risk, datamunge_text_of("probability of accepting the lot"));
  TRY_GOTO(finish(oc, "Operating characteristic", &risk, q, "P(accept)", pmax, 1.05));
  /* AOQ. */
  k1 = peak(aoq1, NP);
  TRY_GOTO(datamunge_plot_line(aq, ps, NP, aoq1, NP, empty, kBlue, 2.2));
  TRY_GOTO(datamunge_plot_abline(aq, aoq1[k1], 0.0, blue_half, 1.0));
  datamunge_text_appendf(&t, "AOQL %.4f at p = %.3f", aoq1[k1], ps[k1]);
  top = aoq1[k1];
  if (dp) {
    const size_t k2 = peak(aoq2, NP);
    TRY_GOTO(datamunge_plot_line(aq, ps, NP, aoq2, NP, empty, c2, 2.2));
    TRY_GOTO(datamunge_plot_abline(aq, aoq2[k2], 0.0, red_half, 1.0));
    datamunge_text_appendf(&t, " / %.4f at %.3f", aoq2[k2], ps[k2]);
    top = top < aoq2[k2] ? aoq2[k2] : top;
  }
  TRY_GOTO(finish(aq, "Average outgoing quality", &t, q, "AOQ", pmax, 1.2 * top));
  /* ATI. */
  TRY_GOTO(datamunge_plot_line(at, ps, NP, ati1, NP, empty, kBlue, 2.2));
  if (dp) TRY_GOTO(datamunge_plot_line(at, ps, NP, ati2, NP, empty, c2, 2.2));
  TRY_GOTO(datamunge_plot_abline(at, N, 0.0, kLight, 1.0));
  datamunge_text_appendf(&t, "rejected lots screened; lot size %zu", o->lot_size);
  TRY_GOTO(finish(at, "Average total inspection", &t, q, "Items inspected per lot", pmax, 1.08 * N));
  /* ASN. */
  TRY_GOTO(datamunge_plot_line(as, ps, NP, asn1, NP, empty, kBlue, 2.2));
  amax = (double)single.n;
  datamunge_text_appendf(&t, "single plan: always %zu", single.n);
  if (dp) {
    size_t k, mn = 0;
    TRY_GOTO(datamunge_plot_line(as, ps, NP, asn2, NP, empty, c2, 2.2));
    k = peak(asn2, NP);
    amax = amax < asn2[k] ? asn2[k] : amax;
    for (i = 1; i < NP; ++i)
      if (asn2[i] < asn2[mn]) mn = i;
    datamunge_text_appendf(&t, "; double: %.1f to %.1f", asn2[mn], asn2[k]);
  }
  TRY_GOTO(finish(as, "Average sample number", &t, q, "Items sampled per lot", pmax, 1.25 * amax));
  st = DATAMUNGE_OK;
done:
  datamunge_free(buf);
  datamunge_text_buffer_free(&l1);
  datamunge_text_buffer_free(&l2);
  datamunge_text_buffer_free(&risk);
  datamunge_text_buffer_free(&t);
  return st;
}
