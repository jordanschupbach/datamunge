/* C tests for stats/classifier_plots.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/classifier_plots.h>

#include <math.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }
static int text_starts(datamunge_text t, const char* s) { return t.size >= strlen(s) && memcmp(t.data, s, strlen(s)) == 0; }

static datamunge_status right_half(void* user, double x, double y, size_t* out) {
  (void)user, (void)y;
  *out = x > 0 ? 1 : 0;
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, double x, double y, size_t* out) {
  (void)user, (void)x, (void)y, (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "classifier failed");
}

static datamunge_status feature_sum(void* user, const double* f, size_t n, size_t* out) {
  size_t* calls = (size_t*)user;
  double s = 0;
  size_t k;
  for (k = 0; k < n; ++k) s += f[k];
  ++*calls;
  *out = s > 1 ? 1 : 0;
  return DATAMUNGE_OK;
}

static datamunge_status logistic_field(void* user, double x, double y, const double** probs, size_t* k) {
  double* buf = (double*)user;
  buf[1] = 1 / (1 + exp(-(x + y)));
  buf[0] = 1 - buf[1];
  *probs = buf, *k = 2;
  return DATAMUNGE_OK;
}

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  *b = datamunge_plot_RPlot_builder(plot);
  return plot;
}

int main(void) {
  const int truth[4] = {0, 0, 1, 1};
  const double scores[4] = {0.1, 0.4, 0.35, 0.8};
  const double* models[1] = {scores};
  const size_t lengths[1] = {4};
  const datamunge_text names[1] = {{"m", 1}};
  datamunge_plot_PlotBuilder b, b2;
  datamunge_plot_RPlot *plot, *plot2;
  datamunge_plot_PlotView v;

  { /* ROC, Youden, PR */
    datamunge_stats_RocCurve r;
    datamunge_stats_PrCurve pr;
    const int bad[2] = {0, 2}, one[2] = {1, 1};
    const double s2[2] = {0.5, 0.5}, inf[2] = {0.5, INFINITY};
    CHECK_OK(datamunge_stats_roc_curve(truth, 4, scores, 4, &r));
    CHECK(r.size == 5 && isinf(r.thresholds[0]) && r.thresholds[1] == 0.8 && r.thresholds[4] == 0.1);
    CHECK(r.fpr[2] == 0.5 && r.tpr[2] == 0.5 && r.tpr[3] == 1);
    CHECK_NEAR(r.auc, 0.75, 1e-15);
    CHECK(datamunge_stats_youden_index(r.fpr, r.size, r.tpr, r.size) == 1);
    datamunge_stats_RocCurve_free(&r);
    CHECK(r.fpr == NULL && r.size == 0);
    CHECK_OK(datamunge_stats_roc_curve(truth + 1, 2, s2, 2, &r));
    CHECK(r.size == 2 && r.auc == 0.5);
    datamunge_stats_RocCurve_free(&r);
    CHECK_STATUS(datamunge_stats_roc_curve(bad, 2, s2, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_roc_curve(truth + 1, 2, inf, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_roc_curve(one, 2, s2, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_roc_curve(truth, 4, scores, 3, &r), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_stats_pr_curve(truth, 4, scores, 4, &pr));
    CHECK(pr.size == 5 && pr.precision[0] == 1 && pr.precision[2] == 0.5);
    CHECK_NEAR(pr.average_precision, 0.5 + 0.5 * 2.0 / 3.0, 1e-15);
    CHECK(pr.prevalence == 0.5);
    datamunge_stats_PrCurve_free(&pr);
    CHECK_OK(datamunge_stats_pr_curve(one, 2, s2, 2, &pr)); /* only positives is fine */
    datamunge_stats_PrCurve_free(&pr);
  }

  { /* confusion matrix and per-class metrics */
    const datamunge_text t[3] = {{"a", 1}, {"a", 1}, {"b", 1}}, p[3] = {{"a", 1}, {"b", 1}, {"b", 1}};
    const datamunge_text dup[3] = {{"a", 1}, {"b", 1}, {"a", 1}}, only_a[1] = {{"a", 1}};
    datamunge_text* labels = NULL;
    size_t *counts = NULL, k = 0;
    const size_t* rows[2];
    const size_t lens[2] = {2, 2};
    double rates[4];
    datamunge_stats_ClassMetrics m[2];
    CHECK_OK(datamunge_stats_confusion_matrix(t, 3, p, 3, NULL, 0, &k, &labels, &counts));
    CHECK(k == 2 && text_is(labels[0], "a") && text_is(labels[1], "b"));
    CHECK(counts[0] == 1 && counts[1] == 1 && counts[2] == 0 && counts[3] == 1);
    rows[0] = counts, rows[1] = counts + 2;
    datamunge_stats_confusion_row_rates(rows, lens, 2, rates);
    CHECK(rates[0] == 0.5 && rates[1] == 0.5 && rates[2] == 0 && rates[3] == 1);
    CHECK_NEAR(datamunge_stats_confusion_accuracy(rows, lens, 2), 2.0 / 3.0, 1e-15);
    datamunge_stats_class_metrics(rows, 2, m);
    CHECK(m[0].precision == 1 && m[0].recall == 0.5 && m[0].support == 2);
    CHECK_NEAR(m[1].f1, 2 * 0.5 / 1.5, 1e-15);
    datamunge_free(labels);
    datamunge_free(counts);
    /* A repeated label: the last occurrence takes the counts. */
    CHECK_OK(datamunge_stats_confusion_matrix(t, 3, p, 3, dup, 3, &k, &labels, &counts));
    CHECK(k == 3 && counts[2 * 3 + 2] == 1 && counts[2 * 3 + 1] == 1 && counts[1 * 3 + 1] == 1 && counts[0] == 0);
    datamunge_free(labels);
    datamunge_free(counts);
    CHECK_STATUS(datamunge_stats_confusion_matrix(t, 3, p, 3, only_a, 1, &k, &labels, &counts),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_confusion_matrix(t, 3, p, 2, NULL, 0, &k, &labels, &counts),
                 DATAMUNGE_INVALID_ARGUMENT);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_confusion_matrix(&b, t, 3, p, 3, false, NULL, 0));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "Confusion matrix (accuracy 66.7%)") && text_is(v.x_label, "predicted"));
    datamunge_plot_RPlot_free(plot);
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_class_metrics(&b, t, 3, p, 3));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_x_tick_labels == 2 && text_is(v.x_tick_labels[0], "a (n = 2)"));
    datamunge_plot_RPlot_free(plot);
  }

  { /* calibration, thresholds, gains, KS, decision and cost curves */
    const int t4[4] = {0, 1, 1, 0};
    const double p4[4] = {0.1, 0.9, 0.8, 0.3}, out_of_range[4] = {0.1, 1.5, 0.8, 0.3}, th[1] = {0.5},
                 bad_th[1] = {1.0};
    datamunge_stats_CalibrationCurve c;
    datamunge_stats_ThresholdCurve tc;
    datamunge_stats_GainsCurve g;
    datamunge_stats_KsSeparation ks;
    datamunge_stats_DecisionCurve d;
    datamunge_stats_RocCurve r;
    datamunge_stats_CostCurve cc;
    CHECK_OK(datamunge_stats_calibration_curve(t4, 4, p4, 4, 2, &c));
    CHECK(c.size == 2 && c.count[0] == 2 && c.observed[0] == 0 && c.observed[1] == 1);
    CHECK_NEAR(c.mean_predicted[1], 0.85, 1e-15);
    CHECK_NEAR(c.ece, 0.175, 1e-15);
    CHECK_NEAR(c.brier, 0.0375, 1e-15);
    CHECK(c.lower[0] == 0 && c.upper[1] == 1);
    datamunge_stats_CalibrationCurve_free(&c);
    CHECK_STATUS(datamunge_stats_calibration_curve(t4, 4, out_of_range, 4, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_stats_threshold_curve(truth, 4, scores, 4, &tc));
    CHECK(tc.size == 4 && tc.thresholds[0] == 0.1 && tc.thresholds[3] == 0.8 && tc.sensitivity[3] == 0.5);
    CHECK(tc.precision[3] == 1 && tc.specificity[0] == 0);
    datamunge_stats_ThresholdCurve_free(&tc);
    CHECK_OK(datamunge_stats_gains_curve(truth, 4, scores, 4, &g));
    CHECK(g.size == 5 && isnan(g.lift[0]) && g.lift[1] == 2 && g.share_captured[3] == 1);
    datamunge_stats_GainsCurve_free(&g);
    CHECK_OK(datamunge_stats_ks_separation(truth, 4, scores, 4, &ks));
    CHECK(ks.statistic == 0.5 && ks.at_score == 0.1);
    CHECK_OK(datamunge_stats_decision_curve(truth, 4, scores, 4, th, 1, &d));
    CHECK(d.size == 1 && d.net_benefit[0] == 0.25 && d.treat_all[0] == 0);
    datamunge_stats_DecisionCurve_free(&d);
    CHECK_OK(datamunge_stats_decision_curve(truth, 4, scores, 4, NULL, 0, &d));
    CHECK(d.size == 99 && d.thresholds[0] == 0.01);
    datamunge_stats_DecisionCurve_free(&d);
    CHECK_STATUS(datamunge_stats_decision_curve(truth, 4, scores, 4, bad_th, 1, &d), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_OK(datamunge_stats_roc_curve(truth, 4, scores, 4, &r));
    CHECK_OK(datamunge_stats_cost_curve(r.fpr, r.size, r.tpr, r.size, 3, &cc));
    CHECK(cc.size == 3 && cc.envelope[0] == 0 && cc.envelope[1] == 0.25 && cc.envelope[2] == 0);
    CHECK_NEAR(cc.area, 0.125, 1e-15);
    datamunge_stats_CostCurve_free(&cc);
    datamunge_stats_RocCurve_free(&r);
  }

  { /* multiclass ROC */
    const size_t t3[3] = {0, 1, 2};
    const double r0[3] = {1, 0, 0}, r1[3] = {0, 1, 0}, r2[3] = {0, 0, 1};
    const double* probs[3] = {r0, r1, r2};
    const size_t lens[3] = {3, 3, 3}, short_lens[3] = {3, 2, 3};
    datamunge_stats_MulticlassRoc m;
    datamunge_stats_RocCurveView per[3], micro;
    const datamunge_text classes[3] = {{"x", 1}, {"y", 1}, {"z", 1}};
    size_t k;
    CHECK_OK(datamunge_stats_multiclass_roc(t3, 3, probs, lens, 3, &m));
    CHECK(m.classes == 3 && m.macro_auc == 1 && m.micro.auc == 1 && m.macro_size == 201 && m.macro_tpr[0] == 1);
    for (k = 0; k < 3; ++k)
      per[k].fpr = m.per_class[k].fpr, per[k].n_fpr = m.per_class[k].size, per[k].tpr = m.per_class[k].tpr,
      per[k].n_tpr = m.per_class[k].size, per[k].auc = m.per_class[k].auc;
    micro.fpr = m.micro.fpr, micro.n_fpr = m.micro.size, micro.tpr = m.micro.tpr, micro.n_tpr = m.micro.size;
    micro.auc = m.micro.auc;
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_multiclass_roc(&b, classes, 3, per, 3, &micro, m.macro_fpr, m.macro_size, m.macro_tpr,
                                                 m.macro_size, m.macro_auc));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_legend == 5 && text_is(v.legend_labels[0], "x: AUC 1.000") &&
          text_is(v.legend_labels[4], "macro average: AUC 1.000"));
    datamunge_plot_RPlot_free(plot);
    plot = fresh(&b);
    CHECK_STATUS(datamunge_stats_plot_multiclass_roc(&b, classes, 2, per, 3, &micro, m.macro_fpr, m.macro_size,
                                                     m.macro_tpr, m.macro_size, m.macro_auc),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);
    datamunge_stats_MulticlassRoc_free(&m);
    CHECK_STATUS(datamunge_stats_multiclass_roc(t3, 3, probs, short_lens, 3, &m), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_multiclass_roc(t3, 3, probs, lens, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  }

  { /* binary plots */
    datamunge_stats_RocPlotOptions o = {false, 0.95, true, true, false, 0.0};
    const size_t two[1] = {3};
    const size_t classes_t[4] = {0, 0, 1, 1};
    const datamunge_text classes[2] = {{"neg", 3}, {"pos", 3}};
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_roc(&b, truth, 4, models, lengths, 1, names, 1, &o));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "ROC curve") && v.n_legend == 1 && text_is(v.legend_labels[0], "m: AUC 0.750"));
    CHECK(v.n_series == 3 && v.n_ablines == 1); /* band, curve, Youden point */
    datamunge_plot_RPlot_free(plot);
    o.auc_ci = true, o.band = false;
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_roc(&b, truth, 4, models, lengths, 1, NULL, 0, &o));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_starts(v.legend_labels[0], "1: AUC 0.750 (") && v.n_series == 2);
    datamunge_plot_RPlot_free(plot);
    plot = fresh(&b);
    CHECK_STATUS(datamunge_stats_plot_roc(&b, truth, 4, models, lengths, 1, names, 0 + 1, &o), DATAMUNGE_OK);
    CHECK_STATUS(datamunge_stats_plot_roc(&b, truth, 4, models, lengths, 0, NULL, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STATUS(datamunge_stats_plot_roc(&b, truth, 4, models, two, 1, NULL, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_precision_recall(&b, truth, 4, models, lengths, 1, names, 1));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.legend_labels[0], "m: AP 0.833") && v.n_ablines == 1 && v.series[0].nx == 8);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_calibration(&b, truth, 4, models, lengths, 1, names, 1, 2));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "Reliability diagram") && v.n_y_tick_labels == 6 && text_starts(v.legend_labels[0], "m: ECE "));
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_thresholds(&b, truth, 4, scores, 4));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_series == 4 && text_is(v.series[3].label, "F1") && v.n_ablines == 1);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    plot2 = fresh(&b2);
    CHECK_OK(datamunge_stats_plot_gains_lift(&b, &b2, truth, 4, models, lengths, 1, names, 1));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_series == 3 && text_is(v.series[2].label, "m"));
    datamunge_plot_RPlot_view(plot2, &v);
    CHECK(text_is(v.title, "Lift") && v.n_series == 1 && v.series[0].nx == 4 && v.series[0].y[0] == 2);
    datamunge_plot_RPlot_free(plot);
    datamunge_plot_RPlot_free(plot2);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_det(&b, truth, 4, models, lengths, 1, names, 1));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "Detection error trade-off") && v.n_x_tick_labels > 0 && v.n_series == 2);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_ks(&b, truth, 4, scores, 4));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "KS separation: D = 0.5"));
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_score_histograms(&b, classes_t, 4, scores, 4, classes, 2, 4));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_legend == 2 && text_is(v.legend_labels[1], "pos"));
    CHECK_STATUS(datamunge_stats_plot_score_histograms(&b, classes_t, 4, scores, 4, classes, 1, 4),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_decision_curve(&b, truth, 4, models, lengths, 1, names, 1));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(v.n_legend == 3 && text_is(v.legend_labels[1], "treat all"));
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_cost_curve(&b, truth, 4, models, lengths, 1, names, 1));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_starts(v.legend_labels[0], "m: area ") && v.settings->y_max == 0.6);
    datamunge_plot_RPlot_free(plot);
  }

  { /* regions */
    const double x[3] = {-1, 1, 0.5}, y[3] = {0, 0, 1}, box[4] = {-1, 1, -1, 1}, base[3] = {0, 0, 0.5};
    const size_t t[3] = {0, 1, 0}, predicted[3] = {0, 1, 1}, bad_t[3] = {0, 1, 5};
    const datamunge_text classes[2] = {{"left", 4}, {"right", 5}};
    datamunge_stats_DecisionRegionOptions o;
    datamunge_stats_ProbabilitySurfaceOptions so;
    const double levels[3] = {0, 0.5, 1};
    double field_buf[2], got[4];
    const double r0[2] = {0, 0}, r1[2] = {1, 0}, r2[2] = {0, 2}, r3[2] = {1, 2};
    const double* data[4] = {r0, r1, r2, r3};
    const size_t dl[4] = {2, 2, 2, 2}, dt[4] = {0, 0, 1, 1};
    size_t wrong = 0, calls = 0;
    memset(&o, 0, sizeof o);
    o.resolution = 4, o.title = datamunge_text_of("Regions"), o.x_label = datamunge_text_of("x1");
    o.y_label = datamunge_text_of("x2"), o.legend = true;
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_decision_regions(&b, right_half, NULL, x, 3, y, 3, t, 3, classes, 2, &o));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "Regions") && text_is(v.subtitle, "1 of 3 points misclassified") && v.n_legend == 2);
    datamunge_plot_RPlot_free(plot);
    plot = fresh(&b);
    CHECK_STATUS(datamunge_stats_plot_decision_regions(&b, failing, NULL, x, 3, y, 3, t, 3, classes, 2, &o),
                 DATAMUNGE_RUNTIME_ERROR);
    CHECK_STATUS(datamunge_stats_plot_decision_regions(&b, right_half, NULL, x, 3, y, 3, bad_t, 3, classes, 2, &o),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);
    CHECK_OK(datamunge_stats_decision_region_box(x, 3, y, 3, got));
    CHECK_NEAR(got[0], -1.12, 1e-15);
    CHECK_NEAR(got[3], 1.08, 1e-15);
    CHECK_STATUS(datamunge_stats_decision_region_box(x, 3, y, 0, got), DATAMUNGE_INVALID_ARGUMENT);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_add_misclassifications(&b, x, 3, y, 3, t, 3, predicted, 3, &wrong));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(wrong == 1 && v.n_series == 3 && v.series[1].nx == 1 && v.series[1].x[0] == 0.5);
    CHECK_STATUS(datamunge_stats_add_misclassifications(&b, x, 3, y, 2, t, 3, predicted, 3, &wrong),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);

    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_decision_regions_slice(&b, feature_sum, &calls, base, 3, 0, 1, box, classes, 2, 4,
                                                         NULL, 0));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(calls == 16 && text_is(v.subtitle, "held: x3 = 0.5") && text_is(v.x_label, "x1") && v.n_legend == 2);
    CHECK_STATUS(datamunge_stats_plot_decision_regions_slice(&b, feature_sum, &calls, base, 3, 1, 1, box, classes, 2,
                                                             4, NULL, 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);

    calls = 0;
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_decision_regions_pca(&b, data, dl, 4, dt, 4, feature_sum, &calls, classes, 2, 3));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(calls == 9 + 8 && text_starts(v.x_label, "PC1 (80.0% of variance)"));
    datamunge_plot_RPlot_free(plot);

    so.class_index = 1, so.resolution = 6, so.levels = levels, so.n_levels = 3, so.boundaries = true;
    plot = fresh(&b);
    CHECK_OK(datamunge_stats_plot_probability_surface(&b, logistic_field, field_buf, box, &so));
    datamunge_plot_RPlot_view(plot, &v);
    CHECK(text_is(v.title, "Class probability surface") && v.n_series > 0);
    so.class_index = 2;
    CHECK_STATUS(datamunge_stats_plot_probability_surface(&b, logistic_field, field_buf, box, &so),
                 DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(plot);
  }
  return check_finish();
}
