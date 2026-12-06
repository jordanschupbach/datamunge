/** @file jackknife_analysis.c
 *  @brief Named jackknife callbacks and native diagnostic graphics.
 */
#include <datamunge/stats/jackknife_analysis.h>
#include <datamunge/base/alloc.h>
#include <datamunge/vector.h>

#include <fenv.h>
#include <math.h>

/** @brief Returns the canonical arithmetic mean for the callback's sample.
 *  @param values,n Borrowed values and their count.
 *  @param out Receives the mean.
 *  @param context Unused callback state.
 *  @return DATAMUNGE_OK. */
static datamunge_status mean(const double* values, size_t n, double* out, void* context) {
  (void)context;
  *out = datamunge_vector_mean(values, n);
  return DATAMUNGE_OK;
}

/** @brief Returns the native median of the sample.
 *  @param values,n Borrowed values and their count.
 *  @param out Receives the median.
 *  @param context Unused callback state.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status median(const double* values, size_t n, double* out, void* context) {
  (void)context;
  return datamunge_vector_median(values, n, out);
}

/** @brief Squares the canonical sample standard deviation.
 *  @param values,n Borrowed values and their count.
 *  @param out Receives the sample variance.
 *  @param context Unused callback state.
 *  @return DATAMUNGE_OK. */
static datamunge_status sample_variance(const double* values, size_t n, double* out, void* context) {
  (void)context;
  const double sd = datamunge_vector_sd(values, n);
  *out = sd * sd;
  return DATAMUNGE_OK;
}

/** @brief Changes the denominator to n, with finite singleton variance zero.
 *  @param values,n Borrowed values and their count.
 *  @param out Receives the population variance.
 *  @param context Unused callback state.
 *  @return DATAMUNGE_OK. */
static datamunge_status population_variance(const double* values, size_t n, double* out, void* context) {
  if (n < 2) {
    *out = n == 1 && isfinite(values[0]) ? 0 : fabs(NAN);
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(sample_variance(values, n, out, context));
  *out *= ((double)n - 1) / (double)n;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_jackknife_statistic(int kind,
    datamunge_stats_SampleStatistic* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife statistic output");
  *out = NULL;
  switch (kind) {
    case DATAMUNGE_STATS_JACKKNIFE_MEAN: *out = mean; break;
    case DATAMUNGE_STATS_JACKKNIFE_POPULATION_VAR: *out = population_variance; break;
    case DATAMUNGE_STATS_JACKKNIFE_SAMPLE_VAR: *out = sample_variance; break;
    case DATAMUNGE_STATS_JACKKNIFE_MEDIAN: *out = median; break;
    default: return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife statistic kind");
  }
  return DATAMUNGE_OK;
}

/** @brief Adds the three native nodes and their two edges using the original labels.
 *  @param diagram Destination diagram.
 *  @param count,deleted Complete sample count and selected row index.
 *  @param observation,estimate,deletion,pseudo Values displayed by the nodes.
 *  @return First formatting or graphics status. */
static datamunge_status populate_diagram(datamunge_plot_Diagram* diagram, size_t count, size_t deleted,
    double observation, double estimate, double deletion, double pseudo) {
  char full_label[128], delete_label[128], pseudo_label[128];
  const int rounding = fegetround();
  const int changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
  const int full_size = datamunge_text_snprintf(full_label, sizeof full_label,
      "Full sample: n=%zu\nactual statistic %.6g", count, estimate);
  const int delete_size = datamunge_text_snprintf(delete_label, sizeof delete_label,
      "Delete index %zu: value %.6g\nactual statistic %.6g", deleted, observation, deletion);
  const int pseudo_size = datamunge_text_snprintf(pseudo_label, sizeof pseudo_label,
      "Algebraic pseudo-value %.6g\nnot an independent observation", pseudo);
  if (changed)
    fesetround(rounding);
  if (full_size < 0 || (size_t)full_size >= sizeof full_label || delete_size < 0 ||
      (size_t)delete_size >= sizeof delete_label || pseudo_size < 0 || (size_t)pseudo_size >= sizeof pseudo_label)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "jackknife diagram label format");

  datamunge_plot_DiagramNodeStyle style = datamunge_plot_DiagramNodeStyle_default();
  style.width = 6;
  const datamunge_text full = datamunge_text_of("full"), drop = datamunge_text_of("delete");
  const datamunge_text value = datamunge_text_of("pseudo"), empty = datamunge_text_of(NULL);
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, full, (datamunge_plot_DiagramPoint){0, 0},
      datamunge_text_n(full_label, (size_t)full_size), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, drop, (datamunge_plot_DiagramPoint){8, 0},
      datamunge_text_n(delete_label, (size_t)delete_size), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, value, (datamunge_plot_DiagramPoint){16, 0},
      datamunge_text_n(pseudo_label, (size_t)pseudo_size), &style));
  DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, full, drop, empty, NULL));
  return datamunge_plot_Diagram_edge(diagram, drop, value, empty, NULL);
}

datamunge_status datamunge_stats_jackknife_deletion_diagram(datamunge_cvec_f64 sample, double estimate,
    datamunge_cvec_f64 deletion, datamunge_cvec_f64 pseudo, size_t deleted, size_t max_elements,
    datamunge_plot_Diagram** out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife diagram output");
  *out = NULL;
  if (max_elements && sample.size > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife diagram complete cap");
  if (deleted >= sample.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "jackknife diagram deleted index");
  if (!sample.data || !deletion.data || !pseudo.data || deletion.size != sample.size ||
      pseudo.size != sample.size || !isfinite(estimate))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife diagram actual fields");

  const double observation = datamunge_cvec_f64_get(sample, deleted);
  const double loo = datamunge_cvec_f64_get(deletion, deleted);
  const double value = datamunge_cvec_f64_get(pseudo, deleted);
  if (!isfinite(observation) || !isfinite(loo) || !isfinite(value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife diagram actual fields");
  datamunge_plot_Diagram* diagram = NULL;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64, 1100, &diagram));
  const datamunge_status status = populate_diagram(diagram, sample.size, deleted, observation, estimate, loo, value);
  if (status == DATAMUNGE_OK)
    *out = diagram;
  else
    datamunge_plot_Diagram_free(diagram);
  return status;
}

/** @brief Copies a plot column only when the builder cannot borrow it contiguously.
 *  @param values Input column.
 *  @param data Receives a contiguous pointer.
 *  @param owned Receives a copy to free when packing is required.
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
static datamunge_status contiguous(datamunge_cvec_f64 values, const double** data, double** owned) {
  *data = values.data;
  if (values.stride == 1)
    return DATAMUNGE_OK;
  *owned = datamunge_calloc(values.size, sizeof(double));
  if (!*owned)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "jackknife influence column allocation");
  for (size_t i = 0; i < values.size; ++i)
    (*owned)[i] = datamunge_cvec_f64_get(values, i);
  *data = *owned;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_stats_jackknife_influence_plot(datamunge_plot_PlotBuilder* plot, datamunge_cvec_f64 sample,
    double estimate, datamunge_cvec_f64 deletion, size_t max_elements) {
  if (!plot || !plot->vt)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife influence plot builder");
  if (max_elements && sample.size > max_elements)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "jackknife complete display cap");
  if (!sample.size || !sample.data || !deletion.data || deletion.size != sample.size || !isfinite(estimate))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife influence complete values");
  for (size_t i = 0; i < sample.size; ++i)
    if (!isfinite(datamunge_cvec_f64_get(sample, i)) || !isfinite(datamunge_cvec_f64_get(deletion, i)))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "jackknife influence finite values");
  const double *x, *y = NULL;
  double *copy_x = NULL, *copy_y = NULL;
  datamunge_status status = contiguous(sample, &x, &copy_x);
  if (status == DATAMUNGE_OK)
    status = contiguous(deletion, &y, &copy_y);
  if (status == DATAMUNGE_OK)
    status = datamunge_plot_points(plot, x, sample.size, y, deletion.size, datamunge_text_of("actual leave-one-out"),
        (datamunge_plot_RGB){35, 95, 210, 1}, 4);
  datamunge_free(copy_y);
  datamunge_free(copy_x);
  if (status != DATAMUNGE_OK)
    return status;
  DATAMUNGE_TRY(datamunge_plot_abline(plot, estimate, 0, (datamunge_plot_RGB){210, 55, 40, 1}, 1.5));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("value of deleted observation")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("actual leave-one-out statistic"));
}
