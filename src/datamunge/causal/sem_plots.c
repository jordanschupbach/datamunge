/** @file sem_plots.c
 *  @brief Native structural coefficients and disturbance arrows. */
#include <datamunge/causal/sem_plots.h>

#include "dag_impl.h"
#include <datamunge/base/alloc.h>
#include <fenv.h>
#include <float.h>
#include <math.h>

/** @brief Space for a finite double's fixed decimal representation and a disturbance prefix. */
#define SEM_LABEL_SIZE (DBL_MAX_10_EXP + 64)

/** @brief Formats a path or disturbance label with the previous nearest-rounding behavior. */
static datamunge_text sem_label(char* buffer, const char* prefix, double value) {
#ifdef FE_TONEAREST
  const int rounding = fegetround();
  const bool changed = rounding >= 0 && rounding != FE_TONEAREST && fesetround(FE_TONEAREST) == 0;
#endif
  const int len = datamunge_text_snprintf(buffer, SEM_LABEL_SIZE, "%s%.2f", prefix, value);
#ifdef FE_TONEAREST
  if (changed) fesetround(rounding);
#endif
  return len < 0 ? datamunge_text_of(NULL) : datamunge_text_n(buffer, (size_t)len);
}

/** @brief Renders the coefficient arrows and each endogenous node's disturbance. */
static datamunge_status draw_paths(datamunge_plot_Diagram* diagram, const datamunge_causal_LinearSEM* model,
    const datamunge_plot_DiagramPoint* positions, const datamunge_text* names, bool standardized,
    datamunge_cmat_f64 covariance) {
  datamunge_plot_DiagramNodeStyle box = datamunge_plot_DiagramNodeStyle_default();
  box.width = 2.2;
  box.height = 0.8;
  box.font_size = 16;
  const size_t n = datamunge_causal_DAG_size(model->graph);
  char from[DAG_NODE_ID_SIZE], to[DAG_NODE_ID_SIZE], label[SEM_LABEL_SIZE];
  for (size_t v = 0; v < n; ++v)
    DATAMUNGE_TRY(datamunge_plot_Diagram_node(diagram, dag_node_id(to, v), positions[v], names[v], &box));

  for (size_t c = 0; c < n; ++c) {
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(model->graph, c);
    const datamunge_text id = dag_node_id(to, c);
    for (size_t i = 0; i < parents.size; ++i) {
      const size_t p = parents.data[i];
      const double b = datamunge_cmat_f64_get(model->coefficients, c, p);
      const double beta = b * sqrt(datamunge_cmat_f64_get(covariance, p, p)) /
                              sqrt(datamunge_cmat_f64_get(covariance, c, c));
      const double magnitude = fabs(beta);
      const datamunge_plot_RGB color = beta >= 0 ? (datamunge_plot_RGB){37, 99, 235, 1} : (datamunge_plot_RGB){220, 38, 38, 1};
      const datamunge_plot_DiagramStroke stroke = {color, 1.2 + 4.0 * (magnitude > 1.0 ? 1.0 : magnitude), true, false};
      const datamunge_text text = sem_label(label, "", standardized ? beta : b);
      if (!text.data) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sem_path: cannot format label");
      DATAMUNGE_TRY(datamunge_plot_Diagram_edge(diagram, dag_node_id(from, p), id, text, &stroke));
    }
  }
  const datamunge_plot_DiagramStroke dist = {{100, 116, 139, 1}, 1.4, true, false};
  for (size_t c = 0; c < n; ++c) {
    if (!datamunge_causal_DAG_parents(model->graph, c).size) continue;
    const double x = positions[c].x, y = positions[c].y;
    const double resid = datamunge_cvec_f64_get(model->residual_variances, c);
    const double shown = standardized ? resid / datamunge_cmat_f64_get(covariance, c, c) : resid;
    const datamunge_plot_DiagramPoint path[] = {{x, y + 1.3}, {x, y + 0.42}};
    DATAMUNGE_TRY(datamunge_plot_Diagram_path(diagram, path, 2, &dist));
    const datamunge_text text = sem_label(label, standardized ? "1 − R² = " : "residual var ", shown);
    if (!text.data) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sem_path: cannot format label");
    DATAMUNGE_TRY(datamunge_plot_Diagram_text(diagram, (datamunge_plot_DiagramPoint){x, y + 1.6},
                                             text, 13, (datamunge_plot_RGB){71, 85, 105, 1}));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_causal_plot_sem_path(const datamunge_causal_LinearSEM* model,
    const datamunge_plot_DiagramPoint* positions, size_t n_positions, const datamunge_text* names, size_t n_names,
    bool standardized, datamunge_plot_Diagram** out) {
  const size_t n = model ? datamunge_causal_DAG_size(model->graph) : 0;
  if (!model || !out || n_positions != n || n_names != n || (n && (!positions || !names)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_sem_path: one position and one name per variable");
  if (n >= SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sem_path: out of memory");
  double* work = datamunge_calloc(n, (n + 1) * sizeof(double));
  if (!work) return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_sem_path: out of memory");
  datamunge_status status = datamunge_causal_LinearSEM_moments(model, NULL, 0,
      datamunge_vec_f64_of(work, n), datamunge_mat_f64_of(work + n, n, n));
  datamunge_plot_Diagram* diagram = NULL;
  if (status == DATAMUNGE_OK) status = datamunge_plot_Diagram_create(60, 900, &diagram);
  if (status == DATAMUNGE_OK)
    status = draw_paths(diagram, model, positions, names, standardized, datamunge_cmat_f64_of(work + n, n, n));
  datamunge_free(work);
  if (status != DATAMUNGE_OK) {
    datamunge_plot_Diagram_free(diagram);
    return status;
  }
  *out = diagram;
  return DATAMUNGE_OK;
}
