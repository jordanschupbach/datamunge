#include <datamunge/algorithms/hmm_plots.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static int text_eq(datamunge_text text, const char* expected) {
  return text.size == strlen(expected) &&
         (!text.size || memcmp(text.data, expected, text.size) == 0);
}

int main(void) {
  const datamunge_algorithms_HMMPlotNames empty   = {0};
  const datamunge_cvec_f64                no_prob = {0};
  const datamunge_cvec_sz                 no_path = {0};

  const double             high[] = {0.995, 0.005}, half[] = {0.5, 0.5};
  const datamunge_cvec_f64 transitions[] = {
      datamunge_cvec_f64_of(high, 2), datamunge_cvec_f64_of(half, 2)};
  const datamunge_text names[] = {datamunge_text_of("hot"), datamunge_text_of("cold & dry")};
  const datamunge_algorithms_HMMPlotNames states  = {names, 2};
  datamunge_plot_Diagram*                 diagram = NULL;
  CHECK_OK(datamunge_algorithms_hmm_state_diagram(
      transitions, 2, states, empty, datamunge_cvec_f64_of(half, 2), 0.01, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "cold &amp; dry");
  CHECK_CONTAINS(svg, "start 0.50");
  CHECK_CONTAINS(svg, "1 transition(s) below 0.01 not drawn");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_hmm_state_diagram(transitions, 1, empty, empty, no_prob, 0.01, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hmm_state_diagram: transition matrix must be square");

  const double             observations[] = {5, 5, 0, 0};
  const double             post[][2]      = {{1, 0}, {0.6, 0.4}, {0.3, 0.7}, {0, 1}};
  const datamunge_cvec_f64 posterior[]    = {
      datamunge_cvec_f64_of(post[0], 2),
      datamunge_cvec_f64_of(post[1], 2),
      datamunge_cvec_f64_of(post[2], 2),
      datamunge_cvec_f64_of(post[3], 2)};
  const size_t          decoded[] = {0, 1, 1, 1}, exact[] = {0, 0, 1, 0};
  datamunge_plot_RPlot *top = NULL, *bottom = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&top));
  CHECK_OK(datamunge_plot_RPlot_create(&bottom));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(top),
                             b = datamunge_plot_RPlot_builder(bottom);
  CHECK_OK(datamunge_algorithms_plot_hmm_decoding(
      (datamunge_cvec_f64){observations + 3, 4, -1},
      posterior,
      4,
      datamunge_cvec_sz_of(decoded, 4),
      states,
      datamunge_cvec_sz_of(exact, 4),
      &a,
      &b));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(top, &view);
  CHECK(text_eq(
      view.subtitle,
      "Viterbi path: 2 segments; agrees with the posterior argmax at 75.0% of steps; matches the "
      "true states at 50.0%"));
  CHECK(view.n_series == 3 && view.series[0].y[3] == 5);
  datamunge_plot_RPlot_view(bottom, &view);
  CHECK(text_eq(view.subtitle, "2 of 4 steps have max posterior below 0.9"));
  CHECK(view.n_series == 3 && text_eq(view.series[2].label, "decoding error"));
  CHECK(view.series[2].nx == 2 && view.series[2].x[0] == 1 && view.series[2].x[1] == 3);
  datamunge_plot_RPlot_free(bottom);
  datamunge_plot_RPlot_free(top);

  const double             scores_data[][2] = {{-1.0, -2.0}, {-1.5, -3.25}};
  const datamunge_cvec_f64 scores[]         = {
      datamunge_cvec_f64_of(scores_data[0], 2), datamunge_cvec_f64_of(scores_data[1], 2)};
  const size_t            states_at_step[] = {0, 1};
  const datamunge_cvec_sz pred[]           = {no_path, datamunge_cvec_sz_of(states_at_step, 2)};
  CHECK_OK(datamunge_algorithms_hmm_trellis_diagram(
      scores, 2, pred, 2, datamunge_cvec_sz_of(states_at_step, 2), states, empty, 2, &diagram));
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, ">-3.25<");
  CHECK_CONTAINS(svg, ">t = 1<");
  CHECK_CONTAINS(svg, "rgb(220,38,38)");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_hmm_trellis_diagram(
          scores, 2, pred, 2, no_path, empty, empty, -1, &diagram),
      DATAMUNGE_DOMAIN_ERROR);
  CHECK(!diagram);
  return check_finish();
}
