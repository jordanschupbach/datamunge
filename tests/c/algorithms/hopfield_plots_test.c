/* C tests for algorithms/hopfield_plots.h. */
#include <datamunge/algorithms/hopfield_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double w[3][3] = {{0, 1, -1}, {1, 0, 2}, {-1, 2, 0}};
  datamunge_cvec_f64 rows[3];
  datamunge_algorithms_HopfieldUpdate u[3];
  datamunge_algorithms_EnergyPath path = {0};
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  size_t i, bad_flip = 4;
  for (i = 0; i < 3; ++i) rows[i] = datamunge_cvec_f64_of(w[i], 3);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_plot_weight_matrix(&b, rows, 3, datamunge_text_of("W")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "W") && text_is(v.x_label, "unit j"));
  CHECK(text_is(v.subtitle, "3 units; -1 to 2; 66.667% positive off the diagonal; symmetric, zero diagonal"));
  rows[2] = datamunge_cvec_f64_of(w[2], 2);
  CHECK_STATUS(datamunge_algorithms_plot_weight_matrix(&b, rows, 3, datamunge_text_of("W")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_weight_matrix: matrix must be square");
  CHECK_STATUS(datamunge_algorithms_plot_weight_matrix(&b, rows, 0, datamunge_text_of("W")), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_weight_matrix: empty matrix");
  datamunge_plot_RPlot_free(rp);

  /* decisions: flip -1 -> 1 with field 2 (energy -4), keep, flip 1 -> -1 with field 0.5 (energy +1) */
  u[0].neuron = 0, u[0].field = 2, u[0].before = -1, u[0].after = 1;
  u[1].neuron = 1, u[1].field = 1, u[1].before = 1, u[1].after = 1;
  u[2].neuron = 0, u[2].field = 0.5, u[2].before = 1, u[2].after = -1;
  CHECK_OK(datamunge_algorithms_hopfield_update_energies(2, 10, u, 3, &path));
  CHECK(path.energy_size == 4 && path.energy[1] == 6 && path.energy[2] == 6 && path.energy[3] == 7);
  CHECK(path.flips_size == 2 && path.flips[0] == 1 && path.flips[1] == 3 && path.sweep_length == 2);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_algorithms_plot_recall_energy(&b, path.energy, path.energy_size, path.flips, path.flips_size,
                                                   path.sweep_length, datamunge_text_of("E")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "energy 10 to 7 over 3 decisions; 2 flips; increases at 1 decisions"));
  CHECK(text_is(v.x_label, "decision (grey lines: sweeps of 2)"));
  CHECK(v.n_series == 3 && v.series[2].nx == 2 && v.series[2].y[1] == 7);
  CHECK_STATUS(datamunge_algorithms_plot_recall_energy(&b, path.energy, path.energy_size, &bad_flip, 1, 0,
                                                       datamunge_text_of("E")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_recall_energy: flip index out of range");
  CHECK_STATUS(datamunge_algorithms_plot_recall_energy(&b, path.energy, 0, NULL, 0, 0, datamunge_text_of("E")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_recall_energy: empty energy path");
  datamunge_algorithms_EnergyPath_free(&path);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
