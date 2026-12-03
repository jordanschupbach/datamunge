/** @file lax_wendroff_test.c
 *  @brief C tests for periodic Lax-Wendroff advection. */
#include <datamunge/algorithms/lax_wendroff.h>
#include <math.h>
#include "../check.h"

int main(void) {
  double re, im;
  CHECK_OK(datamunge_algorithms_lax_wendroff_amplification(1.0, 0.3, &re, &im));
  CHECK_NEAR(re * re + im * im, 1.0, 1e-15); /* unit Courant is exact transport */
  CHECK_OK(datamunge_algorithms_lax_wendroff_amplification(0.5, 0.0, &re, &im));
  CHECK(re == 1.0 && im == 0.0);
  CHECK_STATUS(datamunge_algorithms_lax_wendroff_amplification(NAN, 0.0, &re, &im), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lax-Wendroff finite symbol inputs");

  const double u0[] = {1, 2, 3, 4};
  double out[4];
  CHECK_OK(datamunge_algorithms_lax_wendroff_advection(u0, 4, 1.0, 1.0, 1.0, 1, out));
  CHECK(out[0] == 4 && out[1] == 1 && out[2] == 2 && out[3] == 3); /* shift right */
  CHECK_OK(datamunge_algorithms_lax_wendroff_advection(u0, 4, -1.0, 1.0, 1.0, 1, out));
  CHECK(out[0] == 2 && out[3] == 1);

  datamunge_algorithms_LaxWendroffAnalysis a;
  CHECK_OK(datamunge_algorithms_lax_wendroff_analyze(u0, 4, 0.5, 1.0, 1.0, 2, false, &a));
  CHECK(a.courant == 0.5 && a.value_count == 4 && a.work.general_updates == 8 && a.work.stencil_reads == 24);
  CHECK_NEAR(a.values[0] + a.values[1] + a.values[2] + a.values[3], 10.0, 1e-12); /* conservative */
  datamunge_algorithms_LaxWendroffAnalysis_free(&a);
  CHECK(a.values == NULL);
  CHECK_STATUS(datamunge_algorithms_lax_wendroff_analyze(u0, 4, 2.0, 1.0, 1.0, 1, false, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lax-Wendroff requires abs(Courant)<=1");
  CHECK_OK(datamunge_algorithms_lax_wendroff_analyze(u0, 4, 2.0, 1.0, 1.0, 1, true, &a));
  datamunge_algorithms_LaxWendroffAnalysis_free(&a);
  CHECK_STATUS(datamunge_algorithms_lax_wendroff_analyze(u0, 0, 1.0, 1.0, 1.0, 1, false, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Lax-Wendroff shape/parameters");

  datamunge_algorithms_LaxWendroffTrace t;
  CHECK_OK(datamunge_algorithms_lax_wendroff_trace(u0, 4, 0.0, 1.0, 1.0, 2, false, 0, &t));
  CHECK(t.state_count == 3 && t.cell_count == 8 && t.analysis.work.exact_copies == 8);
  CHECK(t.cells[0].kind == DATAMUNGE_ALGORITHMS_LAX_WENDROFF_COPY_CENTER && t.cells[0].left_index == 3);
  CHECK(t.diagnostics[2].completed_steps == 2 && t.diagnostics[2].mass == 10.0L && t.diagnostics[0].maximum == 4.0);
  CHECK(t.captured_entries == 5 + 2 * 9 && t.analysis.work.diagnostics_cells == 12);
  datamunge_algorithms_LaxWendroffTrace_free(&t);
  CHECK(t.cells == NULL);
  CHECK_STATUS(datamunge_algorithms_lax_wendroff_trace(u0, 4, 0.0, 1.0, 1.0, 2, false, 22, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lax-Wendroff trace quota");

  const double big[] = {1.6e308, -1.6e308};
  CHECK_OK(datamunge_algorithms_lax_wendroff_trace(big, 2, 0.5, 1.0, 1.0, 1, false, 0, &t));
  CHECK(t.cells[0].widened && t.analysis.work.widened_updates >= 1);
  datamunge_algorithms_LaxWendroffTrace_free(&t);
  datamunge_algorithms_LaxWendroffTrace_free(NULL);
  datamunge_algorithms_LaxWendroffAnalysis_free(NULL);
  return check_finish();
}
