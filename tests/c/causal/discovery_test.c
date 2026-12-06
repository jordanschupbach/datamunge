/** @file discovery_test.c
 *  @brief Native Gaussian test, PC-stable skeleton and partially directed diagram. */
#include <datamunge/base/alloc.h>
#include <datamunge/causal/discovery.h>

#include "../check.h"

int main(void) {
  const double independent[] = {0, 0, 1, 0, 0, 1, 1, 1};
  datamunge_causal_GaussianCITest ci = {0};
  const datamunge_cmat_f64 sample = datamunge_cmat_f64_of(independent, 4, 2);
  CHECK_OK(datamunge_causal_gaussian_ci_test(sample, 0, 1, NULL, 0, &ci));
  CHECK(ci.correlation == 0 && ci.p_value == 1);
  CHECK_STATUS(datamunge_causal_gaussian_ci_test(sample, 0, 1, (const size_t[]){1}, 1, &ci), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian CI needs more rows than the conditioning size plus three");
  const double bad[] = {0, 0, 1, 0, 0, 0, 1, NAN, 1, 1, 1, 1};
  CHECK_STATUS(datamunge_causal_gaussian_ci_test(datamunge_cmat_f64_of(bad, 6, 2), 0, 1, NULL, 0, &ci),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "causal model: nonfinite matrix entry");

  double rows[512 * 5];
  for (size_t i = 0; i < 512; ++i) {
    const double x = i & 1 ? 1 : -1, y = i & 2 ? 1 : -1;
    const double z = x + y + (i & 4 ? 1 : -1);
    rows[5 * i] = x;
    rows[5 * i + 1] = y;
    rows[5 * i + 2] = z;
    rows[5 * i + 3] = z + (i & 8 ? 1 : -1);
    rows[5 * i + 4] = .9 * x + (i & 16 ? 1 : -1);
  }
  const datamunge_cmat_f64 data = datamunge_cmat_f64_of(rows, 512, 5);
  const size_t z = 2;
  CHECK_OK(datamunge_causal_gaussian_ci_test(data, 0, 1, &z, 1, &ci));
  CHECK_NEAR(ci.correlation, -0.5, 1e-13);
  CHECK(ci.p_value < 1e-20);
  const datamunge_cmat_f64 reversed = {rows + 511 * 5, 512, 5, -5, 1};
  datamunge_causal_GaussianCITest reversed_ci = {0};
  CHECK_OK(datamunge_causal_gaussian_ci_test(reversed, 0, 1, &z, 1, &reversed_ci));
  CHECK(ci.correlation == reversed_ci.correlation && ci.p_value == reversed_ci.p_value);
  CHECK_STATUS(datamunge_causal_gaussian_ci_test(data, 0, 1, (const size_t[]){2, 2}, 2, &ci), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gaussian CI needs distinct valid columns");
  double singular[16 * 4];
  for (size_t i = 0; i < 16; ++i) {
    singular[4 * i] = i & 1 ? 1 : -1;
    singular[4 * i + 1] = i & 2 ? 1 : -1;
    singular[4 * i + 2] = singular[4 * i + 3] = i & 4 ? 1 : -1;
  }
  CHECK_STATUS(datamunge_causal_gaussian_ci_test(datamunge_cmat_f64_of(singular, 16, 4), 0, 1,
      (const size_t[]){2, 3}, 2, &ci), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "CholeskyDecomposition::solve: matrix was not SPD");
  CHECK(ci.correlation == reversed_ci.correlation && ci.p_value == reversed_ci.p_value);

  datamunge_causal_PCOptions opts = datamunge_causal_PCOptions_default();
  CHECK(opts.alpha == .01 && opts.max_conditioning == 3 && opts.max_tests == 100000);
  datamunge_causal_PCResult result = {0};
  opts.max_tests = 1;
  CHECK_STATUS(datamunge_causal_pc_stable(data, &opts, &result), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "PC-stable test budget exhausted");
  CHECK(!result.directed && !result.undirected && result.tests == 0);
  CHECK_OK(datamunge_causal_pc_stable(data, NULL, &result));
  CHECK(result.nodes == 5 && result.tests > 10 && result.orientation_conflicts == 0);
  CHECK(result.n_directed == 3 && result.n_undirected == 1);
  if (result.n_directed == 3 && result.n_undirected == 1) {
    CHECK(result.directed[0].from == 0 && result.directed[0].to == 2);
    CHECK(result.directed[1].from == 1 && result.directed[1].to == 2);
    CHECK(result.directed[2].from == 2 && result.directed[2].to == 3);
    CHECK(result.undirected[0].from == 0 && result.undirected[0].to == 4);
  }
  const datamunge_plot_DiagramPoint positions[] = {{0,0}, {0,5}, {8,2}, {16,2}, {0,-5}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_causal_pc_diagram(result.nodes, result.directed, result.n_directed, result.undirected,
                                      result.n_undirected, positions, 5, NULL, 0, &diagram));
  if (diagram) {
    char* svg = NULL;
    size_t size = 0;
    CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, &size));
    CHECK(svg && size > 0);
    datamunge_free(svg);
    datamunge_plot_Diagram_free(diagram);
  }
  datamunge_causal_PCResult_free(&result);
  CHECK(!result.nodes && !result.directed && !result.undirected);
  return check_finish();
}
