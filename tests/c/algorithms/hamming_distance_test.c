/** @file hamming_distance_test.c
 *  @brief C tests for algorithms/hamming_distance.h. */
#include "../check.h"

#include <datamunge/algorithms/hamming_distance.h>
#include <datamunge/base/alloc.h>
#include <datamunge/base/status.h>
#include <datamunge/plot/plot.h>
#include <string.h>

int main(void) {
  CHECK(datamunge_algorithms_hamming_bit_distance(0, 255) == 8);
  CHECK(datamunge_algorithms_hamming_bit_distance(UINT64_MAX, 0) == 64);
  CHECK(datamunge_algorithms_hamming_bit_distance(42, 42) == 0);

  datamunge_algorithms_HammingComparison c;
  CHECK_OK(datamunge_algorithms_hamming_comparison(datamunge_text_of("karolin"), datamunge_text_of("kathrin"), &c));
  CHECK(c.rows == 7 && c.cumulative_distance[6] == 3 && c.mismatch[2] == 1 && c.mismatch[0] == 0);
  CHECK(c.a_byte[0] == 'k' && c.position[6] == 6);
  datamunge_algorithms_HammingComparison_free(&c);
  CHECK(c.position == NULL && c.rows == 0);
  CHECK_STATUS(datamunge_algorithms_hamming_comparison(datamunge_text_of("ab"), datamunge_text_of("a"), &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming_distance: strings must have equal length");

  datamunge_text words[3] = {datamunge_text_of("000"), datamunge_text_of("111"), datamunge_text_of("011")};
  double* d = NULL;
  CHECK_OK(datamunge_algorithms_hamming_distance_matrix(words, 3, &d));
  CHECK(d && d[1] == 3 && d[3] == 3 && d[2] == 2 && d[5] == 1 && d[0] == 0);
  datamunge_free(d);
  CHECK_OK(datamunge_algorithms_hamming_distance_matrix(words, 0, &d));
  CHECK(d == NULL);
  datamunge_text bad[2] = {datamunge_text_of("00"), datamunge_text_of("1")};
  CHECK_STATUS(datamunge_algorithms_hamming_distance_matrix(bad, 2, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming_distance_matrix: unequal widths");

  datamunge_algorithms_HammingCodeSummary s;
  CHECK_OK(datamunge_algorithms_hamming_code_summary(words, 2, &s));
  CHECK(s.words == 2 && s.width == 3 && s.minimum_distance == 3 && s.detectable_errors == 2 &&
        s.correctable_errors == 1);
  CHECK_STATUS(datamunge_algorithms_hamming_code_summary(words, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming: too few codewords");
  datamunge_text dup[3] = {datamunge_text_of("01"), datamunge_text_of("10"), datamunge_text_of("01")};
  CHECK_STATUS(datamunge_algorithms_hamming_code_summary(dup, 3, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming: distinct equal-width codewords required");

  double dist[2], nearest[2];
  datamunge_text code[2] = {datamunge_text_of("00"), datamunge_text_of("11")};
  CHECK_OK(datamunge_algorithms_hamming_nearest(code, 2, datamunge_text_of("01"), dist, nearest));
  CHECK(dist[0] == 1 && dist[1] == 1 && nearest[0] == 1 && nearest[1] == 1);
  CHECK_STATUS(datamunge_algorithms_hamming_nearest(code, 2, datamunge_text_of("0"), dist, nearest),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming_distance: strings must have equal length");

  datamunge_algorithms_HammingShells sh;
  CHECK_OK(datamunge_algorithms_hamming_shells(3, 2, &sh));
  CHECK(sh.rows == 4 && sh.ball_volume[1] == 4 && sh.shell_size[2] == 3 && sh.cumulative_probability[3] == 1);
  CHECK_NEAR(sh.probability[0], 0.125, 0);
  datamunge_algorithms_HammingShells_free(&sh);
  CHECK_STATUS(datamunge_algorithms_hamming_shells(3, 1, &sh), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hamming_shells: alphabet_size must be at least two");
  CHECK_STATUS(datamunge_algorithms_hamming_shells(2000, 2, &sh), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "hamming_shells: word-space size exceeds double range");

  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_plot_hamming_comparison(&b, datamunge_text_of("1011"), datamunge_text_of("10\x01" "1")));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 10); /* 8 labels + agree + different */
    CHECK(v.series[5].label.size == 4 && memcmp(v.series[5].label.data, "0x01", 4) == 0);
    CHECK(v.series[5].color.r == 220);
    CHECK(v.title.size == strlen("Hamming distance: 1 differing positions"));
    CHECK(v.settings->has_x_limits && v.settings->x_max == 4 - .4);
    CHECK_STATUS(datamunge_algorithms_plot_hamming_comparison(&b, datamunge_text_of(""), datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_hamming_comparison: use 1..64 byte positions");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
