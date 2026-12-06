#include <datamunge/algorithms/sudoku.h>

#include "../check.h"

static const char puzzle[] =
    "53..7....6..195....98....6.8...6...34..8.3..17...2...6.6....28....419..5....8..79";
static const char solved[] =
    "534678912672195348198342567859761423426853791713924856961537284287419635345286179";

int main(void) {
  const datamunge_text input = datamunge_text_of(puzzle);
  int                  values[729];
  size_t               offsets[82];
  CHECK_OK(datamunge_algorithms_sudoku_domains(input, values, offsets));
  CHECK(offsets[81] == 30 + 51 * 9 && offsets[1] == 1 && values[0] == 5);
  CHECK(offsets[3] - offsets[2] == 9 && values[offsets[2]] == 1 && values[offsets[3] - 1] == 9);
  int peers[20];
  CHECK_OK(datamunge_algorithms_sudoku_peers(0, peers));
  CHECK(peers[0] == 1 && peers[19] == 72);
  CHECK_STATUS(datamunge_algorithms_sudoku_peers(81, peers), DATAMUNGE_OUT_OF_RANGE);
  datamunge_algorithms_Ac3Arc arcs[1620];
  datamunge_algorithms_sudoku_arcs(arcs);
  CHECK(arcs[0].i == 0 && arcs[0].j == 1);
  CHECK(arcs[1619].i == 80 && arcs[1619].j == 79);
  CHECK(
      datamunge_algorithms_sudoku_compatible(2, 3) &&
      !datamunge_algorithms_sudoku_compatible(2, 2));

  datamunge_algorithms_Ac3Result ac3 = {0};
  CHECK_OK(datamunge_algorithms_sudoku_propagate(input, &ac3));
  CHECK(ac3.consistent && ac3.variable_count == 81 && ac3.revisions >= 1620);
  CHECK(ac3.candidates[0] == 30 + 51 * 9);
  CHECK(ac3.candidates[0] - ac3.candidates[ac3.candidate_count - 1] == ac3.removals);
  datamunge_algorithms_ExactCoverRow rows[81];
  for (size_t i = 0; i < 81; ++i)
    rows[i] = (datamunge_algorithms_ExactCoverRow){ac3.values + ac3.offsets[i],
                                                   ac3.offsets[i + 1] - ac3.offsets[i]};
  char text[82];
  CHECK_OK(datamunge_algorithms_sudoku_to_string(rows, 81, text));
  CHECK(text[0] == '5' && text[81] == '\0');
  long long candidates = 0;
  int       singles    = 0;
  CHECK_OK(datamunge_algorithms_sudoku_domain_counts(rows, 81, &candidates, &singles));
  CHECK(candidates == ac3.candidates[ac3.candidate_count - 1] && singles >= 30);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder  = datamunge_plot_RPlot_builder(plot);
  const int                  marked[] = {0, 1};
  CHECK_OK(datamunge_algorithms_sudoku_board(rows, 81, input, marked, 2, 540, &builder));
  CHECK(builder.vt->series_count(builder.self) > 81);
  CHECK(datamunge_plot_settings(&builder)->hide_axes);
  CHECK_STATUS(
      datamunge_algorithms_sudoku_board(rows, 80, input, NULL, 0, 540, &builder),
      DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
  datamunge_algorithms_Ac3Result_free(&ac3);

  bool found = false;
  CHECK_OK(datamunge_algorithms_sudoku_solve(input, &found, text));
  CHECK(found);
  CHECK_STR(text, solved);
  CHECK_OK(datamunge_algorithms_sudoku_is_solution(input, datamunge_text_of(text), &found));
  CHECK(found);
  CHECK_OK(datamunge_algorithms_sudoku_is_solution(input, datamunge_text_of("invalid"), &found));
  CHECK(!found);
  char contradictory[82];
  memcpy(contradictory, puzzle, sizeof contradictory);
  contradictory[1] = '5';
  CHECK_OK(datamunge_algorithms_sudoku_solve(datamunge_text_of(contradictory), &found, text));
  CHECK(!found);
  CHECK_STATUS(
      datamunge_algorithms_sudoku_solve(datamunge_text_of("123"), &found, text),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "sudoku puzzle must have 81 characters, got 3");
  return check_finish();
}
