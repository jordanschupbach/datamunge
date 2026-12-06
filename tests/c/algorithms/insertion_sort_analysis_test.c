#include <datamunge/algorithms/insertion_sort_analysis.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status reverse(void* user, int* values, size_t n) {
  size_t* calls = user;
  ++*calls;
  for (size_t i = 0; i < n / 2; ++i) {
    const int temporary = values[i];
    values[i]           = values[n - 1 - i];
    values[n - 1 - i]   = temporary;
  }
  return DATAMUNGE_OK;
}

int main(void) {
  size_t                                    calls   = 0;
  datamunge_algorithms_InsertionSortProfile profile = {0};
  CHECK_STATUS(
      datamunge_algorithms_insertion_sort_example_profile(10, 5, 14, reverse, &calls, &profile),
      DATAMUNGE_LENGTH_ERROR);
  CHECK(!calls && !profile.rows);
  CHECK_OK(
      datamunge_algorithms_insertion_sort_example_profile(10, 5, 15, reverse, &calls, &profile));
  CHECK(calls == 2 && profile.count == 2 && profile.rows[0].n == 5 && profile.rows[1].n == 10);
  CHECK(profile.rows[0].shuffled[0] == 4 && profile.rows[1].shuffled[9] == 0);
  CHECK(profile.rows[1].random.shifts == 45 && profile.rows[1].reversed.comparisons == 45);
  CHECK(profile.rows[1].sorted.comparisons == 9 && profile.rows[1].sorted.shifts == 0);
  datamunge_algorithms_InsertionSortProfile_free(&profile);

  const int                               values[] = {3, 1, 2};
  datamunge_algorithms_InsertionSortTrace trace    = {0};
  CHECK_OK(datamunge_algorithms_insertion_sort_trace(
      values, 3, (datamunge_algorithms_InsertionSortOptions){0}, &trace));
  datamunge_algorithms_InsertionSortStepView states = {
      trace.original, 3, trace.step_values, 3, trace.step_identities, 3};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_STATUS(
      datamunge_algorithms_insertion_sort_step_diagram(
          values, 3, trace.steps, 0, states, 2, &diagram),
      DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_insertion_sort_step_diagram(
      values, 3, trace.steps, 0, states, 3, &diagram));
  char* svg = NULL;
  CHECK_OK(datamunge_plot_Diagram_to_svg(diagram, &svg, NULL));
  CHECK_CONTAINS(svg, "Held key 1 (id 1)");
  CHECK_CONTAINS(svg, "ids [1, 0, 2]");
  datamunge_free(svg);
  datamunge_plot_Diagram_free(diagram);
  diagram                  = NULL;
  trace.step_identities[0] = 0;
  CHECK_STATUS(
      datamunge_algorithms_insertion_sort_step_diagram(
          values, 3, trace.steps, 0, states, 3, &diagram),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "insertion diagram identities");
  CHECK(!diagram);
  datamunge_algorithms_InsertionSortTrace_free(&trace);
  return check_finish();
}
