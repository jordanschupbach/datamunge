#include <datamunge/algorithms/warnsdorff.h>
#include <datamunge/base/alloc.h>
#include <float.h>

#include "../check.h"

typedef struct {
  size_t                              count, degree_probes;
  datamunge_algorithms_WarnsdorffStep first, last;
  bool                                cancel;
} Trace;

static datamunge_status trace_step(void* user, const datamunge_algorithms_WarnsdorffStep* step) {
  Trace* trace = user;
  if (!trace->count)
    trace->first = *step;
  CHECK(step->step == trace->count++);
  trace->degree_probes += (size_t)step->legal_moves * 8;
  trace->last = *step;
  return trace->cancel ? DATAMUNGE_RUNTIME_ERROR : DATAMUNGE_OK;
}

typedef struct {
  size_t entries, completed, closed;
} Profile;

static datamunge_status profile_step(void* user, const datamunge_algorithms_WarnsdorffStats* row) {
  Profile* profile = user;
  CHECK(datamunge_algorithms_knight_cell_index(8, row->start) == profile->entries++);
  profile->completed += row->completed;
  profile->closed += row->closed;
  return DATAMUNGE_OK;
}

static void tours(void) {
  datamunge_algorithms_WarnsdorffAttempt out    = {0};
  Trace                                  trace  = {0};
  const datamunge_algorithms_KnightCell  origin = {0, 0};
  CHECK_OK(datamunge_algorithms_warnsdorff_attempt(8, 8, origin, 64, trace_step, &trace, &out));
  CHECK(out.stats.completed && !out.stats.closed && out.stats.visited_cells == 64);
  CHECK(trace.count == 63 && out.stats.candidate_probes == trace.count * 8);
  CHECK(trace.degree_probes == out.stats.degree_probes);
  CHECK(trace.first.selected.row == 1 && trace.first.selected.column == 2);
  CHECK(trace.first.minimum_degree == 5 && trace.first.ties == 2);
  datamunge_algorithms_WarnsdorffAttempt_free(&out);

  trace = (Trace){0};
  CHECK_OK(datamunge_algorithms_warnsdorff_attempt(
      8, 8, (datamunge_algorithms_KnightCell){3, 3}, 64, trace_step, &trace, &out));
  CHECK(!out.stats.completed && !out.stats.closed && out.stats.visited_cells == 62);
  CHECK(trace.last.selected.row == -1 && trace.last.selected.column == -1);
  CHECK(trace.last.legal_moves == 0 && trace.last.minimum_degree == -1 && trace.last.ties == 0);
  datamunge_algorithms_WarnsdorffAttempt_free(&out);

  trace = (Trace){.cancel = true};
  CHECK_STATUS(
      datamunge_algorithms_warnsdorff_attempt(8, 8, origin, 64, trace_step, &trace, &out),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(trace.count == 1 && !out.path);
  CHECK_STATUS(
      datamunge_algorithms_warnsdorff_attempt(8, 8, origin, 63, NULL, NULL, &out),
      DATAMUNGE_LENGTH_ERROR);
  Profile profile = {0};
  CHECK_OK(datamunge_algorithms_warnsdorff_start_profile(8, 8, 64, profile_step, &profile));
  CHECK(profile.entries == 64 && profile.completed == 61 && profile.closed == 6);
}

static void grid(void) {
  datamunge_algorithms_WarnsdorffAttempt out = {0};
  CHECK_OK(datamunge_algorithms_warnsdorff_attempt(
      8, 8, (datamunge_algorithms_KnightCell){0, 0}, 64, NULL, NULL, &out));
  datamunge_algorithms_KnightPath path = {8, 8, out.path, out.stats.visited_cells};
  char                            storage[64][8];
  datamunge_text                  names[64];
  for (size_t i = 0; i < 64; ++i) {
    snprintf(storage[i], sizeof storage[i], "p%zu", i);
    names[i] = datamunge_text_of(storage[i]);
  }
  size_t* order = NULL;
  CHECK_OK(datamunge_algorithms_knight_grid_permutation(path, names, 64, &order));
  CHECK(order[0] == 0 && order[1] == 10);
  double values[64], toured[64];
  for (size_t i = 0; i < 64; ++i)
    values[i] = (double)i;
  datamunge_algorithms_knight_grid_tour_values(values, order, 64, toured);
  CHECK(toured[1] == 10);
  datamunge_algorithms_KnightGridSummary summary = {0};
  CHECK_OK(datamunge_algorithms_knight_grid_summary(values, order, 64, &summary));
  CHECK(
      summary.sum == 2016 && summary.tour_sum == 2016 && summary.difference == 0 &&
      summary.variation == 63);
  values[0] = values[1] = DBL_MAX;
  CHECK_STATUS(
      datamunge_algorithms_knight_grid_summary(values, order, 64, &summary), DATAMUNGE_OVERFLOW);
  datamunge_free(order);
  order = NULL;

  names[0] = names[1];
  CHECK_STATUS(
      datamunge_algorithms_knight_grid_permutation(path, names, 64, &order),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(!order);
  const double                 number[] = {5};
  const unsigned char          null[]   = {0};
  datamunge_dstruct_ColumnView col      = {.size = 1, .numbers = number, .valid = null};
  CHECK_STATUS(
      datamunge_algorithms_knight_grid_read_row(&col, 1, 0, 1, values), DATAMUNGE_INVALID_ARGUMENT);
  col.valid = NULL;
  CHECK_OK(datamunge_algorithms_knight_grid_read_row(&col, 1, 0, 1, values));
  CHECK(values[0] == 5);
  CHECK_STATUS(
      datamunge_algorithms_knight_grid_read_row(&col, 1, 1, 1, values), DATAMUNGE_OUT_OF_RANGE);
  datamunge_algorithms_WarnsdorffAttempt_free(&out);
}

static void plot(void) {
  const datamunge_algorithms_KnightCell cells[] = {{0, 0}, {1, 2}};
  const datamunge_algorithms_KnightPath path    = {2, 3, cells, 2};
  datamunge_plot_RPlot*                 plot    = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(
      datamunge_algorithms_plot_knight_tour(path, true, 5, &builder), DATAMUNGE_LENGTH_ERROR);
  CHECK(builder.vt->series_count(builder.self) == 0);
  CHECK_OK(datamunge_algorithms_plot_knight_tour(path, true, 6, &builder));
  CHECK(builder.vt->series_count(builder.self) == 11);
  datamunge_plot_DataSeriesView line;
  builder.vt->series_at(builder.self, 6, &line);
  CHECK(line.kind == DATAMUNGE_PLOT_KIND_LINE && line.x[1] == 2 && line.y[1] == 1);
  const datamunge_plot_PlotSettings* settings = datamunge_plot_settings(&builder);
  CHECK(!settings->show_grid && settings->x_min == -0.5 && settings->y_max == 1.5);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  tours();
  grid();
  plot();
  return check_finish();
}
