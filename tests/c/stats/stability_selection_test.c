/* C tests for datamunge/stats/stability_selection.h. */
#include <datamunge/stats/stability_selection.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

/* Selects feature 0 below level 1 and nothing otherwise; counts the calls. */
static datamunge_status first_below_one(datamunge_cmat_f64 x, const double* y, double level, size_t** selected,
                                        size_t* count, void* userdata) {
  (void)y;
  ++*(int*)userdata;
  if (x.rows != 2 || x.cols != 2) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "unexpected subsample shape");
  *count = 0;
  *selected = NULL;
  if (level < 1) {
    *selected = (size_t*)datamunge_alloc(sizeof(size_t));
    if (!*selected) return datamunge_error(DATAMUNGE_NO_MEMORY, "oom");
    (*selected)[0] = 0;
    *count = 1;
  }
  return DATAMUNGE_OK;
}

/* Returns a repeated index. */
static datamunge_status repeated(datamunge_cmat_f64 x, const double* y, double level, size_t** selected, size_t* count,
                                 void* userdata) {
  (void)x, (void)y, (void)level, (void)userdata;
  *selected = (size_t*)datamunge_alloc(2 * sizeof(size_t));
  if (!*selected) return datamunge_error(DATAMUNGE_NO_MEMORY, "oom");
  (*selected)[0] = (*selected)[1] = 1;
  *count = 2;
  return DATAMUNGE_OK;
}

int main(void) {
  const double x[] = {1, 1, 1, 1, 1, 1, 1, 1};
  const double y[] = {0, 1, 0, 1};
  const double levels[] = {0.1, 1};
  datamunge_stats_StabilitySelectionOptions o = {5, 0.5, 0.8, 1};
  datamunge_stats_StabilitySelectionResult r;
  int calls = 0;
  CHECK_OK(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, levels, 2, first_below_one,
                                               &calls, &o, &r));
  CHECK(calls == 10);
  CHECK(r.level_count == 2 && r.features == 2 && r.sample_size == 2);
  CHECK(r.levels[0] == 0.1 && r.levels[1] == 1);
  CHECK(r.counts[0] == 5 && r.counts[1] == 0 && r.counts[2] == 0 && r.counts[3] == 0);
  CHECK(r.frequencies[0] == 1 && r.frequencies[2] == 0);
  CHECK(r.maximum_frequency[0] == 1 && r.maximum_frequency[1] == 0);
  CHECK(r.stable_count == 1 && r.stable_features[0] == 0);
  datamunge_stats_StabilitySelectionResult_free(&r);
  CHECK(r.counts == NULL);

  CHECK_STATUS(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, levels, 2, repeated, NULL,
                                                   &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stability selection: invalid or repeated selected feature");
  const double same[] = {0.5, 0.5};
  CHECK_STATUS(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, same, 2, repeated, NULL, &o,
                                                   &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stability selection: regularization levels must be distinct");
  CHECK_STATUS(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, levels, 2, NULL, NULL, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stability selection: invalid data, grid or sampling controls");
  o.sample_fraction = 0.1;
  CHECK_STATUS(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, levels, 2, repeated, NULL,
                                                   &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "stability selection: sample fraction retains no rows");
  o.sample_fraction = 0.5;
  o.selection_threshold = 0.5;
  CHECK_STATUS(datamunge_stats_stability_selection(datamunge_cmat_f64_of(x, 4, 2), y, 4, levels, 2, repeated, NULL,
                                                   &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(r.levels == NULL);
  return check_finish();
}
