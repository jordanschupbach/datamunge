/* C tests for optim/simulation_search.h. */
#include <datamunge/optim/simulation_search.h>

#include <math.h>
#include <string.h>

#include "../check.h"

/* Candidate i scores 0.1 * (i + 1) plus seed-driven noise in [-0.05, 0.05]. */
static datamunge_status noisy(void* user, size_t i, uint64_t seed, double* out) {
  size_t* calls = (size_t*)user;
  ++*calls;
  *out = 0.1 * (double)(i + 1) + 0.1 * ((double)(seed >> 11) * 0x1p-53 - 0.5);
  return DATAMUNGE_OK;
}

static datamunge_status failing(void* user, size_t i, uint64_t seed, double* out) {
  (void)user, (void)i, (void)seed, (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "callback failed");
}

static datamunge_status unbounded(void* user, size_t i, uint64_t seed, double* out) {
  (void)user, (void)seed;
  *out = i == 1 ? 2.0 : 0.5;
  return DATAMUNGE_OK;
}

static datamunge_optim_SimulationSearchOptions defaults(int method) {
  datamunge_optim_SimulationSearchOptions o;
  o.evaluations = 1000, o.seed = 42, o.method = method, o.pilot = 5, o.alpha = 0.05;
  o.indifference = 0.1, o.lower_loss = 0, o.upper_loss = 1;
  return o;
}

int main(void) {
  int method;
  size_t calls = 0, i, total;
  datamunge_optim_SimulationSearchResult r;
  datamunge_optim_SimulationSearchOptions o;
  for (method = 0; method < 4; ++method) {
    o = defaults(method);
    /* Hoeffding racing over [0, 1] needs a few thousand replications to separate gaps of 0.1 */
    if (method == DATAMUNGE_OPTIM_SIMULATION_SEARCH_CONFIDENCE_RACE) o.evaluations = 100000;
    calls = 0;
    CHECK_OK(datamunge_optim_simulation_search(noisy, &calls, 4, &o, &r));
    CHECK(r.n_estimates == 4 && r.has_selected && r.selected == 0);
    CHECK(r.evaluations == calls && calls <= o.evaluations);
    for (i = 0, total = 0; i < 4; ++i) total += r.estimates[i].evaluations;
    CHECK(total == r.evaluations);
    if (method != DATAMUNGE_OPTIM_SIMULATION_SEARCH_OCBA) CHECK(r.screened_to_one && r.estimates[3].active == 0);
    else CHECK(!r.screened_to_one && r.estimates[0].evaluations > r.estimates[3].evaluations);
    datamunge_optim_SimulationSearchResult_free(&r);
    CHECK(r.estimates == NULL && r.n_estimates == 0);
  }
  /* a budget below one block leaves unsampled candidates with NaN means */
  o = defaults(DATAMUNGE_OPTIM_SIMULATION_SEARCH_KIM_NELSON);
  o.evaluations = 3;
  CHECK_OK(datamunge_optim_simulation_search(noisy, &calls, 4, &o, &r));
  CHECK(r.evaluations == 3 && isnan(r.estimates[3].mean) && r.estimates[3].evaluations == 0 && r.selected == 0);
  datamunge_optim_SimulationSearchResult_free(&r);

  o = defaults(DATAMUNGE_OPTIM_SIMULATION_SEARCH_OCBA);
  o.pilot = 1;
  CHECK_STATUS(datamunge_optim_simulation_search(noisy, &calls, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Invalid simulation search objective or controls");
  CHECK(r.estimates == NULL);
  o = defaults(DATAMUNGE_OPTIM_SIMULATION_SEARCH_OCBA);
  CHECK_STATUS(datamunge_optim_simulation_search(NULL, NULL, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.method = 9;
  CHECK_STATUS(datamunge_optim_simulation_search(noisy, &calls, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o = defaults(DATAMUNGE_OPTIM_SIMULATION_SEARCH_CONFIDENCE_RACE);
  o.alpha = 0.5;
  CHECK_STATUS(datamunge_optim_simulation_search(noisy, &calls, 4, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o = defaults(DATAMUNGE_OPTIM_SIMULATION_SEARCH_CONFIDENCE_RACE);
  CHECK_STATUS(datamunge_optim_simulation_search(unbounded, NULL, 2, &o, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Simulation outcome must be finite and inside any configured bounds");
  CHECK_STATUS(datamunge_optim_simulation_search(failing, NULL, 2, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "callback failed");
  datamunge_optim_SimulationSearchResult_free(NULL);
  return check_finish();
}
