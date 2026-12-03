/** @file schreier_sims_test.c
 *  @brief The C Schreier-Sims API: group orders, membership, traces and error codes. */
#include <datamunge/algorithms/schreier_sims.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* |S_5| = 120. */
  int gens[10];
  CHECK_OK(datamunge_algorithms_symmetric_group_generators(5, gens, gens + 5));
  CHECK(gens[0] == 1 && gens[1] == 0 && gens[2] == 2 && gens[5] == 1 && gens[9] == 0);
  datamunge_algorithms_SchreierSimsRun r;
  CHECK_OK(datamunge_algorithms_schreier_sims_run(5, gens, 2, datamunge_algorithms_SchreierSimsOptions_default(), 1, &r));
  CHECK(r.group.order == 120 && r.group.n == 5);
  unsigned long long product = 1;
  for (size_t i = 0; i < r.group.levels; ++i) product *= r.group.level[i].orbit_size;
  CHECK(product == 120);
  CHECK(r.sifts == r.sift_steps_size && r.discoveries_size > 0 && r.point_operations > 0);
  CHECK(r.discoveries[0].base == r.group.level[r.discoveries[0].level].point || r.discoveries[0].level > 0);
  bool member = false;
  const int odd[5] = {1, 0, 2, 3, 4};
  CHECK_OK(datamunge_algorithms_bsgs_contains(&r.group, odd, 5, &member));
  CHECK(member);
  CHECK_OK(datamunge_algorithms_bsgs_contains(&r.group, odd, 4, &member));
  CHECK(!member);
  datamunge_algorithms_SchreierSimsRun_free(&r);
  datamunge_algorithms_SchreierSimsRun_free(NULL);

  /* Cyclic group C_4 = <(0 1 2 3)>: the transposition (0 1) is not a member. */
  const int cycle[4] = {1, 2, 3, 0};
  CHECK_OK(datamunge_algorithms_schreier_sims_run(4, cycle, 1, datamunge_algorithms_SchreierSimsOptions_default(), 0, &r));
  CHECK(r.group.order == 4 && r.group.levels == 1 && r.discoveries == NULL);
  const int swap01[4] = {1, 0, 2, 3}, rot2[4] = {2, 3, 0, 1};
  CHECK_OK(datamunge_algorithms_bsgs_contains(&r.group, swap01, 4, &member));
  CHECK(!member);
  CHECK_OK(datamunge_algorithms_bsgs_contains(&r.group, rot2, 4, &member));
  CHECK(member);
  /* Corrupt metadata. */
  r.group.order = 5;
  CHECK_STATUS(datamunge_algorithms_bsgs_contains(&r.group, rot2, 4, &member), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSGS: order metadata");
  r.group.order = 4;
  r.group.level[0].representatives[0] = 3;
  CHECK_STATUS(datamunge_algorithms_bsgs_contains(&r.group, rot2, 4, &member), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSGS: representative");
  datamunge_algorithms_SchreierSimsRun_free(&r);

  /* Trivial group. */
  const int id[3] = {0, 1, 2};
  CHECK_OK(datamunge_algorithms_schreier_sims_run(3, id, 1, datamunge_algorithms_SchreierSimsOptions_default(), 0, &r));
  CHECK(r.group.order == 1 && r.group.levels == 0);
  datamunge_algorithms_SchreierSimsRun_free(&r);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_schreier_sims_run(-1, NULL, 0, datamunge_algorithms_SchreierSimsOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Schreier-Sims: negative degree");
  const int bad[3] = {0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_schreier_sims_run(3, bad, 1, datamunge_algorithms_SchreierSimsOptions_default(), 0, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Schreier-Sims: generator is not a bijection");
  datamunge_algorithms_SchreierSimsOptions o = datamunge_algorithms_SchreierSimsOptions_default();
  o.max_degree = 4;
  CHECK_STATUS(datamunge_algorithms_schreier_sims_run(5, gens, 2, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Schreier-Sims: input policy");
  o = datamunge_algorithms_SchreierSimsOptions_default();
  o.max_point_operations = 10;
  CHECK_STATUS(datamunge_algorithms_schreier_sims_run(5, gens, 2, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Schreier-Sims: work policy");
  o = datamunge_algorithms_SchreierSimsOptions_default();
  o.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_schreier_sims_run(5, gens, 2, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Schreier-Sims: capture policy");
  CHECK_STATUS(datamunge_algorithms_symmetric_group_generators(65, NULL, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "symmetric group: degree [2,64]");
  datamunge_algorithms_BSGS bad_shape = {1, 2, NULL, 1};
  CHECK_STATUS(datamunge_algorithms_bsgs_contains(&bad_shape, id, 1, &member), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "BSGS: shape");
  return check_finish();
}
