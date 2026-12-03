/* C tests for datamunge/algorithms/stable_matching.h */
#include <datamunge/algorithms/stable_matching.h>

#include "../check.h"

int main(void) {
  /* Gale-Shapley paper example with three stable matchings (cyclic preferences). */
  const size_t p[9] = {0, 1, 2, 1, 2, 0, 2, 0, 1};
  const size_t r[9] = {1, 2, 0, 2, 0, 1, 0, 1, 2};
  datamunge_algorithms_StableMatchingResult m;
  datamunge_algorithms_GaleShapleyWork w;
  CHECK_OK(datamunge_algorithms_gale_shapley(p, r, 3, &m, &w));
  CHECK(m.proposer_size == 3 && m.proposer_match[0] == 0 && m.proposer_match[1] == 1 && m.proposer_match[2] == 2);
  CHECK(m.proposals == 3 && w.proposals == 3 && w.accepted_free == 3 && w.rank_entries == 9);
  bool stable = false;
  CHECK_OK(datamunge_algorithms_is_stable(m.proposer_match, 3, m.reviewer_match, 3, p, r, 3, &stable));
  CHECK(stable);

  datamunge_algorithms_StableMatchingEnumeration e;
  CHECK_OK(datamunge_algorithms_enumerate_stable_matchings(p, r, 3, 0, &e));
  CHECK(e.candidates_tested == 6 && e.matching_count == 3);
  datamunge_algorithms_StableMatchingEnumeration_free(&e);
  CHECK(e.proposer_matches == NULL);

  datamunge_algorithms_StableMatchingRanks k;
  CHECK_OK(datamunge_algorithms_stable_matching_ranks(m.proposer_match, 3, m.reviewer_match, 3, p, r, 3, &k));
  CHECK(k.proposer_first_choices == 3 && k.proposer_mean == 1.0 && k.reviewer_mean == 3.0);
  datamunge_algorithms_StableMatchingRanks_free(&k);

  /* A swapped matching is blocked. */
  size_t pm[3] = {1, 0, 2}, rm[3] = {1, 0, 2};
  datamunge_algorithms_StabilityDiagnostics d;
  CHECK_OK(datamunge_algorithms_stable_matching_diagnostics(pm, 3, rm, 3, p, r, 3, 0, &d));
  CHECK(d.feasible && d.complete && !d.stable && d.pairs_examined == 9 && d.blocking_pair_count > 0);
  datamunge_algorithms_StabilityDiagnostics_free(&d);
  rm[0] = 2; /* not mutual */
  CHECK_OK(datamunge_algorithms_stable_matching_diagnostics(pm, 3, rm, 3, p, r, 3, 0, &d));
  CHECK(!d.feasible && d.pairs_examined == 0);
  datamunge_algorithms_StableMatchingResult rev;
  CHECK_STATUS(datamunge_algorithms_reverse_stable_matching(pm, 3, rm, 3, 0, &rev), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cannot reverse malformed matching");
  CHECK_OK(datamunge_algorithms_reverse_stable_matching(m.proposer_match, 3, m.reviewer_match, 3, 7, &rev));
  CHECK(rev.proposals == 7 && rev.proposer_match[2] == 2);
  datamunge_algorithms_StableMatchingResult_free(&rev);
  datamunge_algorithms_StableMatchingResult_free(&m);

  datamunge_algorithms_GaleShapleyTrace t;
  CHECK_OK(datamunge_algorithms_gale_shapley_trace(p, r, 3, 0, &t));
  CHECK(t.event_count == 3 && t.events[0].number == 1);
  CHECK_STR(t.events[0].decision, "accept-free");
  CHECK(t.events[0].queue_before_size == 3 && t.events[0].queue_after_size == 2);
  CHECK(t.captured_entries == 3 * 12 + 3 * (1 + 9) + (3 + 2) + (2 + 1) + (1 + 0));
  datamunge_algorithms_GaleShapleyTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_gale_shapley_trace(p, r, 3, 10, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "gale_shapley: trace admission quota");

  size_t v = 0;
  CHECK_OK(datamunge_algorithms_gale_shapley_proposal_bound(4, &v));
  CHECK(v == 13);
  CHECK_OK(datamunge_algorithms_gale_shapley_trace_entries(1, &v));
  CHECK(v == 6 + 6);
  CHECK_STATUS(datamunge_algorithms_gale_shapley_proposal_bound((size_t)-1, &v), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "stable matching count overflow");
  CHECK_OK(datamunge_algorithms_stable_matching_permutations(5, &v));
  CHECK(v == 120);
  CHECK_STATUS(datamunge_algorithms_stable_matching_permutations(21, &v), DATAMUNGE_LENGTH_ERROR);

  const size_t bad[9] = {0, 1, 1, 1, 2, 0, 2, 0, 1};
  CHECK_STATUS(datamunge_algorithms_gale_shapley(bad, r, 3, &m, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gale_shapley: preference row is not a permutation");
  const size_t out_of_range[9] = {0, 1, 3, 1, 2, 0, 2, 0, 1};
  CHECK_STATUS(datamunge_algorithms_gale_shapley(out_of_range, r, 3, &m, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gale_shapley: preference ID out of range");

  datamunge_algorithms_StableMatchingProfile prof;
  CHECK_OK(datamunge_algorithms_stable_matching_mutual_first_preferences(3, 0, &prof));
  CHECK(prof.proposer_preferences[3] == 1 && prof.proposer_preferences[4] == 0 && prof.reviewer_preferences[6] == 2);
  datamunge_algorithms_StableMatchingProfile_free(&prof);
  CHECK_STATUS(datamunge_algorithms_stable_matching_common_preferences(3, 23, &prof), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "stable preference generation quota");
  CHECK_OK(datamunge_algorithms_stable_matching_example_preferences(&prof));
  CHECK(prof.n == 5);
  {
    size_t row, i, sum = 0;
    for (row = 0; row < 5; ++row)
      for (i = 0; i < 5; ++i) sum += prof.proposer_preferences[row * 5 + i];
    CHECK(sum == 50);
  }
  datamunge_algorithms_StableMatchingProfile_free(&prof);
  datamunge_algorithms_StableMatchingProfile_free(NULL);
  return check_finish();
}
