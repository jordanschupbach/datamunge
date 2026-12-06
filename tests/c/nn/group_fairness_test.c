/** @file group_fairness_test.c
 *  @brief Native group audits, inclusive thresholds and undefined rates. */
#include <datamunge/nn/group_fairness.h>
#include "../check.h"

int main(void) {
  datamunge_nn_GroupFairnessRates rows[3];
  CHECK_OK(datamunge_nn_group_fairness_rates((double[]){.5, .8, .3, .8}, (int[]){1, 0, 1, 0},
                                            (int[]){0, 0, 1, 1}, 4, 3, .5, rows));
  CHECK(rows[0].count == 2 && rows[0].selected == 2 && rows[0].positives == 1);
  CHECK(rows[0].true_positives == 1 && rows[0].false_positives == 1);
  CHECK(rows[0].selection.defined && rows[0].selection.value == 1);
  CHECK(rows[1].selection.defined && rows[1].selection.value == 0.5);
  CHECK(rows[1].tpr.defined && rows[1].tpr.value == 0);
  CHECK(rows[1].fpr.defined && rows[1].fpr.value == 1);
  CHECK(!rows[2].selection.defined && !rows[2].tpr.defined && !rows[2].fpr.defined);
  const datamunge_nn_GroupFairnessGaps gaps = datamunge_nn_group_fairness_gaps(rows[0], rows[1]);
  CHECK(gaps.demographic_parity.defined && gaps.demographic_parity.value == 0.5);
  CHECK(gaps.equalized_odds.defined && gaps.equalized_odds.value == 1);
  CHECK(!datamunge_nn_group_fairness_gaps(rows[0], rows[2]).equalized_odds.defined);
  CHECK_OK(datamunge_nn_group_fairness_rates(NULL, NULL, NULL, 0, 3, .5, rows));
  CHECK(rows[0].count == 0 && !rows[0].selection.defined);
  CHECK_STATUS(datamunge_nn_group_fairness_rates((double[]){.3}, (int[]){1}, (int[]){3}, 1, 3, .5, rows),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_nn_group_fairness_rates(NULL, NULL, NULL, 0, 3, NAN, rows),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
