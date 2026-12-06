/** @file group_fairness.c
 *  @brief Binary decision counts, rates and pairwise gaps. */
#include <datamunge/nn/group_fairness.h>
#include <math.h>

datamunge_status datamunge_nn_group_fairness_rates(
    const double* scores, const int* truth, const int* groups, size_t count,
    int group_count, double threshold, datamunge_nn_GroupFairnessRates* restrict result) {
  if (group_count < 1 || !isfinite(threshold) || !result || (count && (!scores || !truth || !groups)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid group fairness dimensions or threshold");
  for (int g = 0; g < group_count; ++g)
    result[g] = (datamunge_nn_GroupFairnessRates){0};
  for (size_t i = 0; i < count; ++i) {
    if (!isfinite(scores[i]) || truth[i] < 0 || truth[i] > 1 || groups[i] < 0 || groups[i] >= group_count)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Invalid group fairness observation");
    datamunge_nn_GroupFairnessRates* g = result + groups[i];
    const bool positive = truth[i] == 1, selected = scores[i] >= threshold;
    ++g->count;
    g->positives += positive;
    g->true_positives += positive && selected;
    g->false_positives += !positive && selected;
  }
  for (int i = 0; i < group_count; ++i) {
    datamunge_nn_GroupFairnessRates* g = result + i;
    g->selected = g->true_positives + g->false_positives;
    if (g->count) g->selection = (datamunge_nn_OptionalRate){(double)g->selected / g->count, true};
    if (g->positives) g->tpr = (datamunge_nn_OptionalRate){(double)g->true_positives / g->positives, true};
    if (g->count > g->positives)
      g->fpr = (datamunge_nn_OptionalRate){(double)g->false_positives / (g->count - g->positives), true};
  }
  return DATAMUNGE_OK;
}

/** @brief Compute the absolute difference when both rates exist. */
static datamunge_nn_OptionalRate gap(datamunge_nn_OptionalRate a, datamunge_nn_OptionalRate b) {
  return a.defined && b.defined ? (datamunge_nn_OptionalRate){fabs(a.value - b.value), true} :
                                 (datamunge_nn_OptionalRate){0};
}

datamunge_nn_GroupFairnessGaps datamunge_nn_group_fairness_gaps(
    datamunge_nn_GroupFairnessRates first, datamunge_nn_GroupFairnessRates second) {
  datamunge_nn_GroupFairnessGaps out = {
      .demographic_parity = gap(first.selection, second.selection),
      .tpr = gap(first.tpr, second.tpr), .fpr = gap(first.fpr, second.fpr)};
  if (out.tpr.defined && out.fpr.defined)
    out.equalized_odds = out.tpr.value < out.fpr.value ? out.fpr : out.tpr;
  return out;
}
