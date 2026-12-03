/* C tests for stats/rule_plots.h. */
#include <datamunge/stats/rule_plots.h>

#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_stats_RuleRow rules[2];
  datamunge_stats_RuleModelView models[2];
  datamunge_stats_RuleListOptions o = datamunge_stats_RuleListOptions_default();
  datamunge_stats_RuleRowList list = {0};
  datamunge_algorithms_OneRTrace t;
  datamunge_algorithms_OneRFeature cand[2];
  datamunge_algorithms_OneRBucket buckets[2];
  const datamunge_text names[2] = {{"a", 1}, {"outlook", 7}};
  const int row0[2] = {0, 1}, row1[2] = {0, 9}, labels[2] = {1, 0};
  datamunge_cvec_i32 test[2];
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  memset(rules, 0, sizeof rules);
  rules[0].condition = datamunge_text_of("x = 1"), rules[0].prediction = datamunge_text_of("1");
  rules[0].covered = 6, rules[0].correct = 6;
  rules[1].condition = datamunge_text_of("otherwise"), rules[1].prediction = datamunge_text_of("0");
  rules[1].covered = 4, rules[1].correct = 2;
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_rule_list(&b, rules, 2, NULL));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Rule list"));
  CHECK(text_is(v.subtitle, "train 0.8 (8 of 10); orange: below the overall accuracy"));
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  models[0].name = datamunge_text_of("A"), models[0].rules = rules, models[0].n_rules = 1;
  models[1].name = datamunge_text_of("B"), models[1].rules = rules, models[1].n_rules = 2;
  o.show_test = true;
  CHECK_OK(datamunge_stats_plot_rule_lists(&b, models, 2, &o));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "A: train 1 (6 of 6) | B: train 0.8 (8 of 10) | orange: below the model's accuracy"));
  CHECK_STATUS(datamunge_stats_plot_rule_lists(&b, models, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rule_lists: no models");
  CHECK_STATUS(datamunge_stats_plot_rule_list(&b, rules, 0, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rule_list: no rules");
  rules[1].correct = 5;
  CHECK_STATUS(datamunge_stats_plot_rule_list(&b, rules, 2, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rule_list: correct exceeds covered");
  rules[0].covered = rules[0].correct = rules[1].covered = rules[1].correct = 0;
  CHECK_STATUS(datamunge_stats_plot_rule_list(&b, rules, 2, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rule_list: no training row is covered");
  datamunge_plot_RPlot_free(rp);

  memset(&t, 0, sizeof t);
  memset(cand, 0, sizeof cand);
  memset(buckets, 0, sizeof buckets);
  buckets[0].value = 0, buckets[0].prediction = 1, buckets[0].total = 5, buckets[0].errors = 1;
  buckets[1].value = 1, buckets[1].prediction = 0, buckets[1].total = 3, buckets[1].errors = 0;
  cand[0].feature = 0, cand[0].bucket_count = 0;
  cand[1].feature = 1, cand[1].first_bucket = 0, cand[1].bucket_count = 2;
  t.candidates = cand, t.candidate_count = 2, t.buckets = buckets, t.bucket_count = 2;
  t.model.feature = 1, t.model.total = 8, t.model.default_class = 1;
  test[0] = datamunge_cvec_i32_of(row0, 2), test[1] = datamunge_cvec_i32_of(row1, 2);
  CHECK_OK(datamunge_stats_one_r_rule_rows(&t, names, 2, test, 2, labels, 2, &list));
  CHECK(list.size == 3);
  CHECK(text_is(list.rows[0].condition, "outlook = 0") && text_is(list.rows[0].prediction, "1"));
  CHECK(list.rows[0].covered == 5 && list.rows[0].correct == 4);
  CHECK(text_is(list.rows[2].condition, "otherwise") && text_is(list.rows[2].prediction, "1"));
  /* test row 0 has value 1 -> bucket 1 predicts 0, label 1: wrong; row 1 has 9 -> default 1, label 0: wrong */
  CHECK(list.rows[1].test_covered == 1 && list.rows[1].test_correct == 0);
  CHECK(list.rows[2].test_covered == 1 && list.rows[2].test_correct == 0);
  datamunge_stats_RuleRowList_free(&list);
  CHECK(list.rows == NULL && list.size == 0);
  CHECK_STATUS(datamunge_stats_one_r_rule_rows(&t, names, 1, test, 2, labels, 2, &list), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_r_rule_rows: no name for the chosen feature");
  CHECK_STATUS(datamunge_stats_one_r_rule_rows(&t, names, 2, test, 2, labels, 1, &list), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_r_rule_rows: one test label per test row");
  test[1] = datamunge_cvec_i32_of(row1, 1);
  CHECK_STATUS(datamunge_stats_one_r_rule_rows(&t, names, 2, test, 2, labels, 2, &list), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_r_rule_rows: test row lacks the chosen feature");
  CHECK(list.rows == NULL);
  t.candidate_count = 1;
  CHECK_STATUS(datamunge_stats_one_r_rule_rows(&t, names, 2, test, 0, labels, 0, &list), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_r_rule_rows: trace has no candidate for the chosen feature");
  t.model.total = 0;
  CHECK_STATUS(datamunge_stats_one_r_rule_rows(&t, names, 2, test, 0, labels, 0, &list), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "one_r_rule_rows: empty model");
  return check_finish();
}
