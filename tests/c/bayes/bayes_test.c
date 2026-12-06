/** @file bayes_test.c
 *  @brief Exercises the C inference umbrella as the only library include.
 */
#include <datamunge/bayes/bayes.h>

#include "../check.h"

int main(void) {
  CHECK_NEAR(datamunge_bayes_normal_lpdf(0, 0, 1), -0.9189385332046727, 1e-14);
  datamunge_causal_DAG* graph = NULL;
  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
  CHECK_OK(datamunge_causal_DAG_create(1, NULL, 0, &graph));
  const size_t counts[] = {2}, observations[] = {0, 1, 1};
  if (graph)
    CHECK_OK(datamunge_bayes_fit_discrete_network(graph, datamunge_cvec_sz_of(counts, 1),
        datamunge_cmat_sz_of(observations, 3, 1), 1.0, &model));
  if (model) {
    const datamunge_cvec_f64 probabilities = datamunge_bayes_DiscreteBayesianNetwork_table(model, 0, NULL);
    CHECK(probabilities.size == 2);
    if (probabilities.size == 2) CHECK_NEAR(probabilities.data[1], .6, 1e-14);
  }
  datamunge_bayes_DiscreteBayesianNetwork_free(model);
  datamunge_causal_DAG_free(graph);
  return check_finish();
}
