/** @file discrete_network_test.c
 *  @brief Native construction, inference, simulation, fitting and ownership checks.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/bayes/discrete_network.h>

#include "../check.h"

#include <stdint.h>

int main(void) {
  const datamunge_causal_DagEdge edges[] = {{1, 2}, {0, 1}, {0, 2}};
  datamunge_causal_DAG* graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(3, edges, 3, &graph));
  if (!graph) return check_finish();
  const size_t counts[] = {2, 2, 2};
  const datamunge_cvec_sz count_view = datamunge_cvec_sz_of(counts, 3);
  double p0[] = {.5, .5}, p1[] = {.8, .2, .2, .8};
  const double reversed[] = {.7, .3, .5, .5, .3, .7, .1, .9};
  const datamunge_cvec_f64 table[] = {{p0, 2, 1}, {p1, 4, 1}, {reversed + 7, 8, -1}};
  datamunge_bayes_DiscreteBayesianNetwork* model = NULL;
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_create(graph, count_view, table, 3, &model));
  datamunge_causal_DAG_free(graph);
  if (!model) return check_finish();
  p0[0] = 0;
  const datamunge_causal_DAG* model_graph = datamunge_bayes_DiscreteBayesianNetwork_graph(model);
  CHECK(datamunge_causal_DAG_size(model_graph) == 3);
  CHECK(datamunge_causal_DAG_parents(model_graph, 2).size == 2);
  size_t cardinality = 0;
  CHECK_NEAR(datamunge_bayes_DiscreteBayesianNetwork_table(model, 0, &cardinality).data[0], .5, 1e-12);
  CHECK(cardinality == 2);
  CHECK(datamunge_bayes_DiscreteBayesianNetwork_table(model, 3, &cardinality).size == 0);
  CHECK(cardinality == 0);
  const datamunge_bayes_DiscreteAssignment observed[] = {{1, 1}}, observed_a[] = {{0, 0}}, fixed[] = {{1, 0}};
  const datamunge_bayes_DiscreteAssignment invalid[] = {{1, 2}}, duplicate[] = {{0, 0}, {0, 1}};
  double* masses = NULL;
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, NULL, 0, NULL, 0, 8, &masses));
  if (masses) CHECK_NEAR(masses[1], .4, 1e-12);
  datamunge_free(masses);
  masses = NULL;
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, observed, 1, NULL, 0, 8, &masses));
  if (masses) CHECK_NEAR(masses[1], .62, 1e-12);
  datamunge_free(masses);
  masses = NULL;
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, observed_a, 1, observed, 1, 2, &masses));
  if (masses) CHECK_NEAR(masses[1], .3, 1e-12);
  datamunge_free(masses);
  double sentinel = -1;
  masses = &sentinel;
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, observed, 1, fixed, 1, 8, &masses),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, NULL, 0, NULL, 0, 7, &masses),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, duplicate, 2, NULL, 0, 8, &masses),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 2, NULL, 0, invalid, 1, 8, &masses),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(masses == &sentinel);
  size_t *draws = NULL, *again = NULL;
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_sample(model, 25, 379, fixed, 1, &draws));
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_sample(model, 25, 379, fixed, 1, &again));
  if (draws && again) {
    CHECK(memcmp(draws, again, 75 * sizeof *draws) == 0);
    for (size_t r = 0; r < 25; ++r) {
      CHECK(draws[r * 3 + 1] == 0);
      CHECK(draws[r * 3] < 2 && draws[r * 3 + 2] < 2);
    }
  }
  datamunge_free(again);
  datamunge_free(draws);
  size_t untouched = 0;
  draws = &untouched;
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_sample(model, SIZE_MAX, 0, NULL, 0, &draws),
               DATAMUNGE_LENGTH_ERROR);
  CHECK(draws == &untouched);
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_sample(model, 0, 0, NULL, 0, &draws));
  CHECK(draws == NULL);
  datamunge_bayes_DiscreteBayesianNetwork_free(model);

  const size_t values[] = {0, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1};
  const datamunge_cmat_sz data = {values + 9, 4, 3, -3, 1};
  model = NULL;
  CHECK_OK(datamunge_bayes_fit_chow_liu(data, count_view, 1, 1.0, &model));
  if (model) {
    model_graph = datamunge_bayes_DiscreteBayesianNetwork_graph(model);
    const datamunge_cvec_sz parents = datamunge_causal_DAG_parents(model_graph, 0);
    CHECK(parents.size == 1 && parents.data[0] == 1);
    CHECK(datamunge_causal_DAG_parents(model_graph, 1).size == 0);
    datamunge_bayes_DiscreteBayesianNetwork* fitted = NULL;
    CHECK_OK(datamunge_bayes_fit_discrete_network(model_graph, count_view, data, 1.0, &fitted));
    if (fitted) {
      const datamunge_cvec_f64 fit_table = datamunge_bayes_DiscreteBayesianNetwork_table(fitted, 0, NULL);
      CHECK_NEAR(fit_table.data[0], .75, 1e-12);
      CHECK_NEAR(fit_table.data[3], .75, 1e-12);
      datamunge_bayes_DiscreteBayesianNetwork_free(fitted);
    }
    datamunge_bayes_DiscreteBayesianNetwork_free(model);
  }
  const size_t bad[] = {0, 3, 0};
  model = NULL;
  CHECK_STATUS(datamunge_bayes_fit_chow_liu(datamunge_cmat_sz_of(bad, 1, 3), count_view, 0, 1, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(model == NULL);
  CHECK_STATUS(datamunge_bayes_fit_chow_liu(data, count_view, 1, INFINITY, &model), DATAMUNGE_INVALID_ARGUMENT);

  graph = NULL;
  CHECK_OK(datamunge_causal_DAG_create(1, NULL, 0, &graph));
  if (!graph) return check_finish();
  const double deterministic[] = {1, 0}, wrong[] = {.4, .4}, invalid_probability[] = {NAN, .4};
  const datamunge_cvec_f64 deterministic_table = datamunge_cvec_f64_of(deterministic, 2);
  const datamunge_cvec_f64 wrong_table = datamunge_cvec_f64_of(wrong, 2);
  const datamunge_cvec_f64 invalid_table = datamunge_cvec_f64_of(invalid_probability, 2);
  const datamunge_cvec_sz count = datamunge_cvec_sz_of(counts, 1);
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_create(graph, count, &wrong_table, 1, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_create(graph, count, &invalid_table, 1, &model),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_create(graph, count, &deterministic_table, 1, &model));
  if (model) {
    const datamunge_bayes_DiscreteAssignment impossible[] = {{0, 1}};
    CHECK_STATUS(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 0, impossible, 1, NULL, 0, 1, &masses),
                 DATAMUNGE_DOMAIN_ERROR);
    CHECK(masses == &sentinel);
  }
  datamunge_bayes_DiscreteBayesianNetwork_free(model);
  datamunge_causal_DAG_free(graph);

  const double rare[] = {1.0, 1e-250};
  const datamunge_cvec_f64 rare_tables[] = {{rare, 2, 1}, {rare, 2, 1}};
  const datamunge_bayes_DiscreteAssignment rare_evidence[] = {{0, 1}, {1, 1}};
  graph = NULL;
  model = NULL;
  CHECK_OK(datamunge_causal_DAG_create(2, NULL, 0, &graph));
  if (graph)
    CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_create(graph, datamunge_cvec_sz_of(counts, 2), rare_tables, 2, &model));
  if (model) {
    masses = NULL;
    CHECK_OK(datamunge_bayes_DiscreteBayesianNetwork_marginal(model, 1, rare_evidence, 2, NULL, 0, 1, &masses));
    if (masses) CHECK(masses[0] == 0.0 && masses[1] == 1.0);
    datamunge_free(masses);
  }
  datamunge_bayes_DiscreteBayesianNetwork_free(model);
  datamunge_causal_DAG_free(graph);
  return check_finish();
}
