#include <datamunge/algorithms/winnow.h>
#include <float.h>

#include "../check.h"

typedef struct {
  size_t                           calls;
  bool                             reject;
  datamunge_algorithms_WinnowEpoch passes[3];
} History;

static datamunge_status record(void* user, const datamunge_algorithms_WinnowEpoch* pass) {
  History* history = user;
  CHECK(pass->epoch == history->calls + 1);
  if (history->calls < 3)
    history->passes[history->calls] = *pass;
  ++history->calls;
  return history->reject ? DATAMUNGE_RUNTIME_ERROR : DATAMUNGE_OK;
}

static void training(void) {
  const int a[] = {1, 0}, b[] = {0, 1}, c[] = {0, 0}, labels[] = {1, 1, 0};
  const datamunge_algorithms_WinnowRow  rows[] = {{a, 2}, {b, 2}, {c, 2}};
  const datamunge_algorithms_WinnowData data   = {rows, 3, 2, {labels, 3}};
  datamunge_algorithms_WinnowModel      model  = {0};
  History                               h      = {0};
  CHECK_OK(datamunge_algorithms_winnow_train(data, 2, -1, 100, record, &h, &model));
  CHECK(h.calls == 3 && model.epochs_run == 3 && model.converged && model.total_mistakes == 4);
  CHECK(h.passes[1].false_negatives == 2 && h.passes[1].accuracy == 1);
  CHECK(h.passes[2].total_weight == 8 && h.passes[2].cumulative_mistakes == 4);
  CHECK(model.weights[0] == 4 && model.weights[1] == 4 && model.threshold == 2);

  const datamunge_cvec_f64 weights = datamunge_cvec_f64_of(model.weights, model.dimension);
  datamunge_algorithms_WinnowEvaluation evaluation = {0};
  CHECK_OK(datamunge_algorithms_winnow_evaluate(data, weights, 2, &evaluation));
  CHECK(evaluation.positives == 2 && evaluation.predicted_positives == 2);
  CHECK(evaluation.mistakes == 0 && evaluation.accuracy == 1);
  CHECK_OK(datamunge_algorithms_winnow_evaluate(
      (datamunge_algorithms_WinnowData){.dimension = 2}, weights, 2, &evaluation));
  CHECK(isnan(evaluation.accuracy) && evaluation.mistakes == 0);

  double score;
  CHECK_OK(datamunge_algorithms_winnow_score(weights, 2, rows[0], &score));
  CHECK(score == 4);
  bool prediction = true;
  CHECK_OK(datamunge_algorithms_winnow_predict(weights, score, rows[0], &prediction));
  CHECK(!prediction);
  datamunge_algorithms_WinnowProbe probes[4];
  const size_t                     relevant[] = {1};
  CHECK_OK(datamunge_algorithms_winnow_probes(weights, 4, 2, relevant, 1, probes));
  CHECK(probes[0].score == 0 && !probes[0].predicted);
  CHECK(probes[1].score == 4 && !probes[1].predicted && probes[1].expected);
  CHECK(probes[2].score == 4 && !probes[2].expected);
  CHECK(probes[3].score == 4 && probes[3].expected);
  datamunge_algorithms_WinnowModel_free(&model);

  h = (History){.reject = true};
  CHECK_STATUS(
      datamunge_algorithms_winnow_train(data, 2, -1, 100, record, &h, &model),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(h.calls == 1 && !model.weights);
  CHECK_STATUS(
      datamunge_algorithms_winnow_train(data, DBL_MAX, DBL_MAX, 2, NULL, NULL, &model),
      DATAMUNGE_OVERFLOW);
  CHECK(!model.weights);
  CHECK_OK(datamunge_algorithms_winnow_train(
      (datamunge_algorithms_WinnowData){.dimension = 2}, 2, -1, 100, NULL, NULL, &model));
  CHECK(model.dimension == 2 && model.weights[0] == 1 && model.threshold == 2 && !model.converged);
  datamunge_algorithms_WinnowModel_free(&model);
}

typedef struct {
  datamunge_dstruct_ColumnView columns[3];
  size_t                       call;
} Columns;

static datamunge_status read_column(void* user, size_t index, datamunge_dstruct_ColumnView* out) {
  Columns*     data    = user;
  const size_t order[] = {2, 0, 1};
  CHECK(index == order[data->call++]);
  *out = data->columns[index];
  return DATAMUNGE_OK;
}

static void frames(void) {
  const datamunge_text names[]    = {datamunge_text_n("a\0b", 3), datamunge_text_of("a")};
  const datamunge_text response   = datamunge_text_of("target");
  const datamunge_text relevant[] = {names[1], names[0]};
  size_t               indices[2];
  CHECK_OK(datamunge_algorithms_winnow_map_names(
      DATAMUNGE_WINNOW_DISJUNCTION_MAPPING, names, 2, relevant, 2, response, 8, indices));
  CHECK(indices[0] == 1 && indices[1] == 0);
  CHECK_STATUS(
      datamunge_algorithms_winnow_map_names(
          DATAMUNGE_WINNOW_DISJUNCTION_MAPPING, names, 2, relevant, 2, names[0], 8, indices),
      DATAMUNGE_INVALID_ARGUMENT);

  const double raw[] = {8, 10, 2}, b[] = {1, 0, 0}, y[] = {1, 1, 0};
  double       a[3], labels[3] = {0};
  CHECK_OK(datamunge_algorithms_winnow_disjunction_column(
      (datamunge_dstruct_ColumnView){.size = 3, .numbers = raw}, 3, 8, true, a, labels));
  CHECK(a[0] == 0 && a[1] == 1 && a[2] == 0 && labels[1] == 1);

  Columns data = {
      {{.size = 3, .numbers = a}, {.size = 3, .numbers = b}, {.size = 3, .numbers = y}}, 0};
  datamunge_algorithms_WinnowDecoded decoded = {0};
  CHECK_OK(datamunge_algorithms_winnow_decode(3, 2, read_column, &data, &decoded));
  CHECK(data.call == 3 && decoded.data.rows[0].data[1] == 1 && decoded.data.rows[1].data[0] == 1);
  CHECK(decoded.data.labels.data[1] == 1);
  datamunge_algorithms_WinnowDecoded_free(&decoded);

  const unsigned char mask[] = {1, 0, 1};
  data.columns[0].valid      = mask;
  data.call                  = 0;
  CHECK_STATUS(
      datamunge_algorithms_winnow_decode(3, 2, read_column, &data, &decoded),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(data.call == 2 && !decoded.values);
  CHECK_STR(datamunge_last_error(), "NullableColumn::at cannot access null value");
}

int main(void) {
  training();
  frames();
  return check_finish();
}
