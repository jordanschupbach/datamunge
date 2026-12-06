/** @file logitboost_study.c
 *  @brief Native diagonal data and Iris holdout partition, fitting, and predictions. */
#include <datamunge/algorithms/logitboost_study.h>
#include <datamunge/base/alloc.h>
#include <datamunge/datasets/iris.h>
#include <datamunge/random/random.h>
#include <math.h>

typedef datamunge_algorithms_LogitBoostData      Data;
typedef datamunge_algorithms_LogitBoostIrisStudy Study;

void datamunge_algorithms_LogitBoostData_free(Data* data) {
  if (data) {
    datamunge_free(data->features);
    datamunge_free(data->labels);
    *data = (Data){0};
  }
}

void datamunge_algorithms_LogitBoostIrisStudy_free(Study* study) {
  if (study) {
    datamunge_algorithms_LogitBoostData_free(&study->training);
    datamunge_algorithms_LogitBoostData_free(&study->testing);
    datamunge_algorithms_LogitBoostModel_free(&study->model);
    datamunge_free(study->predictions);
    datamunge_free(study->probabilities);
    *study = (Study){0};
  }
}

/** @brief Reserve the bounded number of feature pairs for one fixture partition. */
static datamunge_status reserve(Data* data, size_t rows) {
  data->features = datamunge_calloc(rows, 2 * sizeof *data->features);
  data->labels   = datamunge_calloc(rows, sizeof *data->labels);
  return data->features && data->labels ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Append one pair into an admitted result. */
static void append(Data* data, double a, double b, int label) {
  const size_t i            = data->rows++;
  data->features[2 * i]     = a;
  data->features[2 * i + 1] = b;
  data->labels[i]           = label;
}

/** @brief Draw a coordinate from the default native sampler. */
static datamunge_status uniform(void* context, double* out) {
  return datamunge_random_uniform(context, -3, 3, out);
}

/** @brief Apply the fixture's band exclusion after each ordered pair of draws. */
static datamunge_status draw_pairs(
    Data*                                     data,
    size_t                                    candidates,
    datamunge_algorithms_LogitBoostCoordinate draw,
    void*                                     context) {
  for (size_t i = 0; i < candidates; ++i) {
    double a = NAN, b = NAN;
    DATAMUNGE_TRY(draw(context, &a));
    DATAMUNGE_TRY(draw(context, &b));
    if (!(a >= -3 && a <= 3 && b >= -3 && b <= 3))
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "logitboost diagonal: draw outside [-3, 3]");
    const double sum = a + b;
    if (fabs(sum) >= .3)
      append(data, a, b, sum > 0);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_logitboost_diagonal_data(
    uint64_t                                  seed,
    datamunge_algorithms_LogitBoostCoordinate draw,
    void*                                     context,
    Data*                                     out) {
  enum { CANDIDATES = 300 };
  datamunge_random_MersenneTwister64 engine;
  datamunge_random_Source            source;
  if (!draw) {
    datamunge_random_MersenneTwister64_seed(&engine, seed);
    source  = datamunge_random_MersenneTwister64_source(&engine);
    draw    = uniform;
    context = &source;
  }
  Data             result = {0};
  datamunge_status status = reserve(&result, CANDIDATES);
  if (status == DATAMUNGE_OK)
    status = draw_pairs(&result, CANDIDATES, draw, context);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_algorithms_LogitBoostData_free(&result);
  return status;
}

/** @brief Choose train, test, or omission according to species and observation order. */
static Data*
partition(Study* study, size_t counts[2], datamunge_datasets_IrisSpecies species, int* label) {
  if (species != DATAMUNGE_DATASETS_IRIS_VERSICOLOR && species != DATAMUNGE_DATASETS_IRIS_VIRGINICA)
    return NULL;
  *label = species == DATAMUNGE_DATASETS_IRIS_VIRGINICA;
  return counts[*label]++ % 5 == 0 ? &study->testing : &study->training;
}

/** @brief Split the canonical dataset, fit with the original settings, and score the holdout. */
static datamunge_status fit_iris(Study* study) {
  const datamunge_datasets_IrisData iris      = datamunge_datasets_iris_data();
  size_t                            counts[2] = {0};
  int                               label     = 0;
  for (size_t i = 0; i < iris.rows; ++i) {
    Data* part = partition(study, counts, datamunge_datasets_iris_species(i), &label);
    if (part)
      ++part->rows;
  }
  const size_t train_rows = study->training.rows, test_rows = study->testing.rows;
  study->training.rows = study->testing.rows = 0;
  DATAMUNGE_TRY(reserve(&study->training, train_rows));
  DATAMUNGE_TRY(reserve(&study->testing, test_rows));
  counts[0] = counts[1] = 0;
  for (size_t i = 0; i < iris.rows; ++i) {
    Data* part = partition(study, counts, datamunge_datasets_iris_species(i), &label);
    if (part)
      append(part, iris.petal_length[i], iris.petal_width[i], label);
  }
  DATAMUNGE_TRY(datamunge_algorithms_logitboost_train(
      study->training.features,
      train_rows,
      2,
      study->training.labels,
      train_rows,
      40,
      4.,
      &study->model));
  study->predictions   = datamunge_calloc(test_rows, sizeof *study->predictions);
  study->probabilities = datamunge_calloc(test_rows, sizeof *study->probabilities);
  if (!study->predictions || !study->probabilities)
    return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < test_rows; ++i) {
    DATAMUNGE_TRY(datamunge_algorithms_logitboost_probability(
        &study->model, study->testing.features + 2 * i, 2, &study->probabilities[i]));
    study->predictions[i] = study->probabilities[i] >= .5;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_logitboost_iris_study(Study* out) {
  Study                  study  = {0};
  const datamunge_status status = fit_iris(&study);
  if (status == DATAMUNGE_OK)
    *out = study;
  else
    datamunge_algorithms_LogitBoostIrisStudy_free(&study);
  return status;
}
