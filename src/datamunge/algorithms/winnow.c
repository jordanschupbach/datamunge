/** @file winnow.c
 *  @brief Winnow2 training and diagnostics over checked Boolean data. */
#include <datamunge/algorithms/winnow.h>
#include <datamunge/base/alloc.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

typedef datamunge_algorithms_WinnowRow     Row;
typedef datamunge_algorithms_WinnowData    Data;
typedef datamunge_algorithms_WinnowModel   Model;
typedef datamunge_algorithms_WinnowEpoch   Epoch;
typedef datamunge_algorithms_WinnowDecoded Decoded;
typedef datamunge_dstruct_ColumnView       Column;

#define GET datamunge_cvec_f64_get
#define V datamunge_cvec_f64_of

/** @brief Allocate an array bounded by the maximum object size. */
static datamunge_status array(size_t count, size_t unit, void** out) {
  *out = NULL;
  if (count > (size_t)PTRDIFF_MAX / unit)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "winnow: storage capacity");
  if (!count)
    return DATAMUNGE_OK;
  *out = datamunge_alloc(count * unit);
  return *out ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Recognize zero or one in a raw integer row. */
static bool boolean(int value) {
  return value == 0 || value == 1;
}

/** @brief Validate shapes and Boolean data in original row order. */
static datamunge_status validate(Data data) {
  if (data.labels.size != data.count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: row/label size mismatch");
  for (size_t i = 0; i < data.count; ++i) {
    const Row row = data.rows[i];
    if (row.size != data.dimension)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: ragged feature matrix");
    if (!boolean(data.labels.data[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: labels must be Boolean");
    for (size_t j = 0; j < row.size; ++j)
      if (!boolean(row.data[j]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: features must be Boolean");
  }
  return DATAMUNGE_OK;
}

/** @brief Publish the weighted sum only when it is finite. */
static datamunge_status finite_score(double value, double* out) {
  if (!isfinite(value))
    return datamunge_error(DATAMUNGE_OVERFLOW, "winnow: weighted score overflow");
  *out = value;
  return DATAMUNGE_OK;
}

/** @brief Accumulate active weights in feature order. */
static datamunge_status dot(datamunge_cvec_f64 weights, Row row, double* out) {
  double sum = 0;
  for (size_t j = 0; j < weights.size; ++j)
    if (row.data[j])
      sum += GET(weights, j);
  return finite_score(sum, out);
}

/** @brief Check prediction dimensions and the frozen threshold. */
static datamunge_status
validate_model(datamunge_cvec_f64 weights, double threshold, size_t dimension) {
  if (weights.size != dimension || !isfinite(threshold) || threshold < 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "winnow_score: invalid dimension or threshold");
  return DATAMUNGE_OK;
}

/** @brief Report invalid Boolean input or invalid stored weights. */
static datamunge_status invalid_feature(void) {
  return datamunge_error(
      DATAMUNGE_INVALID_ARGUMENT, "winnow_score: invalid Boolean row or positive weight");
}

/** @brief Recognize a positive finite weight. */
static bool valid_weight(double value) {
  return isfinite(value) && value > 0;
}

datamunge_status datamunge_algorithms_winnow_score(
    datamunge_cvec_f64 weights,
    double             threshold,
    Row                row,
    double*            out) {
  DATAMUNGE_TRY(validate_model(weights, threshold, row.size));
  for (size_t j = 0; j < row.size; ++j)
    if (!boolean(row.data[j]) || !valid_weight(GET(weights, j)))
      return invalid_feature();
  return dot(weights, row, out);
}

datamunge_status datamunge_algorithms_winnow_predict(
    datamunge_cvec_f64 weights,
    double             threshold,
    Row                row,
    bool*              out) {
  double score = 0;
  DATAMUNGE_TRY(datamunge_algorithms_winnow_score(weights, threshold, row, &score));
  *out = score > threshold;
  return DATAMUNGE_OK;
}

/** @brief Apply the same promotion or demotion to every active feature. */
static datamunge_status update_weights(Model* model, Row row, bool promote) {
  for (size_t j = 0; j < model->dimension; ++j)
    if (row.data[j]) {
      const double next =
          promote ? model->weights[j] * model->alpha : model->weights[j] / model->alpha;
      if (!valid_weight(next))
        return datamunge_error(DATAMUNGE_OVERFLOW, "winnow: positive weight range exhausted");
      model->weights[j] = next;
    }
  if (model->total_mistakes == SIZE_MAX)
    return datamunge_error(DATAMUNGE_OVERFLOW, "winnow: mistake counter overflow");
  ++model->total_mistakes;
  return DATAMUNGE_OK;
}

/** @brief Update online, then calculate the completed pass's diagnostics. */
static datamunge_status pass(Model* model, Data data, bool observing, Epoch* record) {
  const datamunge_cvec_f64 weights = V(model->weights, model->dimension);
  for (size_t i = 0; i < data.count; ++i) {
    double score = 0;
    DATAMUNGE_TRY(dot(weights, data.rows[i], &score));
    const bool predicted = score > model->threshold;
    const bool positive  = data.labels.data[i] != 0;
    if (predicted == positive)
      continue;
    DATAMUNGE_TRY(update_weights(model, data.rows[i], positive));
    if (positive)
      ++record->false_negatives;
    else
      ++record->false_positives;
  }
  for (size_t j = 0; j < weights.size; ++j)
    record->total_weight += GET(weights, j);
  if (!isfinite(record->total_weight))
    return datamunge_error(DATAMUNGE_OVERFLOW, "winnow: total weight overflow");
  record->cumulative_mistakes = model->total_mistakes;
  if (observing) {
    size_t correct = 0;
    for (size_t i = 0; i < data.count; ++i) {
      double score = 0;
      DATAMUNGE_TRY(dot(weights, data.rows[i], &score));
      correct += (score > model->threshold) == (data.labels.data[i] != 0);
    }
    record->accuracy = (double)correct / (double)data.count;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_winnow_train(
    Data                                data,
    double                              alpha,
    double                              threshold,
    size_t                              max_epochs,
    datamunge_algorithms_WinnowObserver observe,
    void*                               user,
    Model*                              out) {
  if (!isfinite(alpha) || alpha <= 1 || !isfinite(threshold))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "winnow: alpha must be finite and >1; threshold must be finite");
  DATAMUNGE_TRY(validate(data));
  void* storage = NULL;
  DATAMUNGE_TRY(array(data.dimension, sizeof(double), &storage));
  Model model = {
      .weights   = storage,
      .dimension = data.dimension,
      .threshold = threshold < 0 ? (double)data.dimension : threshold,
      .alpha     = alpha};
  for (size_t j = 0; j < model.dimension; ++j)
    model.weights[j] = 1;
  datamunge_status status = DATAMUNGE_OK;
  while (data.count && model.epochs_run < max_epochs) {
    Epoch record = {.epoch = model.epochs_run + 1};
    status       = pass(&model, data, observe != NULL, &record);
    if (status == DATAMUNGE_OK && observe)
      status = observe(user, &record);
    if (status != DATAMUNGE_OK)
      break;
    model.epochs_run = record.epoch;
    if (!record.false_positives && !record.false_negatives) {
      model.converged = true;
      break;
    }
  }
  if (status == DATAMUNGE_OK)
    *out = model;
  else
    datamunge_algorithms_WinnowModel_free(&model);
  return status;
}

void datamunge_algorithms_WinnowModel_free(Model* model) {
  if (model) {
    datamunge_free(model->weights);
    *model = (Model){0};
  }
}

/** @brief One borrowed feature name with its original column index. */
typedef struct {
  datamunge_text name;
  size_t         index;
} NamedIndex;

/** @brief Compare names bytewise, including embedded NUL bytes. */
static int text_order(datamunge_text a, datamunge_text b) {
  const size_t count = a.size < b.size ? a.size : b.size;
  const int    cmp   = count ? memcmp(a.data, b.data, count) : 0;
  return cmp ? cmp : (a.size > b.size) - (a.size < b.size);
}

/** @brief Order named indices by their borrowed names. */
static int name_order(const void* lhs, const void* rhs) {
  const NamedIndex* a = lhs;
  const NamedIndex* b = rhs;
  return text_order(a->name, b->name);
}

/** @brief Build a sorted name index and detect repeated names. */
static datamunge_status
index_names(const datamunge_text* names, size_t count, const char* invalid, NamedIndex** out) {
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof(NamedIndex), &storage));
  NamedIndex* sorted = storage;
  *out               = sorted;
  for (size_t i = 0; i < count; ++i)
    sorted[i] = (NamedIndex){names[i], i};
  if (count > 1)
    qsort(sorted, count, sizeof *sorted, name_order);
  for (size_t i = 1; i < count; ++i)
    if (!text_order(sorted[i - 1].name, sorted[i].name))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
  return DATAMUNGE_OK;
}

/** @brief Find one name in its sorted index. */
static const NamedIndex* find_name(const NamedIndex* sorted, size_t count, datamunge_text name) {
  size_t lo = 0, hi = count;
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    const int    cmp = text_order(name, sorted[mid].name);
    if (!cmp)
      return sorted + mid;
    if (cmp < 0)
      hi = mid;
    else
      lo = mid + 1;
  }
  return NULL;
}

/** @brief Resolve relevant names in their original caller order. */
static datamunge_status match_names(
    const NamedIndex*     names,
    size_t                dimension,
    const datamunge_text* relevant,
    size_t                count,
    const char*           missing,
    size_t*               indices) {
  for (size_t i = 0; i < count; ++i) {
    const NamedIndex* match = find_name(names, dimension, relevant[i]);
    if (!match)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", missing);
    indices[i] = match->index;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_winnow_map_names(
    datamunge_algorithms_WinnowMapping mode,
    const datamunge_text*              names,
    size_t                             dimension,
    const datamunge_text*              relevant,
    size_t                             count,
    datamunge_text                     response,
    double                             cutoff,
    size_t*                            indices) {
  const char* invalid = "winnow: invalid predictor-name mapping";
  const char* missing = "winnow_disjunction_data: relevant feature not selected";
  switch (mode) {
    case DATAMUNGE_WINNOW_FIT_MAPPING:
      if (count)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
      break;
    case DATAMUNGE_WINNOW_DISJUNCTION_MAPPING:
      invalid = "winnow_disjunction_data: invalid names or cutoff";
      if (!response.size || !isfinite(cutoff))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
      break;
    case DATAMUNGE_WINNOW_PROBE_MAPPING:
      invalid = "winnow_disjunction_probes: invalid predictor mapping";
      missing = "winnow_disjunction_probes: unknown relevant name";
      break;
    default:
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
  }
  if (!dimension)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
  NamedIndex *     sorted = NULL, *targets = NULL;
  datamunge_status status = index_names(names, dimension, invalid, &sorted);
  if (status == DATAMUNGE_OK && mode != DATAMUNGE_WINNOW_PROBE_MAPPING &&
      find_name(sorted, dimension, response))
    status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
  if (status == DATAMUNGE_OK && count) {
    status = index_names(relevant, count, invalid, &targets);
    if (status == DATAMUNGE_OK)
      status = match_names(sorted, dimension, relevant, count, missing, indices);
  }
  datamunge_free(targets);
  datamunge_free(sorted);
  return status;
}

/** @brief Validate the whole selected prefix before applying its value semantics. */
static datamunge_status validate_column(Column column, size_t count) {
  if (column.is_string)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: numeric column required");
  for (size_t i = 0; i < count; ++i) {
    if (i >= column.size)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "NullableColumn index out of range");
    if (column.valid && !column.valid[i])
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "NullableColumn::at cannot access null value");
    if (!isfinite(column.numbers[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "winnow: non-finite numeric cell");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_winnow_disjunction_column(
    Column  column,
    size_t  count,
    double  cutoff,
    bool    relevant,
    double* out,
    double* labels) {
  if (!isfinite(cutoff))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "winnow_disjunction_data: invalid names or cutoff");
  DATAMUNGE_TRY(validate_column(column, count));
  for (size_t i = 0; i < count; ++i) {
    out[i] = column.numbers[i] > cutoff;
    if (relevant && out[i])
      labels[i] = 1;
  }
  return DATAMUNGE_OK;
}

/** @brief Copy one checked Boolean column into strided integer storage. */
static datamunge_status
decode_column(Column column, size_t count, const char* invalid, int* out, size_t stride) {
  DATAMUNGE_TRY(validate_column(column, count));
  for (size_t i = 0; i < count; ++i) {
    const double value = column.numbers[i];
    if (value != 0 && value != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s", invalid);
    out[i * stride] = (int)value;
  }
  return DATAMUNGE_OK;
}

/** @brief Decode the response first, then populate the feature rows. */
static datamunge_status decode(
    size_t                            count,
    size_t                            dimension,
    datamunge_algorithms_WinnowColumn column,
    void*                             user,
    Decoded*                          decoded) {
  Column source;
  DATAMUNGE_TRY(column(user, dimension, &source));
  void* storage = NULL;
  DATAMUNGE_TRY(array(count, sizeof *decoded->labels, &storage));
  decoded->labels = storage;
  DATAMUNGE_TRY(decode_column(source, count, "winnow: target must be Boolean", decoded->labels, 1));
  if (count && dimension > SIZE_MAX / count)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "winnow: storage capacity");
  DATAMUNGE_TRY(array(count * dimension, sizeof *decoded->values, &storage));
  decoded->values = storage;
  DATAMUNGE_TRY(array(count, sizeof *decoded->rows, &storage));
  decoded->rows = storage;
  for (size_t j = 0; j < dimension; ++j) {
    DATAMUNGE_TRY(column(user, j, &source));
    int* values = count ? decoded->values + j : NULL;
    DATAMUNGE_TRY(
        decode_column(source, count, "winnow: predictors must be Boolean", values, dimension));
  }
  for (size_t i = 0; i < count; ++i)
    decoded->rows[i] = (Row){dimension ? decoded->values + i * dimension : NULL, dimension};
  decoded->data = (Data){decoded->rows, count, dimension, {decoded->labels, count}};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_winnow_decode(
    size_t                            count,
    size_t                            dimension,
    datamunge_algorithms_WinnowColumn column,
    void*                             user,
    Decoded*                          out) {
  Decoded                result = {0};
  const datamunge_status status = decode(count, dimension, column, user, &result);
  if (status == DATAMUNGE_OK)
    *out = result;
  else
    datamunge_algorithms_WinnowDecoded_free(&result);
  return status;
}

void datamunge_algorithms_WinnowDecoded_free(Decoded* data) {
  if (data) {
    datamunge_free(data->rows);
    datamunge_free(data->labels);
    datamunge_free(data->values);
    *data = (Decoded){0};
  }
}

datamunge_status datamunge_algorithms_winnow_evaluate(
    Data                                   data,
    datamunge_cvec_f64                     weights,
    double                                 threshold,
    datamunge_algorithms_WinnowEvaluation* out) {
  DATAMUNGE_TRY(validate(data));
  DATAMUNGE_TRY(validate_model(weights, threshold, data.dimension));
  for (size_t j = 0; j < weights.size; ++j)
    if (!valid_weight(GET(weights, j)))
      return invalid_feature();
  datamunge_algorithms_WinnowEvaluation result = {0};
  for (size_t i = 0; i < data.count; ++i) {
    double score = 0;
    DATAMUNGE_TRY(dot(weights, data.rows[i], &score));
    const bool predicted = score > threshold;
    const bool positive  = data.labels.data[i] != 0;
    result.positives += positive;
    result.predicted_positives += predicted;
    result.false_positives += predicted && !positive;
    result.false_negatives += !predicted && positive;
  }
  result.mistakes = result.false_positives + result.false_negatives;
  result.accuracy = data.count ? 1 - result.mistakes / (double)data.count : NAN;
  *out            = result;
  return DATAMUNGE_OK;
}

typedef datamunge_algorithms_WinnowProbe Probe;

/** @brief Record the finite score and strict decision for one Boolean probe. */
static datamunge_status probe(double score, double threshold, bool expected, Probe* out) {
  if (!isfinite(score))
    return datamunge_error(DATAMUNGE_OVERFLOW, "winnow: weighted score overflow");
  *out = (Probe){score, expected, score > threshold};
  return DATAMUNGE_OK;
}

/** @brief Score the four forms of probe using the fitted feature order. */
static datamunge_status probes(
    datamunge_cvec_f64 weights,
    double             threshold,
    const size_t*      indices,
    size_t             count,
    unsigned char*     relevant,
    Probe*             out) {
  for (size_t i = 0; i < count; ++i) {
    const size_t j = indices[i];
    if (j >= weights.size || relevant[j])
      return datamunge_error(
          DATAMUNGE_INVALID_ARGUMENT, "winnow_disjunction_probes: invalid predictor mapping");
    relevant[j] = 1;
  }
  DATAMUNGE_TRY(probe(0, threshold, false, &out[0]));
  for (size_t i = 0; i < count; ++i)
    DATAMUNGE_TRY(probe(GET(weights, indices[i]), threshold, true, &out[i + 1]));
  double on = 0, off = 0;
  for (size_t j = 0; j < weights.size; ++j) {
    if (relevant[j])
      on += GET(weights, j);
    else
      off += GET(weights, j);
  }
  DATAMUNGE_TRY(probe(off, threshold, false, &out[count + 1]));
  return probe(on, threshold, count != 0, &out[count + 2]);
}

datamunge_status datamunge_algorithms_winnow_probes(
    datamunge_cvec_f64 weights,
    double             threshold,
    size_t             dimension,
    const size_t*      indices,
    size_t             count,
    Probe*             out) {
  DATAMUNGE_TRY(validate_model(weights, threshold, dimension));
  for (size_t j = 0; j < dimension; ++j)
    if (!valid_weight(GET(weights, j)))
      return invalid_feature();
  if (count > SIZE_MAX - 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "winnow: storage capacity");
  void* storage = NULL;
  DATAMUNGE_TRY(array(dimension, sizeof(unsigned char), &storage));
  unsigned char* relevant = storage;
  if (dimension)
    memset(relevant, 0, dimension);
  const datamunge_status status = probes(weights, threshold, indices, count, relevant, out);
  datamunge_free(relevant);
  return status;
}

void datamunge_algorithms_winnow_weight_logs(datamunge_cvec_f64 weights, double* out) {
  for (size_t j = 0; j < weights.size; ++j)
    out[j] = log2(GET(weights, j));
}
