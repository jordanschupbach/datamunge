/** @file prediction_panels.c
 *  @brief Classifier ranking and native image/bar prediction panels.
 */
#include <datamunge/plot/prediction_panels.h>

#include "detail/ranked_scores.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/** @brief Diagram layout dimensions for all examples. */
typedef struct PredictionLayout {
  double tile; /**< Image size. */
  double name_width; /**< Width of the class name column. */
  double bar_width; /**< Maximum bar width at probability 1. */
  double value_width; /**< Width of the numeric label column. */
  double cell_width; /**< Width of one example column. */
  double row_height; /**< Height of a row of examples. */
} PredictionLayout;

/** @brief Default slate used for class names. */
static const datamunge_plot_RGB ink = {51, 65, 85, 1};
/** @brief The color for the true class. */
static const datamunge_plot_RGB green = {22, 163, 74, 1};
/** @brief The color for a wrong first prediction. */
static const datamunge_plot_RGB red = {220, 38, 38, 1};
/** @brief The color for other non-true predictions. */
static const datamunge_plot_RGB grey = {148, 163, 184, 1};

/** @brief Scratch cutoff for maintaining a short sorted prefix without sorting the whole row. */
enum { SHORT_RANKING = 8 /**< Maximum insertion ranking length. */ };

/** @brief Reports failure to allocate ranking or rendering scratch. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate prediction panel storage");
}

/** @brief Reports a ranking or image scratch size overflow. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "prediction panel dimensions are too large");
}

datamunge_status datamunge_plot_class_probabilities(const datamunge_cvec_f64* logits, size_t count,
    const datamunge_vec_f64* out) {
  if (!count || !logits) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_probabilities: no rows");
  for (size_t i = 0; i < count; ++i) {
    const datamunge_cvec_f64 row = logits[i];
    if (!row.size || row.size != logits[0].size || !row.data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_probabilities: rows must be nonempty and equal length");
    if (!out || out[i].size != row.size || !out[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_probabilities: output rows must match the scores");
    double highest = datamunge_cvec_f64_get(row, 0);
    for (size_t j = 0; j < row.size; ++j) {
      const double v = datamunge_cvec_f64_get(row, j);
      if (!isfinite(v)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_probabilities: scores must be finite");
      if (highest < v) highest = v;
    }
    double total = 0;
    for (size_t j = 0; j < row.size; ++j) {
      const double value = exp(datamunge_cvec_f64_get(row, j) - highest);
      *datamunge_vec_f64_at(out[i], j) = value;
      total += value;
    }
    for (size_t j = 0; j < row.size; ++j) *datamunge_vec_f64_at(out[i], j) /= total;
  }
  return DATAMUNGE_OK;
}

/** @brief Maintains short rankings in order as scores arrive, or sorts longer rankings. */
static void rank_classes(datamunge_cvec_f64 probabilities, size_t count, RankedScore* scores) {
  if (count <= SHORT_RANKING) {
    size_t used = 0;
    for (size_t i = 0; i < probabilities.size; ++i) {
      const RankedScore item = {datamunge_cvec_f64_get(probabilities, i), i};
      size_t j = used < count ? used++ : count;
      while (j && datamunge_rank_before(item, scores[j - 1], true)) {
        if (j < count) scores[j] = scores[j - 1];
        --j;
      }
      if (j < count) scores[j] = item;
    }
    return;
  }
  for (size_t i = 0; i < probabilities.size; ++i)
    scores[i] = (RankedScore){datamunge_cvec_f64_get(probabilities, i), i};
  qsort(scores, probabilities.size, sizeof(*scores), datamunge_rank_highest_first);
}

datamunge_status datamunge_plot_top_k_classes(datamunge_cvec_f64 p, size_t k, size_t* out) {
  if (k > p.size) k = p.size;
  if (!k) return DATAMUNGE_OK;
  if (!p.data || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top_k_classes: missing scores or output");
  RankedScore prefix[SHORT_RANKING];
  if (k > SHORT_RANKING && p.size > SIZE_MAX / sizeof(RankedScore)) return too_large();
  RankedScore* scores = k <= SHORT_RANKING ? prefix : datamunge_alloc(p.size * sizeof(*scores));
  if (!scores) return no_memory();
  rank_classes(p, k, scores);
  for (size_t i = 0; i < k; ++i) out[i] = scores[i].index;
  if (scores != prefix) datamunge_free(scores);
  return DATAMUNGE_OK;
}

/** @brief Checks shared probability row shapes and truth indices. */
static datamunge_status check_predictions(const datamunge_cvec_f64* p, size_t rows, const int* labels, size_t n_labels) {
  if (!rows || rows != n_labels || !p || !labels)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top-k predictions: one label per probability row");
  for (size_t i = 0; i < rows; ++i)
    if (!p[i].data || !p[0].size || p[i].size != p[0].size || labels[i] < 0 || (size_t)labels[i] >= p[i].size)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top-k predictions: ragged rows or label out of range");
  return DATAMUNGE_OK;
}

/** @brief Sorts examples for ranked selection and caps the displayed count. */
static size_t choose_examples(RankedScore* examples, size_t eligible, size_t count, datamunge_plot_PredictionSelection select) {
  if (select == DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED) qsort(examples, eligible, sizeof(*examples), datamunge_rank_highest_first);
  if (select == DATAMUNGE_PLOT_PREDICTION_LEAST_CONFIDENT) qsort(examples, eligible, sizeof(*examples), datamunge_rank_lowest_first);
  return count < eligible ? count : eligible;
}

/** @brief Finds the best class and counts the classes ranked above the target in one pass. */
static RankedScore best_prediction(datamunge_cvec_f64 p, size_t target, size_t* rank) {
  RankedScore best = {datamunge_cvec_f64_get(p, 0), 0};
  const RankedScore truth = {datamunge_cvec_f64_get(p, target), target};
  *rank = 0;
  for (size_t i = 0; i < p.size; ++i) {
    const RankedScore candidate = {datamunge_cvec_f64_get(p, i), i};
    if (datamunge_rank_before(candidate, best, true)) best = candidate;
    *rank += datamunge_rank_before(candidate, truth, true);
  }
  return best;
}

datamunge_status datamunge_plot_select_predictions(const datamunge_cvec_f64* p, size_t rows, const int* labels,
    size_t n_labels, size_t count, datamunge_plot_PredictionSelection select, size_t* out, size_t* selected) {
  DATAMUNGE_TRY(check_predictions(p, rows, labels, n_labels));
  if (!selected || (count && !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "top-k predictions: missing selection output");
  *selected = 0;
  if (!count) return DATAMUNGE_OK;
  if (select != DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED && select != DATAMUNGE_PLOT_PREDICTION_LEAST_CONFIDENT) {
    *selected = count < rows ? count : rows;
    for (size_t i = 0; i < *selected; ++i) out[i] = i;
    return DATAMUNGE_OK;
  }
  if (rows > SIZE_MAX / sizeof(RankedScore)) return too_large();
  RankedScore* ordered = datamunge_alloc(rows * sizeof(*ordered));
  if (!ordered) return no_memory();
  size_t eligible = 0;
  for (size_t i = 0; i < rows; ++i) {
    size_t rank;
    const RankedScore best = best_prediction(p[i], (size_t)labels[i], &rank);
    if (select != DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED || best.index != (size_t)labels[i])
      ordered[eligible++] = (RankedScore){best.value, i};
  }
  *selected = choose_examples(ordered, eligible, count, select);
  for (size_t i = 0; i < *selected; ++i) out[i] = ordered[i].index;
  datamunge_free(ordered);
  return DATAMUNGE_OK;
}

/** @brief Maps a pooled channel value to an sRGB byte using 32 levels. */
static int channel(double value, const datamunge_plot_TopKPanelOptions* options) {
  const double t = (value - options->low) / (options->high - options->low);
  return (int)lround(255.0 * round(31.0 * (t < 0 ? 0 : t > 1 ? 1 : t)) / 31.0);
}

/** @brief Pools and draws one grayscale or RGB prediction thumbnail and its outline. */
static datamunge_status thumbnail(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* image,
    const datamunge_plot_TopKPanelOptions* options, double left, double top, double tile) {
  size_t height, width;
  double* values;
  DATAMUNGE_TRY(datamunge_plot_pool_image(image, options->max_side, &height, &width, &values));
  const size_t n = height * width;
  if (n > SIZE_MAX / sizeof(datamunge_plot_RGB)) {
    datamunge_free(values);
    return too_large();
  }
  datamunge_plot_RGB* cells = datamunge_alloc(n * sizeof(*cells));
  if (!cells) {
    datamunge_free(values);
    return no_memory();
  }
  for (size_t i = 0; i < n; ++i) {
    const double* v = values + i * image->channels;
    const int r = channel(v[0], options);
    cells[i] = image->channels == 3 ? (datamunge_plot_RGB){r, channel(v[1], options), channel(v[2], options), 1} :
        (datamunge_plot_RGB){r, r, r, 1};
  }
  datamunge_free(values);
  const datamunge_status status = datamunge_plot_Diagram_raster(diagram, (datamunge_plot_DiagramPoint){left, top},
      tile / (double)width, tile / (double)height, width, cells, n);
  datamunge_free(cells);
  if (status != DATAMUNGE_OK) return status;
  const datamunge_plot_DiagramPoint outline[] = {{left, top}, {left + tile, top}, {left + tile, top - tile},
                                                {left, top - tile}, {left, top}};
  const datamunge_plot_DiagramStroke stroke = {{148, 163, 184, 1}, .6, false, false};
  return datamunge_plot_Diagram_path(diagram, outline, 5, &stroke);
}

/** @brief Borrows a class label or writes the numeric class name to the provided buffer. */
static datamunge_text class_name(const datamunge_plot_TopKPanelOptions* options, size_t index, char fallback[32]) {
  if (options->n_classes) return options->class_names[index];
  datamunge_text_snprintf(fallback, 32, "%zu", index);
  return datamunge_text_of(fallback);
}

/** @brief Draws the image caption, including any missed-class suffix. */
static datamunge_status caption(datamunge_plot_Diagram* diagram, datamunge_plot_DiagramPoint center, datamunge_text name, bool wrong) {
  if (!wrong) return datamunge_plot_Diagram_label(diagram, center, name, 11, ink);
  datamunge_text_buffer label = {0};
  datamunge_text_append(&label, name);
  datamunge_text_append(&label, datamunge_text_of(" (missed)"));
  const datamunge_status status = label.failed ? no_memory() : datamunge_plot_Diagram_label(diagram, center,
      datamunge_text_n(label.data, label.size), 11, (datamunge_plot_RGB){185, 28, 28, 1});
  datamunge_text_buffer_free(&label);
  return status;
}

/** @brief Draws a rectangular probability bar at the specified row. */
static datamunge_status bar(datamunge_plot_Diagram* diagram, double x, double y, double width,
    datamunge_plot_RGB fill, datamunge_plot_RGB edge, double stroke_width) {
  const datamunge_plot_DiagramPoint points[] = {{x, y + .11}, {x + width, y + .11}, {x + width, y - .11}, {x, y - .11}};
  const datamunge_plot_DiagramStroke stroke = {edge, stroke_width, false, false};
  return datamunge_plot_Diagram_polygon(diagram, points, 4, fill, &stroke);
}

/** @brief Draws the selected example image and the first k sorted class scores. */
static datamunge_status draw_example(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* image,
    const RankedScore* rankings, size_t k, size_t truth, const datamunge_plot_TopKPanelOptions* options,
    const PredictionLayout* layout, double left, double top) {
  DATAMUNGE_TRY(thumbnail(diagram, image, options, left, top, layout->tile));
  char fallback[32];
  DATAMUNGE_TRY(caption(diagram, (datamunge_plot_DiagramPoint){left + layout->tile / 2, top - layout->tile - .22},
      class_name(options, truth, fallback), rankings[0].index != truth));
  for (size_t r = 0; r < k; ++r) {
    const double cy = top - .2 - .34 * (double)r, bx = left + layout->tile + .15 + layout->name_width;
    const RankedScore item = rankings[r];
    const datamunge_plot_RGB fill = item.index == truth ? green : r == 0 ? red : grey;
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram,
        (datamunge_plot_DiagramPoint){left + layout->tile + .15 + layout->name_width / 2, cy},
        class_name(options, item.index, fallback), 11, ink));
    DATAMUNGE_TRY(bar(diagram, bx, cy, layout->bar_width,
        (datamunge_plot_RGB){241, 245, 249, 1}, (datamunge_plot_RGB){203, 213, 225, 1}, .6));
    const double span = layout->bar_width * item.value;
    DATAMUNGE_TRY(bar(diagram, bx, cy, .04 < span ? span : .04, fill, fill, .5));
    char number[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(item.value, 2, number, sizeof(number));
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram,
        (datamunge_plot_DiagramPoint){bx + layout->bar_width + layout->value_width / 2 + .05, cy},
        datamunge_text_of(number), 10, (datamunge_plot_RGB){71, 85, 105, 1}));
  }
  return DATAMUNGE_OK;
}

/** @brief Writes the overall accuracy heading before rendering chosen examples. */
static datamunge_status heading(datamunge_plot_Diagram* diagram, datamunge_text title, double center,
    size_t top1, size_t topk, size_t k, size_t rows) {
  if (title.size)
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){center, .45}, title, 20,
        (datamunge_plot_RGB){15, 23, 42, 1}));
  char a[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], b[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
  char subtitle[sizeof(a) + sizeof(b) + 96];
  datamunge_plot_format_value(100.0 * (double)top1 / (double)rows, 1, a, sizeof(a));
  datamunge_plot_format_value(100.0 * (double)topk / (double)rows, 1, b, sizeof(b));
  datamunge_text_snprintf(subtitle, sizeof(subtitle), "top-1 %s%%, top-%zu %s%% of %zu", a, k, b, rows);
  return datamunge_plot_Diagram_label(diagram, (datamunge_plot_DiagramPoint){center, 0}, datamunge_text_of(subtitle), 12,
      (datamunge_plot_RGB){100, 116, 139, 1});
}

/** @brief Ranks the dataset for an accuracy summary and draws the selected examples. */
static datamunge_status draw_predictions(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* images,
    const datamunge_cvec_f64* p, size_t rows, const int* labels, const datamunge_plot_TopKPanelOptions* o,
    RankedScore* examples, RankedScore* classes) {
  const size_t k = o->k < p[0].size ? o->k : p[0].size;
  size_t top1 = 0, topk = 0, eligible = 0;
  for (size_t i = 0; i < rows; ++i) {
    const size_t truth = (size_t)labels[i];
    size_t rank;
    const RankedScore best = best_prediction(p[i], truth, &rank);
    top1 += rank == 0;
    topk += rank < k;
    if (o->selection != DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED || rank != 0) examples[eligible++] = (RankedScore){best.value, i};
  }
  const size_t count = choose_examples(examples, eligible, o->count, o->selection);
  const double tile = 1.25, name = 1.25, width = 1.5, value = .6;
  const double bars = .34 * (double)k;
  const PredictionLayout layout = {tile, name, width, value, tile + .15 + name + width + value + .35,
                                   (tile < bars ? bars : tile) + .55};
  const size_t needed = count ? count : 1;
  const size_t cols = o->columns < needed ? o->columns : needed;
  DATAMUNGE_TRY(heading(diagram, o->title, (double)cols * layout.cell_width / 2, top1, topk, k, rows));
  for (size_t q = 0; q < count; ++q) {
    const size_t i = examples[q].index;
    const double left = (double)(q % cols) * layout.cell_width;
    const double top = -.45 - (double)(q / cols) * layout.row_height;
    rank_classes(p[i], k, classes);
    DATAMUNGE_TRY(draw_example(diagram, &images[i], classes, k, (size_t)labels[i], o, &layout, left, top));
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_plot_top_k_predictions(const datamunge_plot_SheetImage* images, size_t n_images,
    const datamunge_cvec_f64* p, size_t rows, const int* labels, size_t n_labels,
    const datamunge_plot_TopKPanelOptions* options, datamunge_plot_Diagram** out) {
  DATAMUNGE_TRY(check_predictions(p, rows, labels, n_labels));
  if (!images || n_images != rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_top_k_predictions: one image per example");
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_top_k_predictions: missing output");
  *out = NULL;
  const datamunge_plot_TopKPanelOptions defaults = {NULL, 0, 3, 8, 4, DATAMUNGE_PLOT_PREDICTION_FIRST, {0}, 0, 1, 32};
  if (!options) options = &defaults;
  if (!options->k || !options->columns || !(options->high > options->low))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_top_k_predictions: k and columns must be positive, high > low");
  if (options->n_classes && (!options->class_names || options->n_classes != p[0].size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_top_k_predictions: one name per class");
  const size_t k = options->k < p[0].size ? options->k : p[0].size;
  const size_t class_scratch = k <= SHORT_RANKING ? k : p[0].size;
  if (rows > SIZE_MAX / sizeof(RankedScore) || class_scratch > SIZE_MAX / sizeof(RankedScore) - rows) return too_large();
  RankedScore* scratch = datamunge_alloc((rows + class_scratch) * sizeof(*scratch));
  if (!scratch) return no_memory();
  datamunge_plot_Diagram* diagram = NULL;
  datamunge_status status = datamunge_plot_Diagram_create(64, 1500, &diagram);
  if (status == DATAMUNGE_OK)
    status = draw_predictions(diagram, images, p, rows, labels, options, scratch, scratch + rows);
  datamunge_free(scratch);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}
