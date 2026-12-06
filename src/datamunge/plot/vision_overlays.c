/** @file vision_overlays.c
 *  @brief Native detection matches, per-class IoU, and overlays.
 */
#include <datamunge/plot/vision_overlays.h>

#include "detail/ranked_scores.h"

#include <datamunge/base/alloc.h>
#include <datamunge/plot/heatmap.h>

#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/** @brief Alias for overlay coordinates. */
typedef datamunge_plot_DiagramPoint Point;

/** @brief Alias for layer colors. */
typedef datamunge_plot_RGB Color;

/** @brief Caption ink for detection summaries. */
static const Color slate = {100,116,139,1};

/** @brief Caption ink for individual tiles. */
static const Color caption_ink = {71,85,105,1};

/** @brief Reports an unrepresentable overlay allocation. */
static datamunge_status too_large(void) {
  return datamunge_error(DATAMUNGE_LENGTH_ERROR, "vision overlays: image or result too large");
}

/** @brief Reports failed scratch allocation. */
static datamunge_status no_memory(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "could not allocate vision overlay scratch");
}

/** @brief Returns the smaller value with the first operand winning ties. */
static double smaller(double a, double b) { return b < a ? b : a; }

/** @brief Returns the larger value with the first operand winning ties. */
static double larger(double a, double b) { return a < b ? b : a; }

/** @brief Clamps a coordinate or intensity without changing NaNs. */
static double clamp(double value, double low, double high) {
  return value < low ? low : value > high ? high : value;
}

double datamunge_plot_box_iou(datamunge_plot_DetectionBox a, datamunge_plot_DetectionBox b) {
  const double iw = larger(0, smaller(a.x1, b.x1) - larger(a.x0, b.x0));
  const double ih = larger(0, smaller(a.y1, b.y1) - larger(a.y0, b.y0));
  const double intersection = iw * ih;
  const double area_a = larger(0, a.x1 - a.x0) * larger(0, a.y1 - a.y0);
  const double area_b = larger(0, b.x1 - b.x0) * larger(0, b.y1 - b.y0);
  const double union_area = area_a + area_b - intersection;
  return union_area > 0 ? intersection / union_area : 0;
}

/** @brief Lookup entry for a ground-truth box within its image and class. */
typedef struct TruthIndex {
  size_t image; /**< Image id. */
  int label;    /**< Class id within that image. */
  size_t index; /**< Original truth position. */
} TruthIndex;

/** @brief Orders lookup keys by image and then by class. */
static int compare_group(TruthIndex a, TruthIndex b) {
  if (a.image != b.image) return a.image < b.image ? -1 : 1;
  return (a.label > b.label) - (a.label < b.label);
}

/** @brief Sorts the lookup and preserves input order within each class. */
static int compare_truth(const void* first, const void* second) {
  const TruthIndex a = *(const TruthIndex*)first, b = *(const TruthIndex*)second;
  const int group = compare_group(a, b);
  return group ? group : (a.index > b.index) - (a.index < b.index);
}

/** @brief Finds the start of the image and class range, or its insertion position. */
static size_t lower_group(const TruthIndex* truth, size_t count, TruthIndex key) {
  size_t first = 0;
  while (first < count) {
    const size_t mid = first + (count - first) / 2;
    if (compare_group(truth[mid], key) < 0) first = mid + 1;
    else count = mid;
  }
  return first;
}

datamunge_status datamunge_plot_match_detections(const datamunge_plot_DetectionBox* predictions,
    size_t n_predictions, const datamunge_plot_DetectionBox* truth, size_t n_truth, double iou_threshold,
    double score_threshold, long* prediction_truth, bool* truth_found, datamunge_plot_DetectionCounts* counts) {
  if ((n_predictions && (!predictions || !prediction_truth)) || (n_truth && (!truth || !truth_found)) || !counts)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "match_detections: missing boxes or output");
  if (n_predictions > SIZE_MAX / sizeof(RankedScore) || n_truth > SIZE_MAX / sizeof(TruthIndex) ||
      n_truth > (unsigned long)LONG_MAX) return too_large();
  RankedScore* order = n_predictions ? datamunge_alloc(n_predictions * sizeof(*order)) : NULL;
  TruthIndex* lookup = n_predictions && n_truth ? datamunge_alloc(n_truth * sizeof(*lookup)) : NULL;
  if (n_predictions && (!order || (n_truth && !lookup))) {
    datamunge_free(lookup);
    datamunge_free(order);
    return no_memory();
  }
  for (size_t i = 0; i < n_predictions; ++i) {
    prediction_truth[i] = -2;
    order[i] = (RankedScore){predictions[i].score, i};
  }
  for (size_t t = 0; t < n_truth; ++t) truth_found[t] = false;
  if (lookup) {
    for (size_t t = 0; t < n_truth; ++t) lookup[t] = (TruthIndex){truth[t].image, truth[t].label, t};
    qsort(lookup, n_truth, sizeof(*lookup), compare_truth);
  }
  if (n_predictions) qsort(order, n_predictions, sizeof(*order), datamunge_rank_highest_first);
  *counts = (datamunge_plot_DetectionCounts){0,0,n_truth};
  for (size_t j = 0; j < n_predictions; ++j) {
    const size_t i = order[j].index;
    const datamunge_plot_DetectionBox box = predictions[i];
    if (box.score < score_threshold) continue;
    long best = -1;
    double best_iou = iou_threshold;
    const TruthIndex key = {box.image, box.label, 0};
    const size_t start = lower_group(lookup, n_truth, key);
    for (size_t k = start; k < n_truth && compare_group(lookup[k], key) == 0; ++k) {
      const size_t t = lookup[k].index;
      if (truth_found[t]) continue;
      const double value = datamunge_plot_box_iou(box, truth[t]);
      if (value >= best_iou) {
        best_iou = value;
        best = (long)t;
      }
    }
    prediction_truth[i] = best;
    if (best >= 0) {
      truth_found[best] = true;
      ++counts->true_positives;
      --counts->missed;
    } else ++counts->false_positives;
  }
  datamunge_free(lookup);
  datamunge_free(order);
  return DATAMUNGE_OK;
}

/** @brief Checks the image shape before multiplying its extents. */
static bool valid_image(const datamunge_plot_SheetImage* image) {
  return image->width && image->height && (image->channels == 1 || image->channels == 3) && image->values &&
      image->height <= SIZE_MAX / image->width / image->channels &&
      image->n_values == image->height * image->width * image->channels;
}

/** @brief Reports an invalid image shape. */
static datamunge_status image_error(void) {
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "vision overlays: images must be height × width × channels (1 or 3)");
}

/** @brief Maps an intensity to one of 32 byte levels to keep the SVG compact. */
static int channel(double value, double low, double high) {
  const double scaled = clamp((value - low) / (high - low), 0, 1);
  return isnan(scaled) ? 0 : (int)lround(255.0 * round(31.0 * scaled) / 31.0);
}

/** @brief Computes a grayscale or RGB cell from an image's channel-fastest values. */
static Color pixel(const datamunge_plot_SheetImage* image, size_t i, double low, double high) {
  const double* v = image->values + i * image->channels;
  const int r = channel(v[0], low, high);
  if (image->channels == 1) return (Color){r,r,r,1};
  return (Color){r,channel(v[1], low, high),channel(v[2], low, high),1};
}

/** @brief Blends two colors using the overlay opacity. */
static Color blend(Color a, Color b, double opacity) {
  return (Color){(int)lround(a.r + opacity * (b.r - a.r)), (int)lround(a.g + opacity * (b.g - a.g)),
      (int)lround(a.b + opacity * (b.b - a.b)), 1};
}

/** @brief Draws the slate frame around an image tile. */
static datamunge_status frame(datamunge_plot_Diagram* diagram, Point corner, double tile) {
  const Point p[] = {corner,{corner.x+tile,corner.y},{corner.x+tile,corner.y-tile},{corner.x,corner.y-tile},corner};
  const datamunge_plot_DiagramStroke stroke = {{148,163,184,1},.6,false,false};
  return datamunge_plot_Diagram_path(diagram, p, 5, &stroke);
}

/** @brief Draws a clipped detection box and optionally labels its upper left corner. */
static datamunge_status box_outline(datamunge_plot_Diagram* diagram, Point corner, const datamunge_plot_SheetImage* image,
    double tile, datamunge_plot_DetectionBox box, datamunge_plot_DiagramStroke stroke, datamunge_text caption) {
  const double sx = tile / (double)image->width, sy = tile / (double)image->height;
  const double x0 = corner.x + clamp(box.x0, 0, (double)image->width) * sx;
  const double x1 = corner.x + clamp(box.x1, 0, (double)image->width) * sx;
  const double y0 = corner.y - clamp(box.y0, 0, (double)image->height) * sy;
  const double y1 = corner.y - clamp(box.y1, 0, (double)image->height) * sy;
  const Point p[] = {{x0,y0},{x1,y0},{x1,y1},{x0,y1},{x0,y0}};
  DATAMUNGE_TRY(datamunge_plot_Diagram_path(diagram, p, 5, &stroke));
  if (!caption.size) return DATAMUNGE_OK;
  return datamunge_plot_Diagram_label(diagram, (Point){x0+.32,y0+.1}, caption, 8, stroke.color);
}

/** @brief Writes a decimal percentage, or n/a when the denominator is zero. */
static void percentage(size_t a, size_t b, char* out, size_t capacity) {
  if (!b) {
    memcpy(out, "n/a", 4);
    return;
  }
  const size_t n = datamunge_plot_format_value(100.0 * (double)a / (double)b, 1, out, capacity - 1);
  out[n] = '%';
  out[n + 1] = '\0';
}

/** @brief Writes overall precision and recall beneath the detection title. */
static datamunge_status detection_summary(datamunge_plot_Diagram* diagram, double center,
    datamunge_plot_DetectionCounts counts, size_t n_truth, const datamunge_plot_DetectionOverlayOptions* options) {
  if (options->title.size)
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (Point){center,.5}, options->title, 20, (Color){15,23,42,1}));
  char score[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], iou[sizeof(score)], precision[sizeof(score)+1], recall[sizeof(precision)];
  char label[4 * sizeof(score) + 160];
  datamunge_plot_format_value(options->score_threshold, 3, score, sizeof(score));
  datamunge_plot_format_value(options->iou_threshold, 3, iou, sizeof(iou));
  percentage(counts.true_positives, counts.true_positives + counts.false_positives, precision, sizeof(precision));
  percentage(counts.true_positives, n_truth, recall, sizeof(recall));
  datamunge_text_snprintf(label, sizeof(label), "score ≥ %s, IoU ≥ %s: precision %s, recall %s (%zu matched, %zu false, %zu missed)",
      score, iou, precision, recall, counts.true_positives, counts.false_positives, counts.missed);
  return datamunge_plot_Diagram_label(diagram, (Point){center,0}, datamunge_text_of(label), 12, slate);
}

/** @brief Borrowed match inputs and caller-owned result arrays for drawing one sheet. */
typedef struct Matches {
  const datamunge_plot_DetectionBox* pred;  /**< Predictions. */
  size_t n_pred;                            /**< Number of predictions. */
  const datamunge_plot_DetectionBox* truth; /**< Ground-truth boxes. */
  size_t n_truth;                           /**< Number of truth boxes. */
  const long* indices;                      /**< Truth index per prediction, or sentinel. */
  const bool* found;                        /**< Flags for matched truth boxes. */
} Matches;

/** @brief Draws a detection tile, its highlighted boxes, and per-image match totals. */
static datamunge_status detection_tile(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* image,
    Point corner, size_t index, const Matches* m, const datamunge_plot_DetectionOverlayOptions* options) {
  const double tile = options->tile;
  const size_t n = image->height * image->width;
  if (n > SIZE_MAX / sizeof(Color)) return too_large();
  Color* cells = datamunge_alloc(n * sizeof(*cells));
  if (!cells) return no_memory();
  for (size_t i = 0; i < n; ++i) cells[i] = pixel(image, i, options->low, options->high);
  const datamunge_status bitmap = datamunge_plot_Diagram_raster(diagram, corner, tile / (double)image->width,
      tile / (double)image->height, image->width, cells, n);
  datamunge_free(cells);
  DATAMUNGE_TRY(bitmap);
  DATAMUNGE_TRY(frame(diagram, corner, tile));
  const Color found = {22,163,74,1}, missed = {217,119,6,1}, tp = {37,99,235,1}, fp = {220,38,38,1};
  size_t matched = 0, unmatched = 0, misses = 0;
  for (size_t t = 0; t < m->n_truth; ++t) {
    if (m->truth[t].image != index) continue;
    const bool ok = m->found[t];
    const datamunge_plot_DiagramStroke stroke = {ok ? found : missed, ok ? 1.6 : 2.4, false, true};
    DATAMUNGE_TRY(box_outline(diagram, corner, image, tile, m->truth[t], stroke, (datamunge_text){0}));
    misses += !ok;
  }
  for (size_t i = 0; i < m->n_pred; ++i) {
    const datamunge_plot_DetectionBox box = m->pred[i];
    if (box.image != index || m->indices[i] == -2) continue;
    const bool ok = m->indices[i] >= 0;
    matched += ok;
    unmatched += !ok;
    const datamunge_plot_DiagramStroke stroke = {ok ? tp : fp,1.6,false,false};
    char score[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE];
    datamunge_plot_format_value(box.score, 2, score, sizeof(score));
    datamunge_text_buffer label = {0};
    if (box.label >= 0 && (size_t)box.label < options->n_classes)
      datamunge_text_append(&label, options->class_names[box.label]);
    else datamunge_text_appendf(&label, "%d", box.label);
    datamunge_text_appendf(&label, " %s", score);
    const datamunge_status status = label.failed ? no_memory() :
        box_outline(diagram, corner, image, tile, box, stroke, datamunge_text_n(label.data, label.size));
    datamunge_text_buffer_free(&label);
    DATAMUNGE_TRY(status);
  }
  char label[96];
  datamunge_text_snprintf(label, sizeof(label), "%zu matched, %zu false, %zu missed", matched, unmatched, misses);
  return datamunge_plot_Diagram_label(diagram, (Point){corner.x + tile/2,corner.y - tile - .25},
      datamunge_text_of(label), 10, caption_ink);
}

datamunge_status datamunge_plot_detections(const datamunge_plot_SheetImage* images, size_t count,
    const datamunge_plot_DetectionBox* predictions, size_t n_predictions, const datamunge_plot_DetectionBox* truth,
    size_t n_truth, const datamunge_plot_DetectionOverlayOptions* options, datamunge_plot_Diagram** out) {
  const datamunge_plot_DetectionOverlayOptions defaults = {NULL,0,.5,.5,4,2.6,{0},0,1};
  if (!options) options = &defaults;
  if (!count || !images || !options->columns || !(options->tile > 0) || !(options->high > options->low))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_detections: need images, columns, tile > 0, high > low");
  if (!out || (n_predictions && !predictions) || (n_truth && !truth) || (options->n_classes && !options->class_names))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_detections: missing boxes, names or output");
  for (size_t i = 0; i < count; ++i) if (!valid_image(&images[i])) return image_error();
  for (size_t i = 0; i < n_predictions; ++i)
    if (predictions[i].image >= count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_detections: a box refers to a missing image");
  for (size_t i = 0; i < n_truth; ++i)
    if (truth[i].image >= count) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_detections: a box refers to a missing image");
  if (n_predictions > SIZE_MAX / sizeof(long) || n_truth > SIZE_MAX / sizeof(bool)) return too_large();

  long* indices = n_predictions ? datamunge_alloc(n_predictions * sizeof(*indices)) : NULL;
  bool* found = n_truth ? datamunge_alloc(n_truth * sizeof(*found)) : NULL;
  const Matches matches = {predictions,n_predictions,truth,n_truth,indices,found};
  datamunge_plot_DetectionCounts counts = {0};
  datamunge_status status = (n_predictions && !indices) || (n_truth && !found) ? no_memory() :
      datamunge_plot_match_detections(predictions, n_predictions, truth, n_truth, options->iou_threshold,
          options->score_threshold, indices, found, &counts);
  datamunge_plot_Diagram* diagram = NULL;
  if (status == DATAMUNGE_OK) status = datamunge_plot_Diagram_create(64,1500,&diagram);
  const size_t columns = count < options->columns ? count : options->columns;
  const double spacing = options->tile + .3;
  if (status == DATAMUNGE_OK) status = detection_summary(diagram, (double)columns * spacing / 2, counts, n_truth, options);
  for (size_t i = 0; i < count && status == DATAMUNGE_OK; ++i) {
    const Point corner = {(double)(i % columns) * spacing, -.45 - (double)(i / columns) * (spacing + .45)};
    status = detection_tile(diagram, &images[i], corner, i, &matches, options);
  }
  datamunge_free(indices);
  datamunge_free(found);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}

datamunge_status datamunge_plot_class_iou(datamunge_plot_ClassMask truth, datamunge_plot_ClassMask prediction,
    size_t classes, double* out) {
  if (!truth.count || prediction.count != truth.count || !truth.values || !prediction.values || !classes || !out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_iou: need equal nonempty masks");
  if (classes > SIZE_MAX / sizeof(double) / 2) return too_large();
  double* intersection = datamunge_calloc(2 * classes, sizeof(*intersection));
  if (!intersection) return no_memory();
  double* union_counts = intersection + classes;
  for (size_t i = 0; i < truth.count; ++i) {
    const int t = truth.values[i], p = prediction.values[i];
    if (t < 0 || p < 0 || (size_t)t >= classes || (size_t)p >= classes) {
      datamunge_free(intersection);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "class_iou: class index out of range");
    }
    ++union_counts[t];
    if (t == p) ++intersection[t];
    else ++union_counts[p];
  }
  for (size_t i = 0; i < classes; ++i)
    out[i] = union_counts[i] > 0 ? intersection[i] / union_counts[i] : copysign(NAN, 1);
  datamunge_free(intersection);
  return DATAMUNGE_OK;
}

/** @brief Draws reference values, headings and tick labels for the per-class chart. */
static datamunge_status iou_axes(datamunge_plot_PlotBuilder* plot, const double* ticks,
    const datamunge_text* class_names, size_t count, size_t present, size_t lowest, double mean, double low,
    datamunge_text title) {
  char mean_value[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE], low_value[sizeof(mean_value)], line[sizeof(mean_value)+8];
  datamunge_plot_format_value(mean, 3, mean_value, sizeof(mean_value));
  datamunge_plot_format_value(low, 3, low_value, sizeof(low_value));
  datamunge_text_snprintf(line, sizeof(line), "mean %s", mean_value);
  const double x[] = {-.5, (double)count - .5}, y[] = {mean,mean};
  DATAMUNGE_TRY(datamunge_plot_line(plot, x, 2, y, 2, datamunge_text_of(line), (Color){220,38,38,1}, 1.6));
  DATAMUNGE_TRY(datamunge_plot_x_ticks(plot, ticks, count, class_names, count));
  datamunge_plot_PlotSettings* settings = datamunge_plot_settings(plot);
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_x_limits(settings, -.6, (double)count - .4));
  DATAMUNGE_TRY(datamunge_plot_PlotSettings_set_y_limits(settings, 0, 1.25));
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_TITLE, title));

  datamunge_text_buffer subtitle = {0};
  datamunge_text_appendf(&subtitle, "mean IoU %s over %zu classes; lowest ", mean_value, present);
  datamunge_text_append(&subtitle, class_names[lowest]);
  datamunge_text_appendf(&subtitle, " %s", low_value);
  const datamunge_status status = subtitle.failed ? no_memory() :
      datamunge_plot_set_text(plot, DATAMUNGE_PLOT_SUBTITLE, datamunge_text_n(subtitle.data, subtitle.size));
  datamunge_text_buffer_free(&subtitle);
  DATAMUNGE_TRY(status);
  DATAMUNGE_TRY(datamunge_plot_set_text(plot, DATAMUNGE_PLOT_X_LABEL, datamunge_text_of("class")));
  return datamunge_plot_set_text(plot, DATAMUNGE_PLOT_Y_LABEL, datamunge_text_of("intersection over union"));
}

datamunge_status datamunge_plot_class_iou_chart(datamunge_plot_PlotBuilder* plot, const double* iou,
    size_t count, const datamunge_text* class_names, size_t n_classes, datamunge_text title) {
  if (!count || count != n_classes || !iou || !class_names || !plot)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_class_iou: one name per class");
  if (count > SIZE_MAX / sizeof(double) / 3) return too_large();
  double* x = datamunge_alloc(3 * count * sizeof(*x));
  if (!x) return no_memory();
  double* y = x + count;
  double* ticks = y + count;
  size_t present = 0, lowest = 0;
  double sum = 0, low = 2;
  for (size_t i = 0; i < count; ++i) {
    ticks[i] = (double)i;
    if (isnan(iou[i])) continue;
    x[present] = (double)i;
    y[present++] = iou[i];
    sum += iou[i];
    if (iou[i] < low) {
      low = iou[i];
      lowest = i;
    }
  }
  datamunge_status status;
  if (present) {
    status = datamunge_plot_bars(plot, x, present, y, present, datamunge_text_of("IoU"), (Color){37,99,235,1}, .7);
    if (status == DATAMUNGE_OK)
      status = iou_axes(plot, ticks, class_names, count, present, lowest, sum / (double)present, low, title);
  } else status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_class_iou: no class is present");
  datamunge_free(x);
  return status;
}

/** @brief Default mask colors, including the uncolored background slot. */
static const Color mask_palette[] = {{148,163,184,1},{239,68,68,1},{34,197,94,1},{59,130,246,1},
    {234,179,8,1},{168,85,247,1},{20,184,166,1},{249,115,22,1}};

/** @brief Caption and heading color of a diagram label. */
static const Color label_ink = {15,23,42,1};

/** @brief Returns a class's configured color, or a fallback palette entry. */
static Color class_color(size_t label, const datamunge_plot_SegmentationOverlayOptions* options) {
  if (label < options->n_colors) return options->colors[label];
  return mask_palette[label % (sizeof(mask_palette) / sizeof(*mask_palette))];
}

/** @brief Finds the first class with the highest count in a pooled block. */
static size_t dominant_class(const size_t* counts, size_t n) {
  size_t best = 0;
  for (size_t i = 1; i < n; ++i)
    if (counts[i] > counts[best]) best = i;
  return best;
}

/** @brief Counts truth classes, predictions and errors within one original-size block. */
static void block_classes(const datamunge_plot_SheetImage* image, datamunge_plot_ClassMask truth,
    datamunge_plot_ClassMask prediction, size_t row, size_t col, size_t factor, size_t n_classes, size_t* counts,
    size_t* t, size_t* p, bool* bad) {
  if (factor <= 1) {
    const size_t i = row * image->width + col;
    *t = (size_t)truth.values[i];
    *p = (size_t)prediction.values[i];
    *bad = *t != *p;
    return;
  }
  memset(counts, 0, 2 * n_classes * sizeof(*counts));
  size_t* pred_counts = counts + n_classes;
  size_t wrong = 0, all = 0;
  // Deliberately use the height-derived factor on both axes, as the C++ overlay did.
  const size_t r0 = row * factor, c0 = col * factor;
  const size_t r1 = r0 < image->height && factor < image->height - r0 ? r0 + factor : image->height;
  const size_t c1 = c0 < image->width && factor < image->width - c0 ? c0 + factor : image->width;
  for (size_t r = r0; r < r1; ++r) {
    for (size_t c = c0; c < c1; ++c) {
      const size_t i = r * image->width + c;
      ++counts[truth.values[i]];
      ++pred_counts[prediction.values[i]];
      wrong += truth.values[i] != prediction.values[i];
      ++all;
    }
  }
  *t = dominant_class(counts, n_classes);
  *p = dominant_class(pred_counts, n_classes);
  *bad = wrong > all / 2;
}

/** @brief Caches the four pooled image layers and draws them in column order. */
static datamunge_status segmentation_tiles(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* image,
    const datamunge_plot_SheetImage* pooled, datamunge_plot_ClassMask truth, datamunge_plot_ClassMask prediction,
    const datamunge_plot_SegmentationOverlayOptions* options, double top) {
  const size_t n = pooled->height * pooled->width;
  const size_t factor = image->height / pooled->height + (image->height % pooled->height != 0);
  if (n > SIZE_MAX / sizeof(Color) / 4 ||
      (factor > 1 && options->n_classes > SIZE_MAX / sizeof(size_t) / 2)) return too_large();
  Color* colors = datamunge_alloc(4 * n * sizeof(*colors));
  size_t* counts = factor > 1 ? datamunge_alloc(2 * options->n_classes * sizeof(*counts)) : NULL;
  if (!colors || (factor > 1 && !counts)) {
    datamunge_free(counts);
    datamunge_free(colors);
    return no_memory();
  }
  for (size_t r = 0; r < pooled->height; ++r) {
    for (size_t c = 0; c < pooled->width; ++c) {
      const size_t i = r * pooled->width + c;
      size_t t, p;
      bool bad;
      block_classes(image, truth, prediction, r, c, factor, options->n_classes, counts, &t, &p, &bad);
      const Color base = pixel(pooled, i, options->low, options->high);
      colors[i] = base;
      colors[n+i] = t ? blend(base, class_color(t, options), options->opacity) : base;
      colors[2*n+i] = p ? blend(base, class_color(p, options), options->opacity) : base;
      colors[3*n+i] = bad ? (Color){220,38,38,1} : blend(base, (Color){255,255,255,1}, .7);
    }
  }
  const double tile = options->tile;
  const double sx = tile / (double)pooled->width, sy = tile / (double)pooled->height;
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < 4 && status == DATAMUNGE_OK; ++i) {
    const Point corner = {(double)i * (tile + .2),top};
    status = datamunge_plot_Diagram_raster(diagram, corner, sx, sy, pooled->width, colors + i*n, n);
    if (status == DATAMUNGE_OK) status = frame(diagram, corner, tile);
  }
  datamunge_free(counts);
  datamunge_free(colors);
  return status;
}

/** @brief Validates and pools one image row, retaining its full-resolution accuracy. */
static datamunge_status segmentation_row(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* image,
    datamunge_plot_ClassMask truth, datamunge_plot_ClassMask prediction,
    const datamunge_plot_SegmentationOverlayOptions* options, double top) {
  if (!valid_image(image)) return image_error();
  const size_t pixels = image->height * image->width;
  if (truth.count != pixels || prediction.count != pixels || !truth.values || !prediction.values)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmentation_overlays: masks must be height × width");
  size_t right = 0;
  for (size_t i = 0; i < pixels; ++i) {
    const int t = truth.values[i], p = prediction.values[i];
    if (t < 0 || p < 0 || (size_t)t >= options->n_classes || (size_t)p >= options->n_classes)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmentation_overlays: class index without a name");
    right += t == p;
  }
  size_t height, width;
  double* values;
  DATAMUNGE_TRY(datamunge_plot_pool_image(image, options->max_side ? options->max_side : 1, &height, &width, &values));
  const datamunge_plot_SheetImage pooled = {height,width,image->channels,values,height*width*image->channels,image->label};
  const datamunge_status status = segmentation_tiles(diagram, image, &pooled, truth, prediction, options, top);
  datamunge_free(values);
  DATAMUNGE_TRY(status);
  char pct[DATAMUNGE_PLOT_FORMAT_VALUE_SIZE+1], caption[sizeof(pct)+20];
  percentage(right, pixels, pct, sizeof(pct));
  datamunge_text_snprintf(caption, sizeof(caption), "pixels right %s", pct);
  return datamunge_plot_Diagram_label(diagram, (Point){2*(options->tile+.2) + options->tile/2, top - options->tile - .2},
      datamunge_text_of(caption), 10, caption_ink);
}

/** @brief Adds one legend swatch per nonbackground class. */
static datamunge_status segmentation_legend(datamunge_plot_Diagram* diagram, double top, double width,
    const datamunge_plot_SegmentationOverlayOptions* options) {
  for (size_t c = 1; c < options->n_classes; ++c) {
    const double center = ((double)c - .5) * width / (double)options->n_classes;
    const Point p[] = {{center-.5,top+.1},{center-.3,top+.1},{center-.3,top-.1},{center-.5,top-.1}};
    const Color color = class_color(c, options);
    const datamunge_plot_DiagramStroke stroke = {color,.5,false,false};
    DATAMUNGE_TRY(datamunge_plot_Diagram_polygon(diagram, p, 4, color, &stroke));
    const datamunge_text label = options->class_names[c];
    double measure;
    DATAMUNGE_TRY(datamunge_plot_Diagram_measure_text(label, 11, &measure));
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (Point){center - .2 + measure / 64.0 / 2 + .12, top},
        label, 11, label_ink));
  }
  return DATAMUNGE_OK;
}

/** @brief Draws the segmentation headings, image rows and legend. */
static datamunge_status draw_segmentation(datamunge_plot_Diagram* diagram, const datamunge_plot_SheetImage* images,
    size_t count, const datamunge_plot_ClassMask* truth, const datamunge_plot_ClassMask* prediction,
    const datamunge_plot_SegmentationOverlayOptions* options) {
  const double tile = options->tile, width = 4 * (tile + .2);
  if (options->title.size)
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (Point){width/2,.55}, options->title, 20, label_ink));
  const char* headings[] = {"image","truth","prediction","errors (red)"};
  for (size_t i = 0; i < 4; ++i)
    DATAMUNGE_TRY(datamunge_plot_Diagram_label(diagram, (Point){(double)i*(tile+.2)+tile/2,.05},
        datamunge_text_of(headings[i]), 13, label_ink));
  double top = -.2;
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(segmentation_row(diagram, &images[i], truth[i], prediction[i], options, top));
    top -= tile + .2 + .4;
  }
  return segmentation_legend(diagram, top, width, options);
}

datamunge_status datamunge_plot_segmentation_overlays(const datamunge_plot_SheetImage* images, size_t count,
    const datamunge_plot_ClassMask* truth, const datamunge_plot_ClassMask* prediction,
    const datamunge_plot_SegmentationOverlayOptions* options, datamunge_plot_Diagram** out) {
  if (!count || !images || !truth || !prediction)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmentation_overlays: one truth and prediction mask per image");
  if (!options || !options->n_classes || !options->class_names || !(options->high > options->low))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmentation_overlays: need class names and high > low");
  if (!out || (options->n_colors && !options->colors))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_segmentation_overlays: missing colors or output");
  datamunge_plot_Diagram* diagram;
  DATAMUNGE_TRY(datamunge_plot_Diagram_create(64,1300,&diagram));
  const datamunge_status status = draw_segmentation(diagram, images, count, truth, prediction, options);
  if (status == DATAMUNGE_OK) *out = diagram;
  else datamunge_plot_Diagram_free(diagram);
  return status;
}
