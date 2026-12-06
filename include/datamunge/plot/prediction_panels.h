/** @file prediction_panels.h
 *  @brief Native classifier probabilities, ranking, and top-k prediction diagrams.
 *  C++: datamunge/plot/prediction_panels.hpp.
 */
#ifndef DATAMUNGE_PLOT_PREDICTION_PANELS_H
#define DATAMUNGE_PLOT_PREDICTION_PANELS_H

#include <datamunge/plot/image_sheet.h>

DATAMUNGE_C_BEGIN

/** @brief Which examples to include and how to order them. */
typedef enum datamunge_plot_PredictionSelection {
  DATAMUNGE_PLOT_PREDICTION_FIRST = 0, /**< Input order. */
  DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED, /**< Wrong predictions, highest top-1 confidence first. */
  DATAMUNGE_PLOT_PREDICTION_LEAST_CONFIDENT /**< Lowest top-1 confidence first. */
} datamunge_plot_PredictionSelection;

/** @brief Labels, ranking, image scale, and grid settings for a top-k diagram. */
typedef struct datamunge_plot_TopKPanelOptions {
  const datamunge_text* class_names; /**< Borrowed labels, or NULL for numeric indices. */
  size_t n_classes; /**< Class label count, zero or the number of classes. */
  size_t k; /**< Number of classes per example, capped at the number of classes. */
  size_t count; /**< Maximum number of examples displayed. */
  size_t columns; /**< Positive number of example columns. */
  datamunge_plot_PredictionSelection selection; /**< Example selection and ordering. */
  datamunge_text title; /**< Optional title. */
  double low; /**< Pixel intensity displayed as black. */
  double high; /**< Pixel intensity displayed as white, greater than low. */
  size_t max_side; /**< Largest image side after pooling. */
} datamunge_plot_TopKPanelOptions;

/** @brief Applies a max-shifted softmax to each nonempty row of finite logits.
 *  @param logits Borrowed score rows, all with the same positive width.
 *  @param count Positive row count.
 *  @param out Array of count output views of the same widths, disjoint from the inputs.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. Earlier rows may be written on failure.
 *  @par Example
 *  @code{.c}
 *  const double logits[] = {0, 0};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(logits, 2);
 *  double probabilities[2];
 *  const datamunge_vec_f64 out = datamunge_vec_f64_of(probabilities, 2);
 *  datamunge_plot_class_probabilities(&row, 1, &out); // {0.5, 0.5}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_class_probabilities(const datamunge_cvec_f64* logits, size_t count,
    const datamunge_vec_f64* out);

/** @brief Finds the k highest-scoring classes, breaking ties by lower index.
 *  @param probabilities Borrowed class probabilities. NaNs follow numeric scores.
 *  @param k Maximum number of indices wanted.
 *  @param out Receives min(k, probabilities.size) indices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double probabilities[] = {.1, .6, .3};
 *  size_t best[2];
 *  datamunge_plot_top_k_classes(datamunge_cvec_f64_of(probabilities, 3), 2, best); // {1, 2}
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_top_k_classes(datamunge_cvec_f64 probabilities, size_t k, size_t* out);

/** @brief Selects the displayed examples using their top-1 confidence and true label.
 *  @param probabilities Borrowed rows with the same positive class count.
 *  @param rows Positive number of probability rows.
 *  @param labels Borrowed true class indices, one per row.
 *  @param n_labels Number of labels, equal to rows.
 *  @param count Maximum number of examples wanted.
 *  @param select Selection rule. Unknown values use input order.
 *  @param out Room for min(count, rows) row indices.
 *  @param selected Receives the number of indices written.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double p[] = {.1, .9};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(p, 2);
 *  const int truth = 0;
 *  size_t chosen, count;
 *  datamunge_plot_select_predictions(&row, 1, &truth, 1, 1,
 *      DATAMUNGE_PLOT_PREDICTION_MOST_CONFUSED, &chosen, &count); // row 0
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_select_predictions(const datamunge_cvec_f64* probabilities, size_t rows,
    const int* labels, size_t n_labels, size_t count, datamunge_plot_PredictionSelection select, size_t* out, size_t* selected);

/** @brief Draws selected images and ranked probabilities, with overall top-1 and top-k accuracy.
 *  @param images Borrowed image descriptors.
 *  @param n_images Number of images, equal to rows.
 *  @param probabilities Borrowed probability rows.
 *  @param rows Positive number of examples.
 *  @param labels Borrowed true class indices.
 *  @param n_labels Number of labels, equal to rows.
 *  @param options Diagram settings, or NULL for the C++ defaults.
 *  @param out Receives the diagram. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code{.c}
 *  const double pixel = .5, probabilities[] = {.25, .75};
 *  const datamunge_plot_SheetImage image = {1, 1, 1, &pixel, 1, {0}};
 *  const datamunge_cvec_f64 row = datamunge_cvec_f64_of(probabilities, 2);
 *  const int truth = 1;
 *  datamunge_plot_Diagram* diagram;
 *  if (datamunge_plot_top_k_predictions(&image, 1, &row, 1, &truth, 1, NULL, &diagram) == DATAMUNGE_OK)
 *    datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_plot_top_k_predictions(const datamunge_plot_SheetImage* images, size_t n_images,
    const datamunge_cvec_f64* probabilities, size_t rows, const int* labels, size_t n_labels,
    const datamunge_plot_TopKPanelOptions* options, datamunge_plot_Diagram** out);

DATAMUNGE_C_END
#endif
