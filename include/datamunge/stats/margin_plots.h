/** @file margin_plots.h
 *  @brief Native margin, classifier selection, neighbourhood and weight diagnostics.
 *
 *  C++: datamunge/stats/margin_plots.hpp adapts input containers and arranges panels.
 */
#ifndef DATAMUNGE_STATS_MARGIN_PLOTS_H
#define DATAMUNGE_STATS_MARGIN_PLOTS_H

#include <datamunge/stats/model_selection_plots.h>

DATAMUNGE_C_BEGIN

/** @brief Margin-plot points, axes and optional annotations. */
typedef struct datamunge_stats_MarginPlot {
  datamunge_cvec_f64 grid_x; /**< Contiguous horizontal grid coordinates. */
  datamunge_cvec_f64 grid_y; /**< Contiguous vertical grid coordinates. */
  const datamunge_cvec_f64* decision; /**< One decision row per vertical grid coordinate. */
  size_t decision_rows;      /**< Number of decision rows. */
  datamunge_cvec_f64 x;      /**< First coordinates of labeled observations. */
  datamunge_cvec_f64 y;      /**< Second coordinates of labeled observations. */
  datamunge_cvec_i32 sign;   /**< One -1 or +1 class sign per observation. */
  datamunge_cvec_u8 support; /**< Optional support flags. */
  datamunge_cvec_f64 point_f; /**< Optional fitted decision per observation. */
  datamunge_cvec_f64 extra_levels; /**< Additional contour levels. */
  datamunge_text negative_name; /**< Class legend entry for -1. */
  datamunge_text positive_name; /**< Class legend entry for +1. */
  datamunge_text x_label; /**< Horizontal axis label. */
  datamunge_text y_label; /**< Vertical axis label. */
  datamunge_text title;   /**< Figure title. */
} datamunge_stats_MarginPlot;

/** @brief Builds a binary margin plot with sign shading, contours and labeled points.
 *  @param plot Destination builder.
 *  @param input Borrowed grid, observations and axis labels.
 *  @return DATAMUNGE_OK, a plot or input validation error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_margin(&builder, &margin);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_margin(datamunge_plot_PlotBuilder* plot,
                                                            const datamunge_stats_MarginPlot* input);

/** @brief Fits and evaluates one cost, gamma and fold combination.
 *  @param user Callback context.
 *  @param cost Cost candidate.
 *  @param gamma Gamma candidate.
 *  @param fold Zero-based fold index.
 *  @param train Sorted training row indices, borrowed during the call.
 *  @param test Sorted held-out row indices, borrowed during the call.
 *  @param error Receives the fraction misclassified on the held-out rows.
 *  @param support Receives the number of unique training support rows.
 *  @return DATAMUNGE_OK or a failure to propagate.
 */
typedef datamunge_status (*datamunge_stats_SVMGridFit)(void* user, double cost, double gamma, size_t fold,
    datamunge_cvec_sz train, datamunge_cvec_sz test, double* error, size_t* support);

/** @brief Grid axes and caller-owned outputs, all matrices indexed [gamma][cost]. */
typedef struct datamunge_stats_SVMGrid {
  datamunge_cvec_f64 costs;  /**< Positive candidate costs. */
  datamunge_cvec_f64 gammas; /**< Positive candidate gammas. */
  datamunge_mat_f64 accuracy;    /**< Mean held-out accuracy. */
  datamunge_mat_f64 accuracy_se; /**< Standard error across folds. */
  datamunge_mat_f64 support;     /**< Mean support-vector count. */
  size_t best_gamma;       /**< Selected gamma row. */
  size_t best_cost;        /**< Selected cost column. */
} datamunge_stats_SVMGrid;

/** @brief Evaluates an SVM grid with a deterministic partition and a guarded fitting callback.
 *  @param rows Number of observations before fold-specific preprocessing.
 *  @param folds Number of folds in [2, rows].
 *  @param seed Fold seed.
 *  @param fit Callback called once per candidate and fold.
 *  @param user Callback context.
 *  @param grid Grid and allocated result buffers. Ties favor fewer support vectors, then first cell.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, or a callback error.
 *  @par Example
 *  @code
 *  datamunge_stats_svm_grid_search(150, 3, 1, fit_score, context, &grid);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_svm_grid_search(size_t rows, size_t folds, uint64_t seed,
    datamunge_stats_SVMGridFit fit, void* user, datamunge_stats_SVMGrid* grid);

/** @brief Borrows a grid and its selected cell for figure construction. */
typedef struct datamunge_stats_SVMGridView {
  datamunge_cvec_f64 costs;  /**< Contiguous cost centers. */
  datamunge_cvec_f64 gammas; /**< Contiguous gamma centers. */
  const datamunge_cvec_f64* accuracy; /**< Accuracy rows. */
  size_t accuracy_rows;              /**< Number of accuracy rows. */
  const datamunge_cvec_f64* support;  /**< Support-count rows. */
  size_t support_rows;               /**< Number of support-count rows. */
  size_t best_gamma;                 /**< Selected gamma row. */
  size_t best_cost;                  /**< Selected cost column. */
} datamunge_stats_SVMGridView;

/** @brief Builds the two SVM selection panels.
 *  @param accuracy Accuracy panel builder.
 *  @param support Support-vector count panel builder.
 *  @param grid Borrowed search results.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_svm_grid(&accuracy_builder, &support_builder, &results);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_svm_grid(datamunge_plot_PlotBuilder* accuracy,
    datamunge_plot_PlotBuilder* support, const datamunge_stats_SVMGridView* grid);

/** @brief Draws a kernel matrix grouped by first appearance of each class.
 *  @param plot Destination builder.
 *  @param kernel Square kernel matrix.
 *  @param labels One row label per observation.
 *  @param label_count Number of row labels.
 *  @param title Figure title.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_kernel_matrix(&builder, kernel, labels, label_count, datamunge_text_of("Kernel matrix"));
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_kernel_matrix(datamunge_plot_PlotBuilder* plot,
    datamunge_cmat_f64 kernel, const datamunge_text* labels, size_t label_count, datamunge_text title);

/** @brief Training points, distances and scale for the neighbourhood panels. */
typedef struct datamunge_stats_NeighborPlot {
  datamunge_cvec_f64 x;    /**< Training x coordinates. */
  datamunge_cvec_f64 y;    /**< Training y coordinates. */
  const datamunge_text* labels; /**< Training class labels. */
  size_t label_count;     /**< Length of labels. */
  double query_x;         /**< Horizontal query coordinate. */
  double query_y;         /**< Vertical query coordinate. */
  datamunge_cvec_sz neighbors; /**< Neighbor row indices. */
  datamunge_cvec_f64 distances; /**< Distance per neighbor. */
  double x_scale;         /**< Raw units per distance unit on x. */
  double y_scale;         /**< Raw units per distance unit on y. */
  double zoom;            /**< Zero shows all points, otherwise at least one. */
  bool weighted;          /**< Use inverse-distance weighting with exact matches taking priority. */
  datamunge_text x_label; /**< Horizontal axis label. */
  datamunge_text y_label; /**< Vertical axis label. */
  datamunge_text title;   /**< Optional training-point title. */
} datamunge_stats_NeighborPlot;

/** @brief Plots the local neighbourhood and the vote by class.
 *  @param points Training-point panel builder.
 *  @param votes Vote panel builder.
 *  @param input Borrowed prediction inputs.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_neighbors(&point_builder, &vote_builder, &neighbors);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_neighbors(datamunge_plot_PlotBuilder* points,
    datamunge_plot_PlotBuilder* votes, const datamunge_stats_NeighborPlot* input);

/** @brief Validates a k-NN candidate vector before resolving a formula.
 *  @param ks Positive integer candidate neighbor counts representable as size_t.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  See datamunge_stats_knn_validation_curve().
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_knn_values_check(datamunge_cvec_f64 ks);

/** @brief Runs the k-NN validation curve using the model selection fold engine.
 *  @param rows Number of observations.
 *  @param ks Contiguous candidate neighbor counts.
 *  @param folds Number of cross-validation folds.
 *  @param seed Fold seed.
 *  @param fit Callback writing training and held-out error for the current k.
 *  @param user Callback context.
 *  @param out Receives an owned curve, released with datamunge_stats_ValidationCurve_free().
 *  @return DATAMUNGE_OK, an input or callback error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_knn_validation_curve(150, ks, 5, 1, fit_score, context, &curve);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_knn_validation_curve(size_t rows, datamunge_cvec_f64 ks, size_t folds,
    uint64_t seed, datamunge_stats_ParamFitScore fit, void* user, datamunge_stats_ValidationCurve* out);

/** @brief A labeled linear boundary in two dimensions, w1 x + w2 y + bias = 0. */
typedef struct datamunge_stats_LinearBoundary {
  datamunge_text name; /**< Boundary label. */
  double w1;          /**< Horizontal weight. */
  double w2;          /**< Vertical weight. */
  double bias;        /**< Offset. */
} datamunge_stats_LinearBoundary;

/** @brief Draws linear boundaries, projected normals and training error counts.
 *  @param plot Destination builder.
 *  @param x Horizontal data coordinates.
 *  @param y Vertical data coordinates.
 *  @param labels Binary data signs (-1 or +1).
 *  @param rules Array of boundaries.
 *  @param count Number of boundaries.
 *  @param names Texts in order x-axis, y-axis, negative class, positive class.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_linear_boundary(&builder, x, y, signs, rules, 1, names);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_linear_boundary(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_i32 labels, const datamunge_stats_LinearBoundary* rules,
    size_t count, const datamunge_text names[4]);

/** @brief A named linear model's coefficient vector. */
typedef struct datamunge_stats_LinearWeights {
  datamunge_text name;       /**< Model label. */
  datamunge_cvec_f64 values; /**< One weight per predictor. */
} datamunge_stats_LinearWeights;

/** @brief Draws raw or normalized linear weights and directional agreement.
 *  @param plot Destination builder.
 *  @param names Predictor names.
 *  @param predictors Number of predictors.
 *  @param models Named coefficient vectors.
 *  @param count Number of models (1 to 6).
 *  @param normalize Whether to divide each vector by its Euclidean norm.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_linear_weights(&builder, predictors, 2, models, 1, true);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_linear_weights(datamunge_plot_PlotBuilder* plot,
    const datamunge_text* names, size_t predictors, const datamunge_stats_LinearWeights* models, size_t count, bool normalize);

/** @brief Online learner trace and thinning options. */
typedef struct datamunge_stats_OnlineLearningPlot {
  datamunge_cvec_u8 mistakes; /**< One update flag per example. */
  const datamunge_cvec_f64* weights; /**< Weight vector after each example. */
  size_t weight_rows;        /**< Number of rows. */
  const datamunge_text* names; /**< Optional parameter labels. */
  size_t name_count;         /**< Number of provided names, or zero for generated names. */
  size_t examples_per_epoch; /**< Optional epoch size for the subtitle. */
  size_t max_points;         /**< Approximate drawing budget, zero for every row. */
} datamunge_stats_OnlineLearningPlot;

/** @brief Draws cumulative mistakes, weights and directional agreement over training.
 *  @param mistake Mistakes panel builder.
 *  @param weights Weight-history panel builder.
 *  @param direction Direction panel builder.
 *  @param input Borrowed trace and labels.
 *  @return DATAMUNGE_OK, an input or plot error, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  datamunge_stats_plot_online_learning(&mistake_builder, &weight_builder, &direction_builder, &trace);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_online_learning(datamunge_plot_PlotBuilder* mistake,
    datamunge_plot_PlotBuilder* weights, datamunge_plot_PlotBuilder* direction, const datamunge_stats_OnlineLearningPlot* input);

DATAMUNGE_C_END
#endif
