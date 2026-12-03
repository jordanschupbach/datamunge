/** @file adaptive_pspline.h
 *  @brief Continuous hierarchical (HB/THB) P-splines on a dyadic cell tree: fixed-tree fits,
 *         greedy local-MSE growth, joint lambda tuning, prediction, derivatives and the mesh plot.
 *
 *  Fits are library-allocated records released with datamunge_fda_AdaptiveSplineFit_clear().
 *  Prediction and derivatives take the fit's basis and coefficients as borrowed arrays.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument: "adaptive spline: invalid controls or
 *  finest basis exceeds 1024", "adaptive spline: paired nonempty data required", "adaptive spline:
 *  nonfinite or out-of-domain training data", "adaptive spline: invalid leaf split sequence",
 *  "adaptive spline: invalid joint search controls", "adaptive spline: invalid lambda seed", ...);
 *  DATAMUNGE_RUNTIME_ERROR (std::runtime_error: "adaptive spline: normal equations not positive
 *  definite", "adaptive spline: nonfinite fit", "adaptive spline: no identified root/tuning fit");
 *  DATAMUNGE_NO_MEMORY. The message is in datamunge_last_error().
 *
 *  C++: datamunge/fda/adaptive_pspline.hpp (AdaptiveSplineOptions, JointAdaptiveSplineOptions,
 *  AdaptiveSplineTuning, AdaptiveSplineCell, AdaptiveSplineCandidate, AdaptiveSplineStep,
 *  AdaptiveSplineFit, fit_hierarchical_pspline(), fit_adaptive_pspline(),
 *  fit_joint_adaptive_pspline()) wraps this API.
 */
#ifndef DATAMUNGE_FDA_ADAPTIVE_PSPLINE_H
#define DATAMUNGE_FDA_ADAPTIVE_PSPLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/fda/bspline.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Search controls (C++ AdaptiveSplineOptions, layout-identical). */
typedef struct datamunge_fda_AdaptiveSplineOptions {
  int degree;                 /**< Polynomial degree, 1..5 (default 3). */
  int root_basis;             /**< Root coefficient count, greater than degree (default 7). */
  int max_depth;              /**< Maximum binary cell depth, 0..9 (default 4). */
  int max_splits;             /**< Maximum accepted splits, 0..63 (default 8). */
  int min_child_observations; /**< Minimum training rows in each proposed child (default 12). */
  double lambda;              /**< Nonnegative penalty multiplier (default 0). */
  double lower;               /**< Finite domain minimum (default 0). */
  double upper;               /**< Finite domain maximum (default 1). */
  bool truncated;             /**< THB (true) or classical HB (false) coordinates. */
} datamunge_fda_AdaptiveSplineOptions;

/** @brief The C++ defaults of AdaptiveSplineOptions. */
DATAMUNGE_C_API datamunge_fda_AdaptiveSplineOptions datamunge_fda_AdaptiveSplineOptions_default(void);

/** @brief Joint growth and lambda tuning controls (C++ JointAdaptiveSplineOptions); borrowed. */
typedef struct datamunge_fda_JointAdaptiveSplineOptions {
  datamunge_fda_AdaptiveSplineOptions spline; /**< Domain/tree bounds; its lambda is ignored. */
  const double* lambdas;                      /**< Seed multipliers (1..64 finite nonnegative values). */
  size_t n_lambdas;                           /**< Number of seeds. */
  int lambda_refinements;                     /**< 0..8 rounds of midpoint probes. */
  bool curvature_priority;                    /**< Rank splits by width^4 * mean(f''^2). */
} datamunge_fda_JointAdaptiveSplineOptions;

/** @brief One lambda trial (C++ AdaptiveSplineTuning, layout-identical). */
typedef struct datamunge_fda_AdaptiveSplineTuning {
  int splits;            /**< Splits of the evaluated tree. */
  double lambda;         /**< Trial multiplier. */
  double validation_mse; /**< Held-out MSE; infinity on failure. */
  bool fitted;           /**< Whether fitting and scoring succeeded. */
  bool selected;         /**< Whether this multiplier won for its tree. */
} datamunge_fda_AdaptiveSplineTuning;

/** @brief One cell of the binary tree (C++ AdaptiveSplineCell, layout-identical). */
typedef struct datamunge_fda_AdaptiveSplineCell {
  int id;       /**< Cell id, root 0. */
  int parent;   /**< Parent id, -1 for the root. */
  int depth;    /**< Bisections from the root. */
  double lower; /**< Closed lower endpoint. */
  double upper; /**< Upper endpoint. */
  bool split;   /**< Whether both children exist. */
} datamunge_fda_AdaptiveSplineCell;

/** @brief One counterfactual split (C++ AdaptiveSplineCandidate, layout-identical). */
typedef struct datamunge_fda_AdaptiveSplineCandidate {
  int step;                      /**< One-based greedy iteration. */
  int cell;                      /**< Leaf considered for bisection. */
  int observations;              /**< Training rows in the parent interval. */
  double mse_before;             /**< Parent-local MSE before the split. */
  double mse_after;              /**< Parent-local MSE after refitting. */
  double gain;                   /**< mse_before - mse_after. */
  bool fitted;                   /**< Whether the proposal was solved. */
  bool selected;                 /**< Whether this split won. */
  double lambda;                 /**< Multiplier of the comparison. */
  double mean_curvature_squared; /**< Parent mean(f''^2) in joint searches. */
  double priority;               /**< Ranking score. */
} datamunge_fda_AdaptiveSplineCandidate;

/** @brief One accepted path prefix (C++ AdaptiveSplineStep, layout-identical). */
typedef struct datamunge_fda_AdaptiveSplineStep {
  int splits;            /**< Accepted splits. */
  int parameters;        /**< Active basis dimension. */
  double training_mse;   /**< Training MSE. */
  double validation_mse; /**< Validation MSE (NaN without validation). */
  double roughness;      /**< Scaled difference penalty. */
  double objective;      /**< training_mse + lambda * roughness. */
  int refined_cell;      /**< Last split cell, or -1. */
  double lambda;         /**< Multiplier on this prefix. */
} datamunge_fda_AdaptiveSplineStep;

/** @brief A fit (C++ AdaptiveSplineFit); arrays are library-allocated. */
typedef struct datamunge_fda_AdaptiveSplineFit {
  size_t degree;                                     /**< Finest basis degree. */
  double* knots;                                     /**< Finest basis knots. */
  size_t knot_count;                                 /**< Number of knots. */
  size_t basis_size;                                 /**< Finest basis size. */
  double* coefficients;                              /**< Finest-grid coefficients. */
  size_t n_coefficients;                             /**< Number of coefficients. */
  datamunge_fda_AdaptiveSplineOptions options;       /**< Options used. */
  int* splits;                                       /**< Sequential split ids. */
  size_t n_splits;                                   /**< Number of splits. */
  datamunge_fda_AdaptiveSplineCell* cells;           /**< Selected tree. */
  size_t n_cells;                                    /**< Number of cells. */
  datamunge_fda_AdaptiveSplineStep* path;            /**< Fitted path prefixes. */
  size_t n_path;                                     /**< Number of path steps. */
  datamunge_fda_AdaptiveSplineCandidate* candidates; /**< Every eligible counterfactual. */
  size_t n_candidates;                               /**< Number of candidates. */
  datamunge_fda_AdaptiveSplineTuning* tuning;        /**< Joint-search lambda audit. */
  size_t n_tuning;                                   /**< Number of tuning records. */
  int fit_evaluations;                               /**< Attempted fixed-space solves. */
  int parameters;                                    /**< Selected space dimension. */
  int failed_candidates;                             /**< Unsolved proposals/tuning fits. */
  double training_mse;                               /**< Training MSE. */
  double validation_mse;                             /**< Validation MSE (NaN for a fixed tree). */
  double roughness;                                  /**< Scaled difference penalty. */
} datamunge_fda_AdaptiveSplineFit;

/** @brief Releases the arrays of a fit and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_fda_AdaptiveSplineFit_clear(datamunge_fda_AdaptiveSplineFit* fit);

/** @brief Fits one fixed hierarchical space (C++ fit_hierarchical_pspline()).
 *  @param x,y Paired training data (@p nx and @p ny values).
 *  @param options Controls.  @param split_cells Sequential leaf ids to bisect.  @param n_splits Their number.
 *  @param out Receives the fit (empty on failure).
 *  @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_hierarchical_pspline(const double* x, size_t nx, const double* y,
                                                                       size_t ny,
                                                                       const datamunge_fda_AdaptiveSplineOptions* options,
                                                                       const int* split_cells, size_t n_splits,
                                                                       datamunge_fda_AdaptiveSplineFit* out);

/** @brief Greedy fixed-lambda growth scored on validation data (C++ fit_adaptive_pspline()).
 *  @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_adaptive_pspline(const double* x, size_t nx, const double* y,
                                                                   size_t ny, const double* validation_x, size_t nvx,
                                                                   const double* validation_y, size_t nvy,
                                                                   const datamunge_fda_AdaptiveSplineOptions* options,
                                                                   datamunge_fda_AdaptiveSplineFit* out);

/** @brief Alternating validation lambda tuning and growth (C++ fit_joint_adaptive_pspline()).
 *  @return See the file comment. */
DATAMUNGE_C_API datamunge_status datamunge_fda_fit_joint_adaptive_pspline(
    const double* x, size_t nx, const double* y, size_t ny, const double* validation_x, size_t nvx,
    const double* validation_y, size_t nvy, const datamunge_fda_JointAdaptiveSplineOptions* options,
    datamunge_fda_AdaptiveSplineFit* out);

/** @brief Evaluates coefficients in a basis at clamped coordinates (C++ AdaptiveSplineFit::predict()).
 *  @param basis The basis.  @param coefficients Coefficients.  @param n_coefficients Their number.
 *  @param x Coordinates.  @param n Their number.  @param out Caller buffer of n values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("adaptive spline: coefficient size mismatch",
 *          "adaptive spline: nonfinite prediction coordinate") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_adaptive_spline_predict(const datamunge_fda_BSplineBasisView* basis,
                                                                      const double* coefficients,
                                                                      size_t n_coefficients, const double* x,
                                                                      size_t n, double* out);

/** @brief Exact derivative of order @p order at clamped coordinates (C++ AdaptiveSplineFit::derivative()).
 *  @param out Caller buffer of n values.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("adaptive spline: invalid derivative order or
 *          coefficients", "adaptive spline: nonfinite coordinate", a basis error) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_adaptive_spline_derivative(const datamunge_fda_BSplineBasisView* basis,
                                                                         const double* coefficients,
                                                                         size_t n_coefficients, const double* x,
                                                                         size_t n, int order, double* out);

/** @brief Draws the cell tree as interval segments by depth (the plot of
 *         C++ AdaptiveSplineFit::save_mesh_svg(), 1000 x 330 px).
 *  @param p Builder (normally an empty plot).  @param cells Cells.  @param n Number of cells.
 *  @param lower,upper Horizontal limits.  @param title Plot title.
 *  @return DATAMUNGE_OK, a plot verb or limit error, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_fda_adaptive_spline_mesh_plot(datamunge_plot_PlotBuilder* p,
                                                                        const datamunge_fda_AdaptiveSplineCell* cells,
                                                                        size_t n, double lower, double upper,
                                                                        datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FDA_ADAPTIVE_PSPLINE_H */
