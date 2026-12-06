/** @file gam.h
 *  @brief Penalized additive model fitting over a prepared design.
 *  C++: datamunge/stats/gam.hpp wraps the native solver.
 */
#ifndef DATAMUNGE_STATS_GAM_H
#define DATAMUNGE_STATS_GAM_H

#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/glm_family.h>

DATAMUNGE_C_BEGIN

/** @brief Centered univariate design specification.
 *  @par Example
 *  @code
 *  const datamunge_stats_GAMSmooth linear = {0, 0};
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
typedef struct datamunge_stats_GAMSmooth {
  size_t basis_size; /**< Zero for linear or the full cubic basis size (at least four). */
  double lambda;     /**< Finite nonnegative smoothing penalty, ignored for a linear term. */
} datamunge_stats_GAMSmooth;

/** @brief One predictor and its cubic basis within a tensor interaction.
 *  @par Example
 *  @code
 *  const datamunge_stats_GAMTensorMargin axis = {0, 5, 2};
 *  @endcode
 *  @see datamunge_stats_GAMTensorSmooth */
typedef struct datamunge_stats_GAMTensorMargin {
  size_t predictor;  /**< Zero-based predictor column. */
  size_t basis_size; /**< Full cubic basis size, at least four. */
  double lambda;     /**< Finite nonnegative smoothing penalty. */
} datamunge_stats_GAMTensorMargin;

/** @brief A borrowed ordered list of two or more distinct tensor margins.
 *  @par Example
 *  @code
 *  const datamunge_stats_GAMTensorMargin axes[] = {{0, 4, 1}, {1, 4, 1}};
 *  const datamunge_stats_GAMTensorSmooth tensor = {axes, 2};
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
typedef struct datamunge_stats_GAMTensorSmooth {
  const datamunge_stats_GAMTensorMargin* margins; /**< Margin specifications in tensor axis order. */
  size_t count;                                  /**< Number of margins. */
} datamunge_stats_GAMTensorSmooth;

/** @brief Training data for evaluating a centered GAM term.
 *  @par Example
 *  Access the training domain through the prepared design's terms.
 *  @see datamunge_stats_GAMDesign */
typedef struct datamunge_stats_GAMTerm {
  double* knots;     /**< Open uniform cubic knots or NULL for a linear term. */
  size_t knot_count; /**< Number of knots. */
  double* centers;   /**< Training averages of the retained columns. */
  size_t width;      /**< Number of retained columns. */
  double lower;      /**< Minimum training coordinate. */
  double upper;      /**< Maximum training coordinate. */
  size_t offset;     /**< Initial coefficient slot, unused for nested margins. */
} datamunge_stats_GAMTerm;

/** @brief Marginal bases and product centers for a fitted tensor design.
 *  @par Example
 *  Access the tensor metadata through the prepared design's tensors.
 *  @see datamunge_stats_GAMDesign */
typedef struct datamunge_stats_GAMTensorTerm {
  datamunge_stats_GAMTerm* margins; /**< Centered cubic bases in axis order. */
  size_t* predictors;              /**< Predictor column for each margin. */
  size_t* strides;                 /**< Tensor column strides, last margin varying fastest. */
  double* centers;                 /**< Training averages of the products of centered margins. */
  size_t count;                    /**< Number of margins. */
  size_t width;                    /**< Number of tensor columns. */
  size_t offset;                   /**< Initial coefficient slot. */
} datamunge_stats_GAMTensorTerm;

/** @brief Owns the numeric design, quadratic penalty and centered term metadata.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMDesign design = {0};
 *  datamunge_stats_GAMDesign_clear(&design);
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
typedef struct datamunge_stats_GAMDesign {
  double* matrix;                      /**< Row-major observations by columns, starting with the intercept. */
  double* penalty;                     /**< Row-major columns by columns. */
  datamunge_stats_GAMTerm* terms;       /**< Univariate terms in predictor order. */
  datamunge_stats_GAMTensorTerm* tensors; /**< Interactions in specification order. */
  size_t observations;                 /**< Number of training rows. */
  size_t columns;                      /**< Total columns, including any group indicator columns. */
  size_t term_count;                   /**< Number of univariate terms. */
  size_t tensor_count;                 /**< Number of interactions. */
} datamunge_stats_GAMDesign;

/** @brief Frees the design buffers and resets all fields.
 *  @param design An owned or zero-initialized design, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMDesign design = {0};
 *  datamunge_stats_GAMDesign_clear(&design);
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
DATAMUNGE_C_API void datamunge_stats_GAMDesign_clear(datamunge_stats_GAMDesign* design);

/** @brief Builds an intercept, centered terms, and optional group indicators and penalties.
 *  @param predictors Array of @p count nonempty, equally sized predictor views.
 *  @param count Number of predictors, at least one.
 *  @param smooths One specification per predictor, or NULL for cubic bases of size eight with penalty one.
 *  @param tensors Tensor specifications, or NULL if @p tensor_count is zero.
 *  @param tensor_count Number of tensor interactions.
 *  @param groups Empty for an ordinary GAM, otherwise one zero-based indicator index per row.
 *  @param group_count Number of available indicator columns, starting at the end of the fixed effects.
 *  @param group_penalty Positive finite diagonal penalty for every group, ignored if there are no groups.
 *  @param out Empty destination for the owned result. Reset on failure.
 *  @return DATAMUNGE_OK or a status describing invalid input or allocation failure.
 *  @par Example
 *  @code
 *  const double x[] = {0, 1, 2};
 *  const datamunge_cvec_f64 col = datamunge_cvec_f64_of(x, 3);
 *  const datamunge_stats_GAMSmooth linear = {0, 0};
 *  datamunge_stats_GAMDesign design = {0};
 *  datamunge_stats_gam_prepare_design(&col, 1, &linear, NULL, 0,
 *      datamunge_cvec_sz_of(NULL, 0), 0, 0, &design);
 *  datamunge_stats_GAMDesign_clear(&design);
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_prepare_design(const datamunge_cvec_f64* predictors,
    size_t count, const datamunge_stats_GAMSmooth* smooths, const datamunge_stats_GAMTensorSmooth* tensors,
    size_t tensor_count, datamunge_cvec_sz groups, size_t group_count, double group_penalty,
    datamunge_stats_GAMDesign* out);

/** @brief Owns the fitted means, coefficients, and uncertainty from penalized IRLS.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMFit fit = {0};
 *  datamunge_stats_GAMFit_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
typedef struct datamunge_stats_GAMFit {
  size_t observations;  /**< Number of fitted rows. */
  size_t columns;       /**< Number of coefficients. */
  double* coefficients; /**< Coefficients in design order. */
  double* edf;          /**< Per-coefficient effective degrees of freedom. */
  double* eta;          /**< Fitted link-scale predictors. */
  double* fitted;       /**< Fitted response-scale means. */
  double* covariance;   /**< Row-major Bayesian covariance of coefficients. */
  double deviance;      /**< Unpenalized residual deviance. */
  double dispersion;    /**< Fixed or estimated dispersion. */
  size_t iterations;    /**< Accepted updates. */
  int converged;        /**< Whether the relative coefficient criterion was met. */
} datamunge_stats_GAMFit;

/** @brief Releases an owned fit and clears its fields.
 *  @param fit Owned or zero-initialized output, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMFit fit = {0};
 *  datamunge_stats_GAMFit_clear(&fit);
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
DATAMUNGE_C_API void datamunge_stats_GAMFit_clear(datamunge_stats_GAMFit* fit);

/** @brief Validates responses and computes the link-scale intercept of their mean.
 *  @param response Nonempty sample of outcomes in the family domain.
 *  @param family Integer GLM family code.
 *  @param out Receives the finite intercept.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid outcomes or family.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2, 3};
 *  double eta;
 *  datamunge_stats_gam_initial_intercept(datamunge_cvec_f64_of(y, 3), DATAMUNGE_STATS_GLM_GAUSSIAN, &eta);
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_initial_intercept(datamunge_cvec_f64 response,
    int family, double* out);

/** @brief Fits a fixed-penalty additive model using damped IRLS and Bayesian covariance.
 *  Uses an equilibrated long-double Cholesky solve. The first design column is the
 *  intercept, and the initial coefficient is the link of the response mean.
 *  @param design Nonempty numeric design with an intercept in column zero.
 *  @param penalty Finite symmetric coefficient penalty, with the same number of rows and columns as coefficients.
 *  @param response One outcome per design row.
 *  @param family Integer GLM family code. Binomial uses the logit link.
 *  @param max_iter Maximum accepted IRLS updates, at least one.
 *  @param tolerance Positive finite relative coefficient tolerance.
 *  @param out Empty destination for the owned fit. It is zeroed on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid controls or responses,
 *  DATAMUNGE_NO_MEMORY, or DATAMUNGE_RUNTIME_ERROR for a failed solve or update.
 *  @par Example
 *  @code
 *  const double x[] = {1, -1, 1, 0, 1, 1}, y[] = {1, 2, 3}, penalty[] = {0, 0, 0, 0};
 *  datamunge_stats_GAMFit fit = {0};
 *  datamunge_stats_gam_fit_design(datamunge_cmat_f64_of(x, 3, 2), datamunge_cmat_f64_of(penalty, 2, 2),
 *      datamunge_cvec_f64_of(y, 3), DATAMUNGE_STATS_GLM_GAUSSIAN, 25, 1e-8, &fit);
 *  datamunge_stats_GAMFit_clear(&fit);
 *  @endcode
 *  @par References
 *  - S. N. Wood (2017), Generalized Additive Models: An Introduction with R, second edition, section 6.10.
 *  @see datamunge_stats_GAMFit_clear */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_fit_design(datamunge_cmat_f64 design,
    datamunge_cmat_f64 penalty, datamunge_cvec_f64 response, int family,
    size_t max_iter, double tolerance, datamunge_stats_GAMFit* out);

/** @brief Computes working and signed deviance residuals for fitted means.
 *  @param family Integer GLM family code.
 *  @param response Observed outcomes in the family domain.
 *  @param fitted Response-scale means in the family domain, in observation order.
 *  @param working Optional output for working residuals, one per observation.
 *  @param deviance Optional output for signed square roots of unit deviance, one per observation.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid family or view dimensions.
 *  @par Example
 *  @code
 *  const double y[] = {1, 2}, mu[] = {1.5, 1.5};
 *  double result[2];
 *  datamunge_vec_f64 residuals = datamunge_vec_f64_of(result, 2);
 *  datamunge_stats_gam_residuals(DATAMUNGE_STATS_GLM_GAUSSIAN,
 *      datamunge_cvec_f64_of(y, 2), datamunge_cvec_f64_of(mu, 2), NULL, &residuals);
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_residuals(int family, datamunge_cvec_f64 response,
    datamunge_cvec_f64 fitted, datamunge_vec_f64* working, datamunge_vec_f64* deviance);

/** @brief Owns a label index and a sorted array of borrowed label bytes.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMGroups groups = {0};
 *  datamunge_stats_GAMGroups_clear(&groups);
 *  @endcode
 *  @see datamunge_stats_gam_encode_groups */
typedef struct datamunge_stats_GAMGroups {
  datamunge_text* levels; /**< Distinct labels sorted by byte value. */
  size_t* ids;           /**< One index into levels per input label. */
  size_t count;         /**< Number of distinct labels. */
} datamunge_stats_GAMGroups;

/** @brief Releases group indexing arrays.
 *  @param groups An owned or zero-initialized group index, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_GAMGroups groups = {0};
 *  datamunge_stats_GAMGroups_clear(&groups);
 *  @endcode
 *  @see datamunge_stats_gam_encode_groups */
DATAMUNGE_C_API void datamunge_stats_GAMGroups_clear(datamunge_stats_GAMGroups* groups);

/** @brief Maps training labels to sorted indicator indices.
 *  @param labels Borrowed label views. The bytes outlive the resulting index.
 *  @param count Number of labels. Zero gives an empty index.
 *  @param out Empty destination for the owned index, zeroed on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for empty labels or fewer than two distinct nonempty levels,
 *  or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  @code
 *  const datamunge_text labels[] = {datamunge_text_of("B"), datamunge_text_of("A")};
 *  datamunge_stats_GAMGroups groups = {0};
 *  datamunge_stats_gam_encode_groups(labels, 2, &groups);
 *  datamunge_stats_GAMGroups_clear(&groups);
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_encode_groups(const datamunge_text* labels,
    size_t count, datamunge_stats_GAMGroups* out);

/** @brief Validates mixed-model controls and computes the diagonal group penalty.
 *  @param label_count Number of supplied group labels.
 *  @param observations Number of outcomes.
 *  @param family Integer GLM family code.
 *  @param sd Group standard deviation on the link scale.
 *  @param dispersion Positive dispersion, one for binomial or Poisson.
 *  @param out Receives the finite positive precision.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for invalid controls.
 *  @par Example
 *  @code
 *  double precision;
 *  datamunge_stats_gam_group_penalty(10, 10, DATAMUNGE_STATS_GLM_GAUSSIAN, .5, 1, &precision);
 *  @endcode
 *  @see datamunge_stats_gam_prepare_design */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_group_penalty(size_t label_count, size_t observations,
    int family, double sd, double dispersion, double* out);

/** @brief Evaluates a single centered smooth at new coordinates.
 *  @param design Prepared training metadata.
 *  @param term Zero-based predictor index.
 *  @param coefficients Coefficients in training design order.
 *  @param x New coordinates.
 *  @param out Link-scale contributions, one per coordinate.
 *  @return DATAMUNGE_OK or a status describing invalid input, overflow, or allocation failure.
 *  @par Example
 *  Use the trained design and coefficients from datamunge_stats_gam_fit_design().
 *  @see datamunge_stats_gam_predict */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_smooth(const datamunge_stats_GAMDesign* design, size_t term,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 x, datamunge_vec_f64 out);

/** @brief Evaluates posterior standard errors for a centered smooth.
 *  @param design Prepared training metadata.
 *  @param term Zero-based predictor index.
 *  @param covariance Full coefficient covariance in training design order.
 *  @param x New coordinates.
 *  @param out Standard errors, one per coordinate.
 *  @return DATAMUNGE_OK or a status describing invalid input or allocation failure.
 *  @par Example
 *  Pass the covariance returned by datamunge_stats_gam_fit_design().
 *  @see datamunge_stats_gam_smooth */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_smooth_se(const datamunge_stats_GAMDesign* design, size_t term,
    datamunge_cmat_f64 covariance, datamunge_cvec_f64 x, datamunge_vec_f64 out);

/** @brief Evaluates one centered tensor interaction at new coordinates.
 *  @param design Prepared training metadata.
 *  @param tensor Zero-based tensor index.
 *  @param coefficients Coefficients in training design order.
 *  @param coordinates Query columns in tensor margin order.
 *  @param count Number of coordinate columns.
 *  @param out Link-scale contribution per query row.
 *  @return DATAMUNGE_OK or a status describing invalid input, overflow, or allocation failure.
 *  @par Example
 *  Supply one query vector per margin in the same order as in the tensor specification.
 *  @see datamunge_stats_gam_smooth */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_tensor_smooth(const datamunge_stats_GAMDesign* design,
    size_t tensor, datamunge_cvec_f64 coefficients, const datamunge_cvec_f64* coordinates, size_t count,
    datamunge_vec_f64 out);

/** @brief Predicts response-scale means, including group modes for known labels.
 *  @param design Prepared training metadata.
 *  @param family Integer GLM family code.
 *  @param coefficients Coefficients in training design order.
 *  @param predictors Query columns in training predictor order.
 *  @param count Number of predictor columns.
 *  @param labels Optional group labels, one per query row. Unknown labels use zero group effect.
 *  @param label_count Number of group labels, zero to predict with zero group effects.
 *  @param levels Sorted distinct training labels in coefficient order, used when labels are supplied.
 *  @param level_count Number of supplied training labels.
 *  @param out Response-scale mean per query row.
 *  @return DATAMUNGE_OK or a status describing invalid input, overflow, or allocation failure.
 *  @par Example
 *  Use the prepared design and coefficients from datamunge_stats_gam_fit_design().
 *  @see datamunge_stats_gam_tensor_smooth */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_predict(const datamunge_stats_GAMDesign* design, int family,
    datamunge_cvec_f64 coefficients, const datamunge_cvec_f64* predictors, size_t count,
    const datamunge_text* labels, size_t label_count, const datamunge_text* levels, size_t level_count,
    datamunge_vec_f64 out);

/** @brief Sums effective degrees of freedom in coefficient order.
 *  @param edf All coefficient EDF values or a term's slice.
 *  @return Sum of the input, or zero for an empty view.
 *  @par Example
 *  @code
 *  const double edf[] = {1, .5};
 *  double total = datamunge_stats_gam_edf(datamunge_cvec_f64_of(edf, 2));
 *  @endcode
 *  @see datamunge_stats_gam_fit_design */
DATAMUNGE_C_API double datamunge_stats_gam_edf(datamunge_cvec_f64 edf);

/** @brief Adds a smooth curve and horizontal zero line across the training domain.
 *  @param plot Destination plot builder, normally empty.
 *  @param design Prepared training metadata.
 *  @param term Zero-based predictor index.
 *  @param coefficients Coefficients in training design order.
 *  @param points Number of equally spaced plot locations, at least two.
 *  @return DATAMUNGE_OK or a status describing invalid input, overflow, or allocation failure.
 *  @par Example
 *  Build into an empty datamunge_plot_RPlot using its builder.
 *  @see datamunge_stats_gam_smooth */
DATAMUNGE_C_API datamunge_status datamunge_stats_gam_plot_smooth(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_GAMDesign* design, size_t term, datamunge_cvec_f64 coefficients, size_t points);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_GAM_H */
