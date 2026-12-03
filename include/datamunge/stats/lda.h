/** @file lda.h
 *  @brief Canonical pooled linear discriminant analysis (C API): fitting on a design matrix
 *         with integer class codes, Bayes classification, discriminant scores, the R-style
 *         summary and the discriminant / decision-region plots.
 *
 *  Classes are coded 0..k-1 (the C++ wrapper sorts the class labels alphabetically). Matrices
 *  are strided views; model arrays are row-major.
 *
 *  Errors keep the C++ types and messages: DATAMUNGE_INVALID_ARGUMENT
 *  ("LDA: response must have at least 2 distinct classes, found <k>", "LDA: priors size must
 *  equal the number of classes (<k>)", "LDA: priors must be strictly positive", "LDA: priors
 *  must sum to 1"), DATAMUNGE_RUNTIME_ERROR ("LDA: not enough observations (<n>) for <k>
 *  classes and <p> predictors", "LDA: class '<name>' has fewer than 2 observations", "LDA:
 *  pooled within-class covariance is not positive definite (...)"), DATAMUNGE_LOGIC_ERROR
 *  ("LDA::plot_decision_regions: the model must have exactly two predictors, not <p>"), plot
 *  verb errors and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/lda.hpp (class LDA; formula, DataFrame, labels and the *_frame/to_md
 *  helpers stay C++) wraps this API.
 */
#ifndef DATAMUNGE_STATS_LDA_H
#define DATAMUNGE_STATS_LDA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A fitted LDA model (borrowed arrays; row-major matrices). */
typedef struct datamunge_stats_LDAModel {
  size_t classes;                    /**< Number of classes k. */
  size_t predictors;                 /**< Number of predictors p. */
  size_t discriminants;              /**< Number of discriminant axes d = min(k - 1, p). */
  const double* priors;              /**< k class probabilities. */
  const double* group_means;         /**< k x p class means. */
  const double* overall_mean;        /**< p observation-weighted predictor means. */
  const double* precision_means;     /**< k x p: Sigma^-1 times each class mean. */
  const double* mahalanobis_offset;  /**< k quadratic mean terms mu' Sigma^-1 mu. */
  const double* scaling;             /**< p x d discriminant axes. */
  const double* proportion_of_trace; /**< d shares of the between-class variance. */
} datamunge_stats_LDAModel;

/** @brief An LDA fit: the model and the block that owns its arrays. */
typedef struct datamunge_stats_LDAFit {
  datamunge_stats_LDAModel model; /**< The fitted model (arrays inside @p block). */
  double* block;                  /**< Owned storage; release with datamunge_stats_LDAFit_free(). */
} datamunge_stats_LDAFit;

/** @brief Releases a fit's storage (NULL and an empty fit are accepted). */
DATAMUNGE_C_API void datamunge_stats_LDAFit_free(datamunge_stats_LDAFit* fit);

/** @brief Fits LDA (C++ LDA::fit after the design is built): class means, pooled within-class
 *         scatter W, between-class scatter B, the Bayes discriminant terms and the axes of
 *         B v = lambda W v (Cholesky reduction + cyclic Jacobi).
 *  @param X n x p design (rows are observations).
 *  @param class_index Class code (< k) of each row.
 *  @param k Number of classes (at least 2).
 *  @param class_names k class names (for the error messages).
 *  @param has_priors Whether @p priors replaces the observed class proportions.
 *  @param priors The priors (k strictly positive values summing to 1 within 1e-6).
 *  @param n_priors Number of priors.
 *  @param out Receives the fit (only on success).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_RUNTIME_ERROR (see the file
 *          comment) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_fit(datamunge_cmat_f64 X, const size_t* class_index, size_t k,
                                                        const datamunge_text* class_names, bool has_priors,
                                                        const double* priors, size_t n_priors,
                                                        datamunge_stats_LDAFit* out);

/** @brief Classifies rows (C++ LDA::classify): Bayes discriminant scores, posteriors by a
 *         stabilised softmax, the first highest-scoring class and the centred discriminant
 *         scores.
 *  @param model The model.
 *  @param X n x p design.
 *  @param best Receives n class codes (may be NULL).
 *  @param posterior Receives n x k row-major posteriors (may be NULL).
 *  @param discriminants Receives n x d row-major scores (may be NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT if X does not have p columns, or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_classify(const datamunge_stats_LDAModel* model,
                                                             datamunge_cmat_f64 X, size_t* best, double* posterior,
                                                             double* discriminants);

/** @brief Share of rows whose fitted class equals the actual class (NaN for no rows)
 *         (C++ LDA::training_accuracy()). */
DATAMUNGE_C_API double datamunge_stats_lda_accuracy(const size_t* actual, const size_t* fitted, size_t n);

/** @brief Confusion counts, rows = actual class, columns = fitted class (C++
 *         LDA::confusion_matrix()).
 *  @param out Receives k x k row-major counts.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT for a class code >= k. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_confusion(const size_t* actual, const size_t* fitted, size_t n,
                                                              size_t k, double* out);

/** @brief Formats a statistic as LDA reports do: @p precision fixed decimals, or "%.3e" when
 *         |v| >= 1e6 or 0 < |v| < 1e-4; "NaN", "Inf" and "-Inf" for non-finite values.
 *  @param buffer Receives the NUL-terminated text (truncated to @p size - 1 bytes).
 *  @return The full text length. */
DATAMUNGE_C_API size_t datamunge_stats_lda_format_stat(double v, int precision, char* buffer, size_t size);

/** @brief The R-style text summary (C++ LDA::summary()).
 *  @param model The model.
 *  @param formula Formula text.
 *  @param class_names k class names.
 *  @param predictor_names p predictor names.
 *  @param accuracy Training accuracy in [0, 1].
 *  @param observations Number of fitted rows.
 *  @param out Receives the NUL-terminated text, released with datamunge_free().
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_summary(const datamunge_stats_LDAModel* model,
                                                            datamunge_text formula,
                                                            const datamunge_text* class_names,
                                                            const datamunge_text* predictor_names, double accuracy,
                                                            size_t observations, char** out);

/** @brief Training rows in discriminant space, one coloured layer per class, optionally over the
 *         shaded decision regions (C++ LDA::plot_discriminants()).
 *  @param p Builder (normally an empty plot).
 *  @param model The model.
 *  @param class_names k class names (legend).
 *  @param discriminants n x d row-major training scores.
 *  @param class_index Class code of each training row.
 *  @param n Number of training rows.
 *  @param decision_regions Whether to shade the regions (when there are rows).
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_plot_discriminants(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_stats_LDAModel* model,
                                                                       const datamunge_text* class_names,
                                                                       const double* discriminants,
                                                                       const size_t* class_index, size_t n,
                                                                       bool decision_regions);

/** @brief Training rows of a two-predictor model over its decision regions (C++
 *         LDA::plot_decision_regions()).
 *  @param p Builder (normally an empty plot).
 *  @param model The model (exactly two predictors).
 *  @param class_names k class names (legend).
 *  @param predictor_names The two predictor names (axis labels).
 *  @param predictors n x 2 row-major training design.
 *  @param class_index Class code of each training row.
 *  @param n Number of training rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_LOGIC_ERROR unless the model has two predictors, a plot verb
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lda_plot_decision_regions(datamunge_plot_PlotBuilder* p,
                                                                          const datamunge_stats_LDAModel* model,
                                                                          const datamunge_text* class_names,
                                                                          const datamunge_text* predictor_names,
                                                                          const double* predictors,
                                                                          const size_t* class_index, size_t n);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LDA_H */
