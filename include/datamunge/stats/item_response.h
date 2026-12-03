/** @file item_response.h
 *  @brief Item-response models by marginal maximum likelihood over Gauss-Hermite quadrature: Rasch and
 *         two-parameter logistic (binary items) and Samejima's graded response model (ordered categories),
 *         with MAP/EAP ability scores and information functions.
 *
 *  Fits maximize the marginal log-likelihood with a damped Newton method on a central-difference
 *  Hessian of the analytic gradient; standard errors come from the inverse observed information.
 *
 *  C++: datamunge/stats/item_response.hpp wraps this API (fit_irt, irt_scores, fit_graded_response, ...).
 */
#ifndef DATAMUNGE_STATS_ITEM_RESPONSE_H
#define DATAMUNGE_STATS_ITEM_RESPONSE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Binary IRT model (C++ IrtModel, same values). */
typedef enum datamunge_stats_IrtModel {
  DATAMUNGE_STATS_IRT_RASCH = 0,        /**< One discrimination shared by all items (fixed or estimated). */
  DATAMUNGE_STATS_IRT_TWO_PARAMETER = 1 /**< Item-specific discriminations (2PL). */
} datamunge_stats_IrtModel;

/** @brief Options for datamunge_stats_fit_irt() (C++ IrtOptions). */
typedef struct datamunge_stats_IrtOptions {
  datamunge_stats_IrtModel model; /**< Model. Default 2PL. */
  double rasch_discrimination;    /**< Rasch: fixed common slope, or NaN to estimate it. Default NaN. */
  size_t quadrature_points;       /**< Gauss-Hermite points. Default 21. */
  size_t max_iterations;          /**< Newton iterations. Default 500. */
  double tolerance;               /**< Gradient tolerance per person. Default 1e-9. */
} datamunge_stats_IrtOptions;

/** @brief Binary item parameters (C++ IrtItem). */
typedef struct datamunge_stats_IrtItem {
  double difficulty;        /**< b. */
  double discrimination;    /**< a. */
  double difficulty_se;     /**< Standard error of b. */
  double discrimination_se; /**< Standard error of a (NaN when fixed). */
} datamunge_stats_IrtItem;

/** @brief Result of datamunge_stats_fit_irt() (C++ IrtFit); release with datamunge_stats_IrtFit_clear(). */
typedef struct datamunge_stats_IrtFit {
  datamunge_stats_IrtModel model; /**< Fitted model. */
  size_t n;                       /**< Respondents. */
  datamunge_stats_IrtItem* items; /**< Library-allocated item parameters. */
  size_t n_items;                 /**< Number of items. */
  double log_likelihood;          /**< Maximized marginal log-likelihood. */
  size_t parameters;              /**< Estimated parameters. */
  double aic;                     /**< -2 logL + 2 k. */
  double bic;                     /**< -2 logL + k log n. */
  size_t iterations;              /**< Newton iterations. */
  int converged;                  /**< Whether the gradient criterion was met. */
  size_t quadrature_points;       /**< Quadrature used. */
} datamunge_stats_IrtFit;

/** @brief Ability estimates of one respondent (C++ IrtScore). */
typedef struct datamunge_stats_IrtScore {
  double map;    /**< Posterior mode. */
  double map_se; /**< Inverse square root of the posterior curvature at the mode. */
  double eap;    /**< Posterior mean. */
  double eap_sd; /**< Posterior standard deviation. */
} datamunge_stats_IrtScore;

/** @brief Graded item (C++ GradedItem). In a fit both arrays are library-allocated with n_thresholds
 *  entries; as an input only thresholds and discrimination are read (threshold_se may be NULL). */
typedef struct datamunge_stats_GradedItem {
  double* thresholds;       /**< Increasing b_1..b_{K-1}. */
  size_t n_thresholds;      /**< K - 1. */
  double discrimination;    /**< Common slope a. */
  double* threshold_se;     /**< Standard errors of the thresholds. */
  double discrimination_se; /**< Standard error of a. */
} datamunge_stats_GradedItem;

/** @brief Options for datamunge_stats_fit_graded_response() (C++ GradedOptions). */
typedef struct datamunge_stats_GradedOptions {
  int common_discrimination; /**< Constrain all items to one discrimination. Default 0. */
  size_t quadrature_points;  /**< Gauss-Hermite points. Default 21. */
  size_t max_iterations;     /**< Newton iterations. Default 500. */
  double tolerance;          /**< Gradient tolerance per person. Default 1e-9. */
} datamunge_stats_GradedOptions;

/** @brief Result of datamunge_stats_fit_graded_response() (C++ GradedFit); release with
 *  datamunge_stats_GradedFit_clear(). */
typedef struct datamunge_stats_GradedFit {
  size_t n;                          /**< Respondents. */
  datamunge_stats_GradedItem* items; /**< Library-allocated items (with owned arrays). */
  size_t n_items;                    /**< Number of items. */
  double log_likelihood;             /**< Maximized marginal log-likelihood. */
  size_t parameters;                 /**< Estimated parameters. */
  double aic;                        /**< -2 logL + 2 k. */
  double bic;                        /**< -2 logL + k log n. */
  size_t iterations;                 /**< Newton iterations. */
  int converged;                     /**< Whether the gradient criterion was met. */
  size_t quadrature_points;          /**< Quadrature used. */
} datamunge_stats_GradedFit;

/** @brief The documented defaults of datamunge_stats_IrtOptions. */
DATAMUNGE_C_API datamunge_stats_IrtOptions datamunge_stats_IrtOptions_default(void);

/** @brief The documented defaults of datamunge_stats_GradedOptions. */
DATAMUNGE_C_API datamunge_stats_GradedOptions datamunge_stats_GradedOptions_default(void);

/** @brief Releases the items of @p fit and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_IrtFit_clear(datamunge_stats_IrtFit* fit);

/** @brief Releases the items (and their arrays) of @p fit and zeroes it (NULL is allowed). */
DATAMUNGE_C_API void datamunge_stats_GradedFit_clear(datamunge_stats_GradedFit* fit);

/** @brief Fits a Rasch or 2PL model.
 *  @param responses n x p matrix of 0/1 responses.  @param options Options.  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_irt: need at least two items and two respondents",
 *          "fit_irt: need quadrature points", "fit_irt: the fixed discrimination must be positive",
 *          "fit_irt: responses must be 0 or 1", "fit_irt: every item needs both correct and incorrect
 *          responses"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_irt(datamunge_cmat_f64 responses,
                                                         const datamunge_stats_IrtOptions* options,
                                                         datamunge_stats_IrtFit* out);

/** @brief Probability of a correct response, logit^-1(a (theta - b)). */
DATAMUNGE_C_API double datamunge_stats_irt_probability(const datamunge_stats_IrtItem* item, double theta);

/** @brief Test information sum_j a_j^2 P_j (1 - P_j) over @p n_items items. */
DATAMUNGE_C_API double datamunge_stats_irt_test_information(const datamunge_stats_IrtItem* items, size_t n_items,
                                                            double theta);

/** @brief MAP and EAP ability scores under a N(0, 1) prior.
 *  @param items Item parameters.  @param n_items Their number.
 *  @param fit_quadrature_points The fit's quadrature (used when @p quadrature_points is 0; at least 1).
 *  @param responses Rows of 0/1 responses (n_items columns).  @param quadrature_points EAP points or 0.
 *  @param out Receives responses.rows scores (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("irt_scores: item count differs from the fit",
 *          "irt_scores: responses must be 0 or 1"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_irt_scores(const datamunge_stats_IrtItem* items, size_t n_items,
                                                            size_t fit_quadrature_points,
                                                            datamunge_cmat_f64 responses, size_t quadrature_points,
                                                            datamunge_stats_IrtScore* out);

/** @brief Fits Samejima's graded response model.
 *  @param responses n x p integer categories from 0.  @param options Options.  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_graded_response: need at least two items and two
 *          respondents", "fit_graded_response: need quadrature points", "fit_graded_response: categories must
 *          be integers 0, 1, ...", "fit_graded_response: each item needs two or more categories, all
 *          observed"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_graded_response(datamunge_cmat_f64 responses,
                                                                     const datamunge_stats_GradedOptions* options,
                                                                     datamunge_stats_GradedFit* out);

/** @brief Category response probabilities of @p item at @p theta into @p out (n_thresholds + 1 values). */
DATAMUNGE_C_API void datamunge_stats_graded_category_probabilities(const datamunge_stats_GradedItem* item,
                                                                   double theta, double* out);

/** @brief Fisher information sum_k (P_k')^2 / P_k of a graded item. */
DATAMUNGE_C_API double datamunge_stats_graded_item_information(const datamunge_stats_GradedItem* item, double theta);

/** @brief Sum of the item informations of @p n_items items. */
DATAMUNGE_C_API double datamunge_stats_graded_test_information(const datamunge_stats_GradedItem* items,
                                                               size_t n_items, double theta);

/** @brief MAP and EAP ability scores for graded responses under a N(0, 1) prior.
 *  @param items Items.  @param n_items Their number.  @param fit_quadrature_points The fit's quadrature.
 *  @param responses Rows of category codes.  @param quadrature_points EAP points or 0 (the fit's).
 *  @param out Receives responses.rows scores (caller buffer).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("graded_scores: item count differs from the fit",
 *          "graded_scores: category out of range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_graded_scores(const datamunge_stats_GradedItem* items, size_t n_items,
                                                               size_t fit_quadrature_points,
                                                               datamunge_cmat_f64 responses, size_t quadrature_points,
                                                               datamunge_stats_IrtScore* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ITEM_RESPONSE_H */
