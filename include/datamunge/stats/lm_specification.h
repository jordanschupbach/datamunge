/** @file lm_specification.h
 *  @brief Auxiliary-regression specification tests of a fitted linear model: Breusch-Pagan and
 *         White heteroscedasticity, Ramsey RESET, simulated Durbin-Watson and Breusch-Godfrey.
 *
 *  Backs LM::breusch_pagan(), LM::white_heteroscedasticity(), LM::ramsey_reset(),
 *  LM::durbin_watson() and LM::breusch_godfrey() of datamunge/stats/lm.hpp
 *  (src/datamunge/stats/lm_specification.cpp). Working residuals sqrt(w) e are scaled to maximum
 *  magnitude one; auxiliary regressions use a column-pivoted Householder QR in long double with
 *  every column rescaled to unit maximum, and a rank cutoff max(n, k) eps(double) times the
 *  largest column norm.
 *
 *  References: T. S. Breusch and A. R. Pagan (1979), Econometrica 47(5), 1287-1294; R. Koenker
 *  (1981), Journal of Econometrics 17(1), 107-112; H. White (1980), Econometrica 48(4), 817-838;
 *  J. B. Ramsey (1969), JRSS B 31(2), 350-371; J. Durbin and G. S. Watson (1950), Biometrika 37,
 *  409-428; T. S. Breusch (1978), Australian Economic Papers 17, 334-355; L. G. Godfrey (1978),
 *  Econometrica 46(6), 1293-1301.
 */
#ifndef DATAMUNGE_STATS_LM_SPECIFICATION_H
#define DATAMUNGE_STATS_LM_SPECIFICATION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/lm.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed view of the fitted model quantities the tests use. */
typedef struct datamunge_stats_LmSpecificationModel {
  datamunge_stats_LmDesign design; /**< Weighted fit design: n = rows fitted rows, rank = cols coefficients. */
  const double* residuals;         /**< n unweighted residuals. */
  const double* weights;           /**< n case weights, or NULL for OLS. */
  const double* response;          /**< n weighted fit responses sqrt(w) y. */
  const double* fitted;            /**< n unweighted fitted values. */
} datamunge_stats_LmSpecificationModel;

/** @brief Weighted residuals sqrt(w) e divided by their largest magnitude.
 *  @param model The model.  @param out Receives n values (caller buffer).
 *  @return DATAMUNGE_OK or DATAMUNGE_DOMAIN_ERROR ("LM specification test: residuals are numerically zero
 *          or nonfinite") when the largest magnitude is nonfinite or not above 16 eps times the largest
 *          |weighted response|. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_scaled_working_residuals(
    const datamunge_stats_LmSpecificationModel* model, long double* out);

/** @brief Copies the weighted fit design into a dense n x (rank + additional_columns) row-major long
 *         double matrix whose extra columns are zero.
 *  @param model The model.  @param additional_columns Extra zero columns.
 *  @param out Receives the library-allocated matrix (datamunge_free()).
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR ("LM specification test: augmented matrix size exceeds index
 *          range") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_augmented_working_design(
    const datamunge_stats_LmSpecificationModel* model, size_t additional_columns, long double** out);

/** @brief Breusch-Pagan test: regression of the centered squared working residuals on the centered
 *         variance predictors (Koenker's n R^2 when studentized, otherwise ESS / (2 mean^2)).
 *  @param model The model.  @param predictors rows x cols row-major variance predictors.
 *  @param rows Their rows (must be n).  @param cols Their columns (> 0).
 *  @param studentized Nonzero for the studentized (Koenker) statistic.
 *  @param out Receives the result (release with datamunge_stats_HypothesisTestResult_clear()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM variance test: predictors must be finite and align
 *          with fitted rows"), DATAMUNGE_LENGTH_ERROR ("LM variance test: auxiliary matrix size exceeds
 *          index range"), DATAMUNGE_DOMAIN_ERROR (residuals, or "LM variance test: auxiliary regression has
 *          undefined inference") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_breusch_pagan(const datamunge_stats_LmSpecificationModel* model,
                                                                 const double* predictors, size_t rows, size_t cols,
                                                                 int studentized,
                                                                 datamunge_stats_HypothesisTestResult* out);

/** @brief White test: studentized Breusch-Pagan on the predictors, their squares and cross-products.
 *  @param model The model.  @param predictors rows x cols row-major predictors.  @param rows Rows (n).
 *  @param cols Columns (> 0).  @param out Receives the result.
 *  @return As datamunge_stats_lm_breusch_pagan(), plus DATAMUNGE_LENGTH_ERROR ("LM White test: auxiliary
 *          column count exceeds index range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_white_heteroscedasticity(
    const datamunge_stats_LmSpecificationModel* model, const double* predictors, size_t rows, size_t cols,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Ramsey RESET: partial F test of the powers of the scaled fitted values (sqrt(w) weighted).
 *  @param model The model.  @param powers Distinct powers >= 2 (any order).  @param npowers Their count.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM RESET: specify distinct powers of at least two"),
 *          DATAMUNGE_DOMAIN_ERROR ("LM RESET: fitted values give no usable powers", residuals, "LM RESET:
 *          additional terms must add rank and leave residual degrees of freedom"), DATAMUNGE_LENGTH_ERROR
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_ramsey_reset(const datamunge_stats_LmSpecificationModel* model,
                                                                const unsigned* powers, size_t npowers,
                                                                datamunge_stats_HypothesisTestResult* out);

/** @brief Durbin-Watson statistic with a p-value from Gaussian draws in the residual space.
 *  @param model The model.  @param source Normal draws (datamunge_random_normal()).
 *  @param simulations Simulated statistics (> 0).  @param alternative Tail.  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM Durbin-Watson: invalid simulation count or
 *          alternative"), DATAMUNGE_DOMAIN_ERROR (residuals, "LM Durbin-Watson: no usable numerical residual
 *          space", "LM Durbin-Watson: residual statistic is undefined"), source errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_durbin_watson(const datamunge_stats_LmSpecificationModel* model,
                                                                 datamunge_random_Source* source, size_t simulations,
                                                                 datamunge_stats_Alternative alternative,
                                                                 datamunge_stats_HypothesisTestResult* out);

/** @brief Breusch-Godfrey test of serial correlation up to @p lags (LM n R^2 or F form).
 *  @param model The model.  @param lags Lag order (0 < lags < n).  @param use_f Nonzero for the F form.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("LM Breusch-Godfrey: lag must be positive and less than
 *          the fitted row count"), DATAMUNGE_DOMAIN_ERROR (residuals, "LM Breusch-Godfrey: lags must add rank
 *          and leave residual degrees of freedom"), DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lm_breusch_godfrey(const datamunge_stats_LmSpecificationModel* model,
                                                                   size_t lags, int use_f,
                                                                   datamunge_stats_HypothesisTestResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LM_SPECIFICATION_H */
