/** @file cubic_spline.h
 *  @brief Natural cubic splines (checked moment solve), traced fits, value/derivative evaluation
 *         and sampled interpolation-error censuses.
 *
 *  C++: datamunge/algorithms/cubic_spline.hpp wraps this API (datamunge::algorithms::
 *  natural_cubic_spline, natural_cubic_spline_trace, cubic_spline_eval, PreparedCubicSpline,
 *  interpolation_error_scan).
 *
 *  Reference: de Boor (2001), A Practical Guide to Splines, chapter IV.
 */
#ifndef DATAMUNGE_ALGORITHMS_CUBIC_SPLINE_H
#define DATAMUNGE_ALGORITHMS_CUBIC_SPLINE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Scalar function callback: writes f(@p x) to @p out; a non-OK status stops the caller. */
typedef datamunge_status (*datamunge_algorithms_spline_function_fn)(void* user, double x, double* out);

/** @brief Local-power coefficients S_i(x) = a_i + t*(b_i + t*(c_i + t*d_i)), t = x - xs[i].
 *  Fits return library-owned arrays (release with datamunge_algorithms_CubicSpline_free()); evaluation
 *  takes any caller arrays and validates their sizes. A well-formed model with n knots has n-1
 *  coefficients of each kind (one a coefficient for n = 1, none for n = 0). */
typedef struct datamunge_algorithms_CubicSpline {
  double* xs;    /**< Knot coordinates. */
  size_t xs_size; /**< Number of knots n. */
  double* a;     /**< Constant coefficients. */
  size_t a_size; /**< Number of a coefficients. */
  double* b;     /**< Linear coefficients. */
  size_t b_size; /**< Number of b coefficients. */
  double* c;     /**< Quadratic coefficients. */
  size_t c_size; /**< Number of c coefficients. */
  double* d;     /**< Cubic coefficients. */
  size_t d_size; /**< Number of d coefficients. */
} datamunge_algorithms_CubicSpline;

/** @brief Moments and Thomas-system records of one natural fit.
 *  Release with datamunge_algorithms_NaturalCubicSplineTrace_free(). */
typedef struct datamunge_algorithms_NaturalCubicSplineTrace {
  datamunge_algorithms_CubicSpline spline; /**< The fitted model. */
  size_t interval_count;       /**< n-1 for n >= 2, else 0: length of widths and secants. */
  double* widths;              /**< Knot differences. */
  double* secants;             /**< Ordinate differences divided by widths. */
  double* moments;             /**< spline.xs_size second derivatives. */
  size_t system_size;          /**< k = n-2 for n >= 3, else 0: length of the system arrays. */
  double* lower;               /**< Lower diagonal (first entry zero). */
  double* diagonal;            /**< Diagonal before elimination. */
  double* upper;               /**< Upper diagonal (last entry zero). */
  double* rhs;                 /**< Right-hand side before elimination. */
  double* multipliers;         /**< Elimination multipliers (first entry zero). */
  double* pivots;              /**< Eliminated diagonal. */
  double* reduced_rhs;         /**< Eliminated right-hand side. */
  size_t eliminations;         /**< k-1 forward updates when k > 0. */
  size_t back_substitutions;   /**< k. */
  size_t coefficient_intervals; /**< n-1 when n >= 2. */
} datamunge_algorithms_NaturalCubicSplineTrace;

/** @brief Finite-query error census of a model against a reference.
 *  Release with datamunge_algorithms_InterpolationErrorScan_free(). */
typedef struct datamunge_algorithms_InterpolationErrorScan {
  size_t size;             /**< Number of queries. */
  double* queries;         /**< Query coordinates. */
  double* predictions;     /**< Model values. */
  double* references;      /**< Reference values. */
  double* absolute_errors; /**< Absolute differences. */
  bool has_samples;        /**< Whether any query exists. */
  double max_abs_error;    /**< Largest error (0 when empty). */
  double rms_error;        /**< RMS error (0 when empty). */
  size_t worst_index;      /**< First maximum-error index (0 when empty). */
} datamunge_algorithms_InterpolationErrorScan;

/** @brief Fits a natural cubic spline (zero, constant, linear or cubic pieces by knot count).
 *  @param xs Strictly increasing finite knots.
 *  @param xs_size Number of knots.
 *  @param ys Finite ordinates.
 *  @param ys_size Number of ordinates (must equal @p xs_size).
 *  @param out Receives the model (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cubic spline: mismatched data lengths", "cubic
 *          spline: nonfinite input", "cubic spline: knots must increase"); DATAMUNGE_OVERFLOW ("cubic spline: nonfinite or unrepresentable
 *          arithmetic", "cubic spline: nonpositive Thomas pivot"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_natural_cubic_spline(const double* xs, size_t xs_size,
                                                                           const double* ys, size_t ys_size,
                                                                           datamunge_algorithms_CubicSpline* out);

/** @brief The same fit with every intermediate array.
 *  @param xs Knots.
 *  @param xs_size Number of knots.
 *  @param ys Ordinates.
 *  @param ys_size Number of ordinates.
 *  @param max_knots Budget on the knot count; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_natural_cubic_spline(), plus DATAMUNGE_LENGTH_ERROR ("cubic spline: complete knot
 *          cap exceeded"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_natural_cubic_spline_trace(
    const double* xs, size_t xs_size, const double* ys, size_t ys_size, size_t max_knots,
    datamunge_algorithms_NaturalCubicSplineTrace* out);

/** @brief Releases a library-owned model and zeroes it (NULL is ignored).
 *  @param spline The model. */
DATAMUNGE_C_API void datamunge_algorithms_CubicSpline_free(datamunge_algorithms_CubicSpline* spline);

/** @brief Releases a trace and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NaturalCubicSplineTrace_free(datamunge_algorithms_NaturalCubicSplineTrace* trace);

/** @brief Checks a model: finite increasing knots, well-formed coefficient counts, finite coefficients.
 *  @param spline The model.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cubic spline: malformed coefficient arrays", ...). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cubic_spline_validate(const datamunge_algorithms_CubicSpline* spline);

/** @brief Validates @p spline and evaluates it at @p x (end pieces extrapolate).
 *  @param spline The model.
 *  @param x Finite query.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cubic spline: nonfinite query", model errors);
 *          DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cubic_spline_eval(const datamunge_algorithms_CubicSpline* spline,
                                                                        double x, double* out);

/** @brief Evaluates derivative @p derivative (0..3) of an already validated model at @p x.
 *  @param spline A model accepted by datamunge_algorithms_cubic_spline_validate().
 *  @param x Finite query.
 *  @param derivative Order 0..3.
 *  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cubic spline: derivative order outside [0,3]",
 *          "cubic spline: nonfinite query"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cubic_spline_evaluate(const datamunge_algorithms_CubicSpline* spline,
                                                                            double x, unsigned derivative, double* out);

/** @brief Evaluates an already validated model at @p count queries.
 *  @param spline A validated model.
 *  @param queries Finite queries.
 *  @param count Number of queries.
 *  @param derivative Order 0..3.
 *  @param out Buffer of @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("cubic spline: derivative order outside [0,3]",
 *          "cubic spline: nonfinite input"); DATAMUNGE_OVERFLOW. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cubic_spline_evaluate_many(
    const datamunge_algorithms_CubicSpline* spline, const double* queries, size_t count, unsigned derivative,
    double* out);

/** @brief Evaluates @p model and @p reference (in that order) at every query and summarizes errors.
 *  @param model Model callback (NULL is an error).
 *  @param model_user Its data.
 *  @param reference Reference callback (NULL is an error).
 *  @param reference_user Its data.
 *  @param queries Finite queries.
 *  @param count Number of queries.
 *  @param max_queries Budget on @p count; zero disables it.
 *  @param out Receives the scan (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("interpolation error: empty callback", "cubic
 *          spline: nonfinite input", "interpolation error: nonfinite callback value");
 *          DATAMUNGE_LENGTH_ERROR ("interpolation error: complete query cap exceeded");
 *          DATAMUNGE_OVERFLOW; DATAMUNGE_NO_MEMORY; or a callback status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_interpolation_error_scan(
    datamunge_algorithms_spline_function_fn model, void* model_user, datamunge_algorithms_spline_function_fn reference,
    void* reference_user, const double* queries, size_t count, size_t max_queries,
    datamunge_algorithms_InterpolationErrorScan* out);

/** @brief Releases a scan and zeroes it (NULL is ignored).
 *  @param scan The scan. */
DATAMUNGE_C_API void datamunge_algorithms_InterpolationErrorScan_free(datamunge_algorithms_InterpolationErrorScan* scan);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_CUBIC_SPLINE_H */
