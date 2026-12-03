/** @file geostatistics.h
 *  @brief Empirical variograms, parametric variogram models, their weighted least-squares fit,
 *         and simple, ordinary and universal kriging of spatial data.
 *
 *  Coordinates, trend designs and targets are read-only strided matrix views (one location per
 *  row). Variable-length results are library-allocated: release bins with datamunge_free() and
 *  the result structs with their `_clear` functions. Errors keep the C++ messages.
 *
 *  Matern shapes use the library's own modified Bessel function of the second kind (trapezoidal
 *  quadrature of its cosh integral in long double) instead of std::cyl_bessel_k.
 *
 *  C++: datamunge/stats/geostatistics.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_GEOSTATISTICS_H
#define DATAMUNGE_STATS_GEOSTATISTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Options for datamunge_stats_empirical_variogram() (arrays are borrowed). */
typedef struct datamunge_stats_VariogramOptions {
  double cutoff;             /**< Largest lag; NaN uses 1/3 of the bounding-box diagonal. */
  double width;              /**< Lag width; NaN uses cutoff / 15. */
  const double* boundaries;  /**< Explicit increasing lag boundaries (override cutoff and width). */
  size_t boundary_count;     /**< Number of boundaries (0 for none). */
  const double* directions;  /**< Directions in degrees clockwise from north (+y). */
  size_t direction_count;    /**< Number of directions (0 is isotropic). */
  double angular_tolerance;  /**< Half-width in degrees; NaN uses 90 / direction_count. */
  int cressie;               /**< Nonzero: robust Cressie-Hawkins estimator. */
} datamunge_stats_VariogramOptions;

/** @brief Default variogram options (NaN cutoff, width and tolerance; isotropic; moments). */
DATAMUNGE_C_API datamunge_stats_VariogramOptions datamunge_stats_VariogramOptions_default(void);

/** @brief One lag bin of an empirical variogram. */
typedef struct datamunge_stats_VariogramBin {
  double distance;  /**< Mean distance of the pairs in the bin. */
  double gamma;     /**< Semivariance estimate. */
  size_t pairs;     /**< Number of point pairs. */
  double direction; /**< Direction in degrees (NaN when isotropic). */
  double lower;     /**< Lower lag boundary (exclusive). */
  double upper;     /**< Upper lag boundary (inclusive). */
} datamunge_stats_VariogramBin;

/** @brief Empirical semivariogram (method of moments or Cressie-Hawkins).
 *  @param coordinates  n x d locations (d = 2 for directional variograms).
 *  @param values       n observed values.
 *  @param out          Receives the nonempty bins (by direction, then lag); free with datamunge_free().
 *  @param out_count    Receives the number of bins.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("empirical_variogram: need at least two located
 *          values", "...: inputs must be finite", "...: directional variograms need 2-D coordinates",
 *          "...: cutoff and width must be positive", "...: need at least two boundaries",
 *          "...: boundaries must increase", "...: angular tolerance must be in (0, 90]");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_variogram(datamunge_cmat_f64 coordinates,
                                                                     const double* values, size_t n_values,
                                                                     const datamunge_stats_VariogramOptions* options,
                                                                     datamunge_stats_VariogramBin** out,
                                                                     size_t* out_count);

/** @brief Shape of a parametric variogram model (values of the C++ VariogramModelKind). */
typedef enum datamunge_stats_VariogramModelKind {
  DATAMUNGE_STATS_VARIOGRAM_SPHERICAL = 0,   /**< 1.5u - 0.5u^3 below the range, 1 beyond. */
  DATAMUNGE_STATS_VARIOGRAM_EXPONENTIAL = 1, /**< 1 - exp(-u). */
  DATAMUNGE_STATS_VARIOGRAM_GAUSSIAN = 2,    /**< 1 - exp(-u^2). */
  DATAMUNGE_STATS_VARIOGRAM_MATERN = 3       /**< 1 - u^k K_k(u) / (2^(k-1) Gamma(k)). */
} datamunge_stats_VariogramModelKind;

/** @brief A nugget plus one structured variogram component. */
typedef struct datamunge_stats_VariogramModel {
  int kind;            /**< A datamunge_stats_VariogramModelKind. */
  double nugget;       /**< Discontinuity at the origin. */
  double partial_sill; /**< Variance of the structured component. */
  double range;        /**< Range (spherical) or scale parameter a. */
  double kappa;        /**< Matern smoothness. */
} datamunge_stats_VariogramModel;

/** @brief Default model: spherical, nugget 0, partial sill 1, range 1, kappa 0.5. */
DATAMUNGE_C_API datamunge_stats_VariogramModel datamunge_stats_VariogramModel_default(void);

/** @brief Value gamma(h) of a variogram model (0 at h = 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("variogram model: need nonnegative sills, a
 *          positive range and kappa", "variogram_model_value: lag must be nonnegative"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_variogram_model_value(const datamunge_stats_VariogramModel* model,
                                                                       double h, double* out);

/** @brief Covariance C(h) = sill - gamma(h) of a bounded model (nugget + partial sill at h = 0).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid model, or "variogram_model_covariance:
 *          lag must be nonnegative"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_variogram_model_covariance(
    const datamunge_stats_VariogramModel* model, double h, double* out);

/** @brief Weights of the least-squares variogram fit (values of the C++ VariogramWeighting). */
typedef enum datamunge_stats_VariogramWeighting {
  DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS = 0,                       /**< N_j. */
  DATAMUNGE_STATS_VARIOGRAM_WEIGHT_CRESSIE = 1,                     /**< N_j / gamma(h_j)^2, iterated. */
  DATAMUNGE_STATS_VARIOGRAM_WEIGHT_UNIFORM = 2,                     /**< Ordinary least squares. */
  DATAMUNGE_STATS_VARIOGRAM_WEIGHT_PAIRS_OVER_DISTANCE_SQUARED = 3  /**< N_j / h_j^2. */
} datamunge_stats_VariogramWeighting;

/** @brief Options for datamunge_stats_fit_variogram(). */
typedef struct datamunge_stats_VariogramFitOptions {
  int weighting;         /**< A datamunge_stats_VariogramWeighting. */
  int fit_nugget;        /**< Nonzero: estimate the nugget. */
  int fit_range;         /**< Nonzero: estimate the range. */
  size_t max_iterations; /**< Reweighting iterations for the Cressie weights. */
} datamunge_stats_VariogramFitOptions;

/** @brief Default fit options (N_j / h_j^2 weights, fit nugget and range, 100 iterations). */
DATAMUNGE_C_API datamunge_stats_VariogramFitOptions datamunge_stats_VariogramFitOptions_default(void);

/** @brief Result of datamunge_stats_fit_variogram(). */
typedef struct datamunge_stats_VariogramFit {
  datamunge_stats_VariogramModel model; /**< Fitted model. */
  double weighted_sse;                  /**< Weighted residual sum of squares at the fit. */
  size_t iterations;                    /**< Reweighting iterations. */
  int converged;                        /**< Nonzero when the Cressie reweighting converged. */
} datamunge_stats_VariogramFit;

/** @brief Weighted least-squares fit of a variogram model (profiled range, exact sills).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid initial model, "fit_variogram: need at
 *          least two bins", "fit_variogram: bins need positive distances, finite gamma and pairs");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_variogram(const datamunge_stats_VariogramBin* bins,
                                                               size_t bin_count,
                                                               const datamunge_stats_VariogramModel* initial,
                                                               const datamunge_stats_VariogramFitOptions* options,
                                                               datamunge_stats_VariogramFit* out);

/** @brief Neighbourhood options for kriging. */
typedef struct datamunge_stats_KrigingOptions {
  size_t max_neighbours; /**< Nearest observations per target (0 uses all). */
  double max_distance;   /**< Ignore observations farther than this (infinity for none). */
} datamunge_stats_KrigingOptions;

/** @brief Default kriging options (global neighbourhood). */
DATAMUNGE_C_API datamunge_stats_KrigingOptions datamunge_stats_KrigingOptions_default(void);

/** @brief Kriging predictions and variances (library-allocated; release with
 *  datamunge_stats_KrigingResult_clear()). */
typedef struct datamunge_stats_KrigingResult {
  size_t count;               /**< Number of targets m. */
  double* prediction;         /**< m predictions (NaN where no observation is in range). */
  double* variance;           /**< m kriging variances. */
  size_t trend_count;         /**< Number of trend coefficients (0 for simple kriging). */
  double* trend_coefficients; /**< GLS trend estimate from all observations (NULL when none). */
} datamunge_stats_KrigingResult;

/** @brief Releases the arrays of @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_KrigingResult_clear(datamunge_stats_KrigingResult* r);

/** @brief Simple kriging with a known constant mean.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (invalid model, "kriging: observations, values
 *          and targets must match", "kriging: inputs must be finite", "kriging: max_distance must be
 *          positive"); DATAMUNGE_RUNTIME_ERROR ("kriging: covariance matrix is not positive definite
 *          (duplicate locations?)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_simple_kriging(datamunge_cmat_f64 coordinates, const double* values,
                                                                size_t n_values, datamunge_cmat_f64 targets,
                                                                const datamunge_stats_VariogramModel* model,
                                                                double mean,
                                                                const datamunge_stats_KrigingOptions* options,
                                                                datamunge_stats_KrigingResult* out);

/** @brief Ordinary kriging (intercept-only trend).
 *  @return As datamunge_stats_simple_kriging(), plus DATAMUNGE_RUNTIME_ERROR ("kriging: the trend
 *          design is singular within the neighbourhood"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_ordinary_kriging(datamunge_cmat_f64 coordinates,
                                                                  const double* values, size_t n_values,
                                                                  datamunge_cmat_f64 targets,
                                                                  const datamunge_stats_VariogramModel* model,
                                                                  const datamunge_stats_KrigingOptions* options,
                                                                  datamunge_stats_KrigingResult* out);

/** @brief Universal kriging with trend design @p trend (n x p) and @p target_trend (m x p).
 *  @return As datamunge_stats_ordinary_kriging(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("universal_kriging: the trend needs at least one column", "kriging: trend designs must
 *          match the observations and targets"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_universal_kriging(
    datamunge_cmat_f64 coordinates, const double* values, size_t n_values, datamunge_cmat_f64 trend,
    datamunge_cmat_f64 targets, datamunge_cmat_f64 target_trend, const datamunge_stats_VariogramModel* model,
    const datamunge_stats_KrigingOptions* options, datamunge_stats_KrigingResult* out);

/** @brief Leave-one-out cross-validation of kriging (library-allocated; release with
 *  datamunge_stats_KrigingCrossValidation_clear()). */
typedef struct datamunge_stats_KrigingCrossValidation {
  size_t count;               /**< Number of observations n. */
  double* prediction;         /**< n predictions of each observation from the others. */
  double* variance;           /**< n kriging variances. */
  double* residual;           /**< n observed-minus-predicted residuals. */
  double* zscore;             /**< n residuals over the kriging standard deviation. */
  double mean_error;          /**< Mean finite residual. */
  double rmse;                /**< Root mean squared finite residual. */
  double mean_squared_zscore; /**< Mean squared z-score over finite residuals. */
} datamunge_stats_KrigingCrossValidation;

/** @brief Releases the arrays of @p cv and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_KrigingCrossValidation_clear(datamunge_stats_KrigingCrossValidation* cv);

/** @brief Leave-one-out cross-validation of ordinary (trend with 0 rows) or universal kriging.
 *  @return As datamunge_stats_universal_kriging(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("kriging_cross_validation: need three or more observations",
 *          "kriging_cross_validation: trend rows must match the observations"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_kriging_cross_validation(
    datamunge_cmat_f64 coordinates, const double* values, size_t n_values,
    const datamunge_stats_VariogramModel* model, datamunge_cmat_f64 trend,
    const datamunge_stats_KrigingOptions* options, datamunge_stats_KrigingCrossValidation* out);

/** @brief Regular-grid targets, x-major: row i * ny + j of @p out (nx * ny x 2) is (x[i], y[j]).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("grid_coordinates: empty grid", or
 *          "grid_coordinates: output must be (nx * ny) x 2"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_grid_coordinates(const double* x, size_t nx, const double* y,
                                                                  size_t ny, datamunge_mat_f64 out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GEOSTATISTICS_H */
