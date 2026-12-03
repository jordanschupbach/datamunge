/** @file ica.h
 *  @brief Deflationary FastICA on population-PCA-whitened data, an inspectable fixed-point
 *         update, synthetic benchmark sources and correlation-based source matching.
 *
 *  Matrices are row-major. Arithmetic runs in long double; a value that cannot be represented
 *  as a finite double fails with DATAMUNGE_INVALID_ARGUMENT ("ICA: nonfinite/unrepresentable
 *  arithmetic or retained value"). Initial directions are standard normal draws from
 *  MT19937-64(seed) through the library samplers (random.h).
 *
 *  C++: datamunge/stats/ica.hpp wraps this API (DataFrame schema checks, result frames and
 *  summaries stay C++).
 *
 *  Reference: A. Hyvaerinen (1999), Fast and robust fixed-point algorithms for independent
 *  component analysis, IEEE Transactions on Neural Networks 10(3).
 */
#ifndef DATAMUNGE_STATS_ICA_H
#define DATAMUNGE_STATS_ICA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Fit settings (ICAOptions; the contrast is given by name). */
typedef struct datamunge_stats_ICAOptions {
  size_t n_components;     /**< Retained PCA rank k (default 2). */
  datamunge_text contrast; /**< "logcosh", "exp" or "cube". */
  size_t max_iter;         /**< Fixed-point updates per component (default 200). */
  double tol;              /**< Angle criterion in (0, 1) (default 1e-6). */
  uint64_t seed;           /**< MT19937-64 seed of the initial directions (default 42). */
} datamunge_stats_ICAOptions;

/** @brief A fit (arrays library-allocated; release with datamunge_stats_ICAResult_free()). */
typedef struct datamunge_stats_ICAResult {
  size_t* kept_rows;                 /**< Original indices of the complete rows (observations of them). */
  size_t observations;               /**< Complete rows n. */
  size_t features;                   /**< Features p. */
  size_t n_components;               /**< Components k. */
  double* mean;                      /**< p training means. */
  double* centered;                  /**< n x p centred rows. */
  double* eigenvalues;               /**< p descending covariance eigenvalues (original units). */
  double* whitening;                 /**< p x k whitening matrix K. */
  double* whitened;                  /**< n x k whitened rows. */
  double* initial;                   /**< k x k initial directions after deflation. */
  double* rotation;                  /**< k x k sign-fixed orthonormal rows R. */
  double* sources;                   /**< n x k standardized sources. */
  double* unmixing;                  /**< k x p unmixing matrix. */
  double* mixing;                    /**< p x k mixing matrix. */
  double* kurtosis;                  /**< k population excess kurtoses. */
  size_t* iterations;                /**< k completed updates per component. */
  double* alignment_errors;          /**< k last angle changes. */
  bool* component_converged;         /**< k per-component stopping flags. */
  bool converged;                    /**< Whether every component converged. */
  double retained_variance_fraction; /**< Retained share of the scaled covariance trace. */
  double rank_threshold;             /**< Numerical covariance cutoff (original units). */
  size_t history_count;              /**< Completed updates over all components. */
  size_t* history_component;         /**< 1-based component of each update. */
  size_t* history_iteration;         /**< 1-based iteration of each update. */
  double* history_alignment;         /**< Angle change of each update. */
  double* history_update_norm;       /**< Raw update norm of each update. */
  double* history_directions;        /**< history_count x k directions after each update. */
} datamunge_stats_ICAResult;

/** @brief One inspectable fixed-point update (ICAFixedPointStep); arrays are caller buffers. */
typedef struct datamunge_stats_ICAFixedPointStep {
  double* raw_update;     /**< k projected, unnormalized entries. */
  double* direction;      /**< k unit entries. */
  double update_norm;     /**< Norm of raw_update. */
  double alignment_error; /**< max(0, 1 - |direction . w|). */
} datamunge_stats_ICAFixedPointStep;

/** @brief Releases the arrays of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_ICAResult_free(datamunge_stats_ICAResult* result);

/** @brief Validates the settings before any column is inspected.
 *  @return DATAMUNGE_INVALID_ARGUMENT for no features, zero components or iterations, tol
 *          outside (0, 1), or an unknown contrast. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_check(size_t features, const datamunge_stats_ICAOptions* options);

/** @brief Fits on the rows of the feature columns that have no null.
 *  @param values Per-feature value arrays (@p features of them, @p nrows each).
 *  @param valid Per-feature validity arrays (nonzero = present); NULL or a NULL entry means no nulls.
 *  @param features Number of features.
 *  @param nrows Rows per column.
 *  @param options Settings.
 *  @param out Receives the fit.
 *  @return datamunge_stats_ica_check() errors; DATAMUNGE_INVALID_ARGUMENT for too few rows,
 *          constant data, insufficient rank or nonfinite arithmetic; DATAMUNGE_RUNTIME_ERROR for
 *          a degenerate direction; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_fit(const double* const* values, const uint8_t* const* valid,
                                                         size_t features, size_t nrows,
                                                         const datamunge_stats_ICAOptions* options,
                                                         datamunge_stats_ICAResult* out);

/** @brief One validated population fixed-point update (ica_fixed_point_step).
 *  @param whitened n x k whitened rows (n >= 2).
 *  @param w k-vector of unit norm.
 *  @param nw Length of @p w.
 *  @param contrast "logcosh", "exp" or "cube".
 *  @param previous r x k orthonormal prior directions (r < k; 0 x 0 for none).
 *  @param out Receives the update (its two arrays must hold k entries).
 *  @return DATAMUNGE_INVALID_ARGUMENT for invalid shapes, values or contrast;
 *          DATAMUNGE_RUNTIME_ERROR for a zero update; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_fixed_point_step(datamunge_cmat_f64 whitened, const double* w,
                                                                      size_t nw, datamunge_text contrast,
                                                                      datamunge_cmat_f64 previous,
                                                                      datamunge_stats_ICAFixedPointStep* out);

/** @brief Source estimates of query columns: (x - mean) times the unmixing rows.
 *  @param values Per-feature value arrays.  @param valid Per-feature validity arrays (NULL: none).
 *  @param features p.  @param nrows m.  @param mean p means.  @param unmixing k x p.
 *  @param out Receives m x k scores.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a null ("ICA::transform: null feature") or nonfinite value. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_transform(const double* const* values, const uint8_t* const* valid,
                                                               size_t features, size_t nrows, const double* mean,
                                                               datamunge_cmat_f64 unmixing, datamunge_mat_f64 out);

/** @brief Original-unit rows mean + scores * mixing^T.
 *  @param scores m x k sources.  @param mean p means.  @param mixing p x k.
 *  @param out Receives m x p rows.
 *  @return DATAMUNGE_INVALID_ARGUMENT for a wrong component count or nonfinite values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_inverse_transform(datamunge_cmat_f64 scores, const double* mean,
                                                                       datamunge_cmat_f64 mixing, datamunge_mat_f64 out);

/** @brief Population mean and variance of every source column.
 *  @param sources n x k (n positive).  @param mean,variance Receive k values each.
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable moments. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_source_moments(datamunge_cmat_f64 sources, double* mean,
                                                                    double* variance);

/** @brief Fit diagnostics (ICA::diagnostics).
 *  @param whitened n x k.  @param sources n x k.  @param rotation k x k.  @param centered n x p.
 *  @param mixing p x k.
 *  @param out Receives whitening_error, source_covariance_error, rotation_error, reconstruction_rmse.
 *  @return DATAMUNGE_INVALID_ARGUMENT for unrepresentable values. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_diagnostics(datamunge_cmat_f64 whitened, datamunge_cmat_f64 sources,
                                                                 datamunge_cmat_f64 rotation, datamunge_cmat_f64 centered,
                                                                 datamunge_cmat_f64 mixing, double out[4]);

/** @brief Synthetic mixtures (ica_benchmark): t, k sources and k mixtures of n samples.
 *  @param n Samples (>= 2).  @param seed xoshiro256** seed.
 *  @param kind "independent", "gaussian", "waveforms" or "uniform".
 *  @param k Receives the source count (2 for "uniform", else 3).
 *  @param t Receives n sample indices.
 *  @param sources Receives k x n sources (room for 3 x n).
 *  @param mixtures Receives k x n mixtures (room for 3 x n).
 *  @return DATAMUNGE_INVALID_ARGUMENT for n < 2 or an unknown kind; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_benchmark(size_t n, uint64_t seed, datamunge_text kind, size_t* k,
                                                               double* t, double* sources, double* mixtures);

/** @brief Hungarian matching of recovered to reference sources by absolute correlation.
 *  @param reference n x k.  @param recovered n x k.
 *  @param component Receives k matched recovered columns (0-based).
 *  @param correlation,offset,multiplier Receive k values each.
 *  @return DATAMUNGE_INVALID_ARGUMENT for bad shapes, nonfinite values or a constant column;
 *          assignment errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_source_matches(datamunge_cmat_f64 reference,
                                                                    datamunge_cmat_f64 recovered, size_t* component,
                                                                    double* correlation, double* offset,
                                                                    double* multiplier);

/** @brief Sources on two components coloured by group (ICA::plot_sources).
 *  @param sources n x k.  @param component_x,component_y Components (< k).
 *  @param labels One group per row.  @param nlabels Number of labels (n).
 *  @return DATAMUNGE_OUT_OF_RANGE, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ica_plot_sources(datamunge_plot_PlotBuilder* p,
                                                                  datamunge_cmat_f64 sources, size_t component_x,
                                                                  size_t component_y, const datamunge_text* labels,
                                                                  size_t nlabels);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ICA_H */
