/** @file kalman_analysis.h
 *  @brief The Kalman-family study: demo data, the fixed linear/nonlinear models run through every
 *         native filter (KF + RTS, EKF, UKF, information, EnKF, PF, alpha-beta, alpha-beta-gamma),
 *         the one-dimensional captured step, and checked trajectory diagnostics.
 *
 *  The demo data draws its noise from MT19937 (32-bit) seeded 42 with
 *  datamunge_random_normal_scaled() (the C++ code used std::normal_distribution before the C port,
 *  so the noisy observations changed once). Trajectories are row-major: x is count x n and P is
 *  count x n x n.
 *
 *  C++: datamunge/filter/kalman_analysis.hpp (kalman_tiny_step, kalman_demo_data, kalman_family_study,
 *  kalman_demo_ukf, kalman_state_column, kalman_position_mse, kalman_min_eigenvalue2) wraps this API;
 *  kalman_capture_step() stays a C++ composition of KalmanFilter methods.
 */
#ifndef DATAMUNGE_FILTER_KALMAN_ANALYSIS_H
#define DATAMUNGE_FILTER_KALMAN_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/filter/alpha_beta_filter.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Number of linear and nonlinear demo steps. */
#define DATAMUNGE_FILTER_KALMAN_DEMO_STEPS 50
/** @brief Number of constant-acceleration demo steps. */
#define DATAMUNGE_FILTER_KALMAN_DEMO_ACCELERATION_STEPS 40

/** @brief Owned posterior trajectory; release with datamunge_filter_KalmanTrajectory_free(). */
typedef struct datamunge_filter_KalmanTrajectory {
  double* x;    /**< count x n states. */
  double* P;    /**< count x n x n covariances. */
  size_t count; /**< Number of posteriors. */
  size_t n;     /**< State dimension. */
} datamunge_filter_KalmanTrajectory;

/** @brief One scalar Kalman step: the state before prediction, after prediction and after correction. */
typedef struct datamunge_filter_KalmanScalarStage {
  double prior_x;     /**< State before prediction. */
  double prior_P;     /**< Variance before prediction. */
  double predicted_x; /**< State after prediction. */
  double predicted_P; /**< Variance after prediction. */
  double filtered_x;  /**< State after correction. */
  double filtered_P;  /**< Variance after correction. */
} datamunge_filter_KalmanScalarStage;

/** @brief Borrowed study data (C++ KalmanStudyData); measurement rows carry their own lengths. */
typedef struct datamunge_filter_KalmanStudyDataView {
  const double* const* linear_measurements;   /**< Position-only observation rows. */
  const size_t* linear_measurement_sizes;     /**< Their lengths (1 when valid). */
  size_t linear_measurement_count;            /**< Number of rows. */
  const double* linear_truth;                 /**< True positions. */
  size_t linear_truth_count;                  /**< Their count. */
  const double* const* nonlinear_measurements; /**< 2x + sin(x) observation rows. */
  const size_t* nonlinear_measurement_sizes;   /**< Their lengths. */
  size_t nonlinear_measurement_count;          /**< Number of rows. */
  const double* nonlinear_truth;               /**< True positions. */
  size_t nonlinear_truth_count;                /**< Their count. */
  const double* acceleration_measurements;     /**< Constant-acceleration positions. */
  size_t acceleration_measurement_count;       /**< Their count. */
  const double* acceleration_truth;            /**< True positions. */
  size_t acceleration_truth_count;             /**< Their count. */
} datamunge_filter_KalmanStudyDataView;

/** @brief Study controls (C++ KalmanStudyOptions). */
typedef struct datamunge_filter_KalmanStudyOptions {
  int ensemble_size;      /**< EnKF members, at least 2. Default 300. */
  int particle_count;     /**< PF particles, at least 2. Default 300. */
  double ukf_alpha;       /**< UKF sigma alpha. Default 1e-3. */
  size_t max_input_steps; /**< Ceiling on all input steps (0: off). Default 10000. */
  size_t max_population;  /**< Ceiling on EnKF + PF members (0: off). Default 100000. */
} datamunge_filter_KalmanStudyOptions;

/** @brief Owned study outputs; release with datamunge_filter_KalmanFamilyStudy_free(). */
typedef struct datamunge_filter_KalmanFamilyStudy {
  datamunge_filter_KalmanTrajectory filtered;    /**< Linear causal KF posteriors. */
  datamunge_filter_KalmanTrajectory smoothed;    /**< Linear RTS posteriors. */
  datamunge_filter_KalmanTrajectory ekf;         /**< Nonlinear EKF posteriors. */
  datamunge_filter_KalmanTrajectory ukf;         /**< Nonlinear UKF posteriors. */
  datamunge_filter_KalmanTrajectory information; /**< Linear information-filter posteriors. */
  datamunge_filter_KalmanTrajectory ensemble;    /**< Nonlinear EnKF posteriors (seed 7). */
  datamunge_filter_KalmanTrajectory particle;    /**< Nonlinear PF posteriors (seed 7). */
  datamunge_filter_AlphaBetaState* alpha_beta;   /**< Alpha-beta (.5, .3, dt 1) states over the linear input. */
  size_t alpha_beta_count;                       /**< Their count. */
  datamunge_filter_AlphaBetaGammaState* alpha_beta_gamma; /**< Alpha-beta-gamma (.5, .1, .01, dt 1) states. */
  size_t alpha_beta_gamma_count;                          /**< Their count. */
} datamunge_filter_KalmanFamilyStudy;

/** @brief Releases a trajectory's arrays and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_KalmanTrajectory_free(datamunge_filter_KalmanTrajectory* trajectory);

/** @brief Releases a study's arrays and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_filter_KalmanFamilyStudy_free(datamunge_filter_KalmanFamilyStudy* study);

/** @brief The documented defaults {300, 300, 1e-3, 10000, 100000}. */
DATAMUNGE_C_API datamunge_filter_KalmanStudyOptions datamunge_filter_KalmanStudyOptions_default(void);

/** @brief One step of the scalar filter F = H = Q = 1, R = 3, x0 = 0, P0 = 4 with measurement 2.
 *  @param out Receives the stages (prior 0/4, predicted 0/5, filtered 1.25/1.875).
 *  @return DATAMUNGE_OK or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_tiny_step(datamunge_filter_KalmanScalarStage* out);

/** @brief The demo observations and truths: linear positions 2, 4, ..., 100 with N(0, 2^2) noise, the same
 *         positions through 2x + sin(x) with N(0, 0.5^2) noise (same stream continued), and noiseless
 *         constant-acceleration positions.
 *  @param linear_measurements, linear_truth, nonlinear_measurements, nonlinear_truth Caller buffers of
 *         DATAMUNGE_FILTER_KALMAN_DEMO_STEPS values.
 *  @param acceleration_measurements, acceleration_truth Caller buffers of
 *         DATAMUNGE_FILTER_KALMAN_DEMO_ACCELERATION_STEPS values.
 *  @return DATAMUNGE_OK. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_demo_data(double* linear_measurements, double* linear_truth,
                                                                   double* nonlinear_measurements,
                                                                   double* nonlinear_truth,
                                                                   double* acceleration_measurements,
                                                                   double* acceleration_truth);

/** @brief The nonlinear UKF run (transition [[1, 1], [0, 1]], sensor 2x + sin(x), Q = 0.01 I, R = 0.25,
 *         x0 = 0, P0 = 100 I).
 *  @param data Study data (only the nonlinear part is used).  @param alpha Sigma alpha.
 *  @param max_steps Step ceiling (0: off).  @param out Receives the trajectory.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("study sequence shape", "study finite scalar sequence",
 *          "study representable sigma scale"); DATAMUNGE_LENGTH_ERROR ("study complete UKF steps");
 *          DATAMUNGE_OVERFLOW ("study nonfinite state", "study nonfinite covariance"); filter errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_demo_ukf(const datamunge_filter_KalmanStudyDataView* data,
                                                                  double alpha, size_t max_steps,
                                                                  datamunge_filter_KalmanTrajectory* out);

/** @brief Runs the whole family on the study models after validating every input and the admission limits.
 *  @param data Study data.  @param options Controls.  @param out Receives the outputs.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("study sequence shape", "study finite scalar sequence",
 *          "study acceleration shape", "study acceleration finite", "study representable sigma scale",
 *          "study populations"); DATAMUNGE_LENGTH_ERROR ("study complete step overflow", "study complete
 *          admission"); DATAMUNGE_OVERFLOW (nonfinite outputs); filter errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_family_study(const datamunge_filter_KalmanStudyDataView* data,
                                                                      const datamunge_filter_KalmanStudyOptions* options,
                                                                      datamunge_filter_KalmanFamilyStudy* out);

/** @brief One coordinate of each state.
 *  @param states State vectors.  @param sizes Their lengths.  @param count Number of states.
 *  @param coordinate The coordinate.  @param out Caller buffer of @p count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("study state coordinate") for a missing or nonfinite value. */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_state_column(const double* const* states, const size_t* sizes,
                                                                      size_t count, size_t coordinate, double* out);

/** @brief Long double mean squared error of coordinate 0 against @p truth.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("study MSE shape", "study MSE finite");
 *          DATAMUNGE_OVERFLOW ("study MSE overflow"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_position_mse(const double* const* states, const size_t* sizes,
                                                                      size_t count, const double* truth,
                                                                      size_t truth_count, long double* out);

/** @brief Smaller eigenvalue of the symmetric part of a 2 x 2 matrix, in long double.
 *  @param rows Matrix rows.  @param row_sizes Their lengths.  @param row_count Number of rows.
 *  @param out Receives the eigenvalue.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("study two-state covariance shape", "study covariance
 *          finite"); DATAMUNGE_OVERFLOW ("study covariance diagnostic"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_kalman_min_eigenvalue2(const double* const* rows,
                                                                         const size_t* row_sizes, size_t row_count,
                                                                         long double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_KALMAN_ANALYSIS_H */
