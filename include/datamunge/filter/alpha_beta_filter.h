/** @file alpha_beta_filter.h
 *  @brief Constant-gain alpha-beta (g-h) and alpha-beta-gamma (g-h-k) trackers.
 *
 *  The filters are plain value structs: initialise one with its `_init` function (which
 *  validates the gains), then feed measurements with `_update` or `_filter`. Copy a struct to
 *  fork its state.
 *
 *  C++: datamunge/filter/alpha_beta_filter.hpp wraps this API (AlphaBetaFilter,
 *  AlphaBetaGammaFilter).
 */
#ifndef DATAMUNGE_FILTER_ALPHA_BETA_FILTER_H
#define DATAMUNGE_FILTER_ALPHA_BETA_FILTER_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Position/velocity estimate after one alpha-beta step. */
typedef struct datamunge_filter_AlphaBetaState {
  double position; /**< Position estimate. */
  double velocity; /**< Velocity estimate. */
} datamunge_filter_AlphaBetaState;

/** @brief Alpha-beta filter state and gains. */
typedef struct datamunge_filter_AlphaBetaFilter {
  double alpha; /**< Position-correction gain in (0, 1). */
  double beta;  /**< Positive velocity-correction gain. */
  double dt;    /**< Positive time step between measurements. */
  double x;     /**< Current position estimate. */
  double v;     /**< Current velocity estimate. */
} datamunge_filter_AlphaBetaFilter;

/** @brief Initialises @p self with the gains and initial state (fields are set before validation).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("AlphaBetaFilter: alpha must be in (0, 1)",
 *          "AlphaBetaFilter: beta must be positive", "AlphaBetaFilter: dt must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_AlphaBetaFilter_init(datamunge_filter_AlphaBetaFilter* self,
                                                                       double alpha, double beta, double dt,
                                                                       double x0, double v0);

/** @brief Predicts x + v dt, then corrects toward @p z: x += alpha r, v += (beta / dt) r. */
DATAMUNGE_C_API void datamunge_filter_AlphaBetaFilter_update(datamunge_filter_AlphaBetaFilter* self, double z);

/** @brief Runs update() over @p n measurements, writing each state to @p out (caller buffer of n). */
DATAMUNGE_C_API void datamunge_filter_AlphaBetaFilter_filter(datamunge_filter_AlphaBetaFilter* self,
                                                             const double* measurements, size_t n,
                                                             datamunge_filter_AlphaBetaState* out);

/** @brief Position/velocity/acceleration estimate after one alpha-beta-gamma step. */
typedef struct datamunge_filter_AlphaBetaGammaState {
  double position;     /**< Position estimate. */
  double velocity;     /**< Velocity estimate. */
  double acceleration; /**< Acceleration estimate. */
} datamunge_filter_AlphaBetaGammaState;

/** @brief Alpha-beta-gamma filter state and gains. */
typedef struct datamunge_filter_AlphaBetaGammaFilter {
  double alpha; /**< Position-correction gain in (0, 1). */
  double beta;  /**< Positive velocity-correction gain. */
  double gamma; /**< Positive acceleration-correction gain. */
  double dt;    /**< Positive time step between measurements. */
  double x;     /**< Current position estimate. */
  double v;     /**< Current velocity estimate. */
  double a;     /**< Current acceleration estimate. */
} datamunge_filter_AlphaBetaGammaFilter;

/** @brief Initialises @p self with the gains and initial state (fields are set before validation).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("AlphaBetaGammaFilter: alpha must be in
 *          (0, 1)", "...: beta must be positive", "...: gamma must be positive", "...: dt must be
 *          positive"). */
DATAMUNGE_C_API datamunge_status datamunge_filter_AlphaBetaGammaFilter_init(
    datamunge_filter_AlphaBetaGammaFilter* self, double alpha, double beta, double gamma, double dt, double x0,
    double v0, double a0);

/** @brief Constant-acceleration predict, then correct position, velocity and acceleration toward @p z. */
DATAMUNGE_C_API void datamunge_filter_AlphaBetaGammaFilter_update(datamunge_filter_AlphaBetaGammaFilter* self,
                                                                  double z);

/** @brief Runs update() over @p n measurements, writing each state to @p out (caller buffer of n). */
DATAMUNGE_C_API void datamunge_filter_AlphaBetaGammaFilter_filter(datamunge_filter_AlphaBetaGammaFilter* self,
                                                                  const double* measurements, size_t n,
                                                                  datamunge_filter_AlphaBetaGammaState* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_FILTER_ALPHA_BETA_FILTER_H */
