/** @file icp.h
 *  @brief Planar point-to-point iterative closest point (Besl and McKay 1992) with checked arithmetic.
 *
 *  Each iteration matches every working point to its first nearest target (brute force), solves
 *  the closed-form planar rigid update (atan2 of the cross/dot sums about the centroids), applies
 *  it, and stops when consecutive pre-update RMSE values differ by less than the tolerance.
 *
 *  C++: datamunge/geometry/icp.hpp wraps this API.
 */
#ifndef DATAMUNGE_GEOMETRY_ICP_H
#define DATAMUNGE_GEOMETRY_ICP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/geometry/point2d.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Accumulated pose. */
typedef struct datamunge_geometry_IcpResult {
  double angle;                           /**< Accumulated angle in radians. */
  datamunge_geometry_Point2D translation; /**< Accumulated translation. */
  int iterations;                         /**< Completed updates. */
  double rmse;                            /**< Final directed nearest-target RMSE. */
} datamunge_geometry_IcpResult;

/** @brief Termination reason. */
typedef enum datamunge_geometry_IcpStop {
  DATAMUNGE_GEOMETRY_ICP_EMPTY_CLOUD = 0,       /**< An input cloud is empty. */
  DATAMUNGE_GEOMETRY_ICP_ITERATION_LIMIT = 1,   /**< Update budget exhausted. */
  DATAMUNGE_GEOMETRY_ICP_PRE_UPDATE_PLATEAU = 2 /**< Pre-update RMSE change below the tolerance. */
} datamunge_geometry_IcpStop;

/** @brief Input and history policies; zero disables (C++ defaults 1000000 each). */
typedef struct datamunge_geometry_IcpOptions {
  size_t max_points;          /**< Source plus target point cap. */
  size_t max_history_entries; /**< Step units (1 + 5n per step) cap. */
} datamunge_geometry_IcpOptions;

/** @brief Work counters. */
typedef struct datamunge_geometry_IcpWork {
  size_t distance_evaluations;            /**< Squared distances in pre-update searches. */
  size_t point_updates;                   /**< Working-point updates. */
  size_t diagnostic_distance_evaluations; /**< Extra squared distances for observations. */
} datamunge_geometry_IcpWork;

/** @brief One update (trace only); arrays have the source size. */
typedef struct datamunge_geometry_IcpStep {
  datamunge_geometry_Point2D* before;                 /**< Working points before the update. */
  size_t* target_indices;                             /**< Matched target per point. */
  datamunge_geometry_Point2D* after;                  /**< Working points after the update. */
  double pre_rmse;                                    /**< RMSE before the update. */
  double post_fixed_rmse;                             /**< RMSE after, against the frozen matches. */
  double post_nearest_rmse;                           /**< RMSE after, against new nearest targets. */
  double incremental_angle;                           /**< Solved angle. */
  datamunge_geometry_Point2D incremental_translation; /**< Solved translation. */
  datamunge_geometry_IcpResult pose;                  /**< Accumulated pose at this step. */
} datamunge_geometry_IcpStep;

/** @brief Result and final cloud. Release with datamunge_geometry_IcpRun_free(). */
typedef struct datamunge_geometry_IcpRun {
  datamunge_geometry_IcpResult result; /**< Pose and final RMSE. */
  datamunge_geometry_Point2D* aligned; /**< Final working points (source size). */
  size_t aligned_count;                /**< Number of aligned points. */
  datamunge_geometry_IcpStop stop;     /**< Termination reason. */
  datamunge_geometry_IcpWork work;     /**< Counters. */
} datamunge_geometry_IcpRun;

/** @brief Run plus steps. Release with datamunge_geometry_IcpTrace_free(). */
typedef struct datamunge_geometry_IcpTrace {
  datamunge_geometry_IcpRun run;     /**< Result. */
  datamunge_geometry_IcpStep* steps; /**< Updates in order. */
  size_t step_count;                 /**< Number of steps. */
  size_t point_count;                /**< Source size (array length of each step). */
} datamunge_geometry_IcpTrace;

/** @brief Runs ICP aligning @p source to @p target.
 *  @param source Source cloud.  @param ns Its size.  @param target Target cloud.  @param nt Its size.
 *  @param max_iters Update budget (>= 0).  @param tol Finite nonnegative strict tolerance.
 *  @param options Policies (NULL disables both caps).  @param out Receives the run (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ICP budget/tolerance", "ICP finite points
 *          required"); DATAMUNGE_LENGTH_ERROR ("ICP input count", "ICP complete point cap", "ICP work
 *          count"); DATAMUNGE_OVERFLOW ("ICP nonfinite arithmetic"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_geometry_icp_run(const datamunge_geometry_Point2D* source, size_t ns,
                                                            const datamunge_geometry_Point2D* target, size_t nt,
                                                            int max_iters, double tol,
                                                            const datamunge_geometry_IcpOptions* options,
                                                            datamunge_geometry_IcpRun* out);

/** @brief Runs ICP and records every update.
 *  @return As datamunge_geometry_icp_run(), plus DATAMUNGE_LENGTH_ERROR ("ICP history dimensions",
 *          "ICP complete history cap"). */
DATAMUNGE_C_API datamunge_status datamunge_geometry_icp_trace(const datamunge_geometry_Point2D* source, size_t ns,
                                                              const datamunge_geometry_Point2D* target, size_t nt,
                                                              int max_iters, double tol,
                                                              const datamunge_geometry_IcpOptions* options,
                                                              datamunge_geometry_IcpTrace* out);

/** @brief Releases the arrays of @p run (NULL allowed) and zeroes them. */
DATAMUNGE_C_API void datamunge_geometry_IcpRun_free(datamunge_geometry_IcpRun* run);

/** @brief Releases everything @p trace owns (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_geometry_IcpTrace_free(datamunge_geometry_IcpTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_GEOMETRY_ICP_H */
