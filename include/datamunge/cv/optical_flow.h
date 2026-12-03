/** @file optical_flow.h
 *  @brief Sparse single-level Lucas-Kanade optical flow between two 8-bit frames.
 *
 *  C++: datamunge/cv/optical_flow.hpp (FlowVector, lucas_kanade_optical_flow) wraps this API
 *  inline.
 *
 *  Reference: B. D. Lucas and T. Kanade (1981), An iterative image registration technique with
 *  an application to stereo vision, IJCAI, 674-679.
 */
#ifndef DATAMUNGE_CV_OPTICAL_FLOW_H
#define DATAMUNGE_CV_OPTICAL_FLOW_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Estimated motion of one point (C++ FlowVector). */
typedef struct datamunge_cv_FlowVector {
  double dx; /**< Horizontal displacement. */
  double dy; /**< Vertical displacement. */
  int valid; /**< 1 when solved; 0 near the border or for |det| < 1e-6 (dx = dy = 0). */
} datamunge_cv_FlowVector;

/** @brief Lucas-Kanade flow: Sobel gradients of @p prev (divided by 8, clamp-to-edge) and the
 *         temporal difference next - prev, accumulated over a (2 window_radius + 1)^2 window and
 *         solved by Cramer's rule.
 *  @param prev First frame.  @param next Second frame (same size).
 *  @param points 2 * @p count ints: (x, y) of each tracked point.  @param count Point count.
 *  @param window_radius Window half-size.  @param out Receives @p count flow vectors.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("lucas_kanade_optical_flow: prev and next
 *          must have the same dimensions"); a luma error; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_lucas_kanade_optical_flow(datamunge_image_ImageRef prev,
                                                                        datamunge_image_ImageRef next,
                                                                        const int* points, size_t count,
                                                                        int window_radius,
                                                                        datamunge_cv_FlowVector* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_OPTICAL_FLOW_H */
