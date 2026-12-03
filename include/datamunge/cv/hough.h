/** @file hough.h
 *  @brief Hough transforms over 8-bit images: (rho, theta) lines with per-cell non-maximum
 *         suppression and gradient-guided circles, plus clipping a line to an image.
 *
 *  Detections are returned sorted by descending votes with a stable merge sort (equal votes
 *  keep accumulator scan order).
 *
 *  C++: datamunge/cv/hough.hpp (HoughLine, line_endpoints, hough_lines, HoughCircle,
 *  hough_circles) wraps this API inline.
 *
 *  Reference: R. O. Duda and P. E. Hart (1972), Use of the Hough transformation to detect lines
 *  and curves in pictures, Communications of the ACM 15(1), 11-15.
 */
#ifndef DATAMUNGE_CV_HOUGH_H
#define DATAMUNGE_CV_HOUGH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/image/color.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief An infinite line x cos(theta) + y sin(theta) = rho (C++ HoughLine, same layout). */
typedef struct datamunge_cv_HoughLine {
  double rho;   /**< Signed distance from the origin. */
  double theta; /**< Normal angle in radians. */
  int votes;    /**< Accumulator votes. */
} datamunge_cv_HoughLine;

/** @brief A detected circle (C++ HoughCircle, same layout). */
typedef struct datamunge_cv_HoughCircle {
  int cx;     /**< Centre column. */
  int cy;     /**< Centre row. */
  int radius; /**< Radius in pixels. */
  int votes;  /**< Accumulator votes. */
} datamunge_cv_HoughCircle;

/** @brief First and last of the border crossings of @p line with an image_width x image_height
 *         image (left/right borders first, then top/bottom), rounded with lround.
 *  @param line The line.  @param image_width Columns.  @param image_height Rows.
 *  @param p1 Receives (x, y) of the first hit.  @param p2 Receives (x, y) of the last hit.
 *  @return 1 when at least two crossings exist, else 0 (outputs untouched). */
DATAMUNGE_C_API int datamunge_cv_line_endpoints(datamunge_cv_HoughLine line, int image_width, int image_height,
                                                int p1[2], int p2[2]);

/** @brief Standard Hough line transform: luma >= edge_threshold pixels vote over 180 angles
 *         and every-pixel rho; cells with at least min_votes that no neighbour in a
 *         (2 nms_radius + 1) window exceeds are returned.
 *  @param out Receives the lines (datamunge_free).  @param count Receives their number.
 *  @return DATAMUNGE_OK, a luma error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_hough_lines(datamunge_image_ImageRef img, int edge_threshold,
                                                          int min_votes, int nms_radius, datamunge_cv_HoughLine** out,
                                                          size_t* count);

/** @brief Gradient-guided Hough circle transform with one 2D accumulator per radius.
 *  @param out Receives the circles (datamunge_free).  @param count Receives their number.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hough_circles: require 0 < min_radius <=
 *          max_radius"); a luma error; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_cv_hough_circles(datamunge_image_ImageRef img, int min_radius,
                                                            int max_radius, double gradient_threshold, int min_votes,
                                                            int nms_radius, datamunge_cv_HoughCircle** out,
                                                            size_t* count);

DATAMUNGE_C_END

#endif /* DATAMUNGE_CV_HOUGH_H */
