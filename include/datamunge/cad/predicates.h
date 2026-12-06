// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file predicates.h
 *  @brief Filtered CAD determinant signs with exact floating-point expansions.
 *
 *  Predicates use binary64 round-to-nearest arithmetic with individually rounded
 *  operations. Input ranges must keep intermediate arithmetic within binary64's range.
 */
#ifndef DATAMUNGE_CAD_C_PREDICATES_H
#define DATAMUNGE_CAD_C_PREDICATES_H

#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Computes the orientation of three 2D points.
 *  @param a First point with two coordinates.
 *  @param b Second point with two coordinates.
 *  @param c Third point with two coordinates.
 *  @param sign Receives +1 for counterclockwise, -1 for clockwise, or 0 for collinear.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @par Example
 *  @code
 *  const double a[] = {0, 0}, b[] = {1, 0}, c[] = {0, 1};
 *  int sign;
 *  datamunge_cad_orient2d(a, b, c, &sign); // sign is +1
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status
datamunge_cad_orient2d(const double* a, const double* b, const double* c, int* sign);

/** @brief Computes the orientation of four 3D points.
 *  @param a First point with three coordinates.
 *  @param b Second point with three coordinates.
 *  @param c Third point with three coordinates.
 *  @param d Fourth point with three coordinates.
 *  @param sign Receives +1 when d lies below oriented abc, -1 when above, or 0 for coplanar.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @see datamunge_cad_orient2d()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_orient3d(
    const double* a,
    const double* b,
    const double* c,
    const double* d,
    int*          sign);

/** @brief Tests a point against the circle of three oriented 2D points.
 *  @param a First point on the circle.
 *  @param b Second point on the circle.
 *  @param c Third point on the circle.
 *  @param d Query point.
 *  @param sign Receives +1 inside, -1 outside, or 0 on the circle if abc is counterclockwise.
 *              Signs reverse if abc is clockwise.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @see datamunge_cad_orient2d()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_in_circle(
    const double* a,
    const double* b,
    const double* c,
    const double* d,
    int*          sign);

/** @brief Tests a point against the sphere of four oriented 3D points.
 *  @param a First point on the sphere.
 *  @param b Second point on the sphere.
 *  @param c Third point on the sphere.
 *  @param d Fourth point on the sphere.
 *  @param e Query point.
 *  @param sign Receives +1 inside, -1 outside, or 0 on the sphere if abcd has positive
 *              orientation. Signs reverse for negative orientation.
 *  @return DATAMUNGE_OK or an argument or allocation error.
 *  @see datamunge_cad_orient3d()
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_in_sphere(
    const double* a,
    const double* b,
    const double* c,
    const double* d,
    const double* e,
    int*          sign);

/** @brief Checks the floating-point primitives and exactly degenerate cases.
 *  @return Nonzero when every self-test passes.
 */
DATAMUNGE_C_API int datamunge_cad_predicates_self_test(void);

/** @brief Borrowed non-overlapping, increasing-magnitude nonzero components. Zero is empty. */
typedef struct datamunge_cad_ExpansionView {
  const double* data;  /**< Borrowed component array, or NULL when empty. */
  size_t        count; /**< Number of components. */
} datamunge_cad_ExpansionView;

/** @brief Owned expansion components. Release data with datamunge_free(). */
typedef struct datamunge_cad_Expansion {
  double* data;  /**< Allocated component array, or NULL when empty. */
  size_t  count; /**< Number of components. */
} datamunge_cad_Expansion;

/** @brief Adds two expansions exactly.
 *  @param a First expansion.
 *  @param b Second expansion.
 *  @param out Receives an owned expansion. Failure leaves it untouched.
 *  @return DATAMUNGE_OK or an argument, size, or allocation error.
 *  @par Example
 *  @code
 *  const double large = 0x1p60, small = 1;
 *  datamunge_cad_Expansion sum = {0};
 *  if (datamunge_cad_expansion_add((datamunge_cad_ExpansionView){&large, 1},
 *          (datamunge_cad_ExpansionView){&small, 1}, &sum) == DATAMUNGE_OK) {
 *    datamunge_free(sum.data);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_cad_expansion_add(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out);

/** @brief Subtracts b from a exactly. Output ownership follows datamunge_cad_expansion_add(). */
DATAMUNGE_C_API datamunge_status datamunge_cad_expansion_subtract(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out);

/** @brief Multiplies two expansions exactly. Output ownership follows
 * datamunge_cad_expansion_add(). */
DATAMUNGE_C_API datamunge_status datamunge_cad_expansion_multiply(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out);

/** @brief Negates an expansion exactly. Output ownership follows datamunge_cad_expansion_add(). */
DATAMUNGE_C_API datamunge_status
datamunge_cad_expansion_negate(datamunge_cad_ExpansionView value, datamunge_cad_Expansion* out);

/** @brief Returns the exact sign of an expansion from its largest component. */
DATAMUNGE_C_API int datamunge_cad_expansion_sign(datamunge_cad_ExpansionView value);

/** @brief Estimates an expansion's value by summing components from smallest to largest. */
DATAMUNGE_C_API double datamunge_cad_expansion_estimate(datamunge_cad_ExpansionView value);

DATAMUNGE_C_END
#endif
