// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file math.c
 *  @brief Native CAD geometry, dense linear systems, bracketed solvers, and scalar quadrature.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/cad/math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "../base/platform/thread.h"
#include "math_impl.h"

/** @brief Chooses the first operand when the ordering is tied or unordered. */
static double minimum(double a, double b) {
  return b < a ? b : a;
}

/** @brief Chooses the first operand when the ordering is tied or unordered. */
static double maximum(double a, double b) {
  return a < b ? b : a;
}

/** @brief Returns one component of a 3D vector. */
static double component(datamunge_cad_Vec3d value, size_t index) {
  return index == 0 ? value.x : index == 1 ? value.y : value.z;
}

/** @brief A 4 by 4 identity matrix. */
static datamunge_cad_Mat4d identity4(void) {
  return (datamunge_cad_Mat4d){{{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}}};
}

/** @brief Exchanges two double values without arithmetic. */
static void swap(double* a, double* b) {
  const double temporary = *a;
  *a                     = *b;
  *b                     = temporary;
}

datamunge_cad_Vec3d datamunge_cad_Vec3d_any_perpendicular(datamunge_cad_Vec3d self) {
  // Cross with whichever world axis this vector leans on least: the
  // resulting cross product then has the largest magnitude available,
  // which is exactly the well-conditioned choice.
  const double        ax   = fabs(self.x);
  const double        ay   = fabs(self.y);
  const double        az   = fabs(self.z);
  datamunge_cad_Vec3d axis = (datamunge_cad_Vec3d){0.0, 0.0, 1.0};
  if (ax <= ay && ax <= az) {
    axis = (datamunge_cad_Vec3d){1.0, 0.0, 0.0};
  } else if (ay <= az) {
    axis = (datamunge_cad_Vec3d){0.0, 1.0, 0.0};
  }
  return datamunge_cad_Vec3d_normalized(datamunge_cad_Vec3d_cross(self, axis));
}

datamunge_cad_Interval datamunge_cad_Interval_multiply(
    datamunge_cad_Interval self,
    datamunge_cad_Interval o) {
  // The four corner products: a sign-case analysis would be faster but
  // has eight branches and is a well-known source of off-by-one-case
  // bugs, and this is never the bottleneck.
  const double p0 = self.lo * o.lo;
  const double p1 = self.lo * o.hi;
  const double p2 = self.hi * o.lo;
  const double p3 = self.hi * o.hi;
  return (datamunge_cad_Interval){minimum(minimum(p0, p1), minimum(p2, p3)),
                                  maximum(maximum(p0, p1), maximum(p2, p3))};
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_zero(void) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = 0.0;
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_from_columns(
    datamunge_cad_Vec3d c0,
    datamunge_cad_Vec3d c1,
    datamunge_cad_Vec3d c2) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i) {
    r.m[i][0] = component(c0, i);
    r.m[i][1] = component(c1, i);
    r.m[i][2] = component(c2, i);
  }
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_from_rows(
    datamunge_cad_Vec3d r0,
    datamunge_cad_Vec3d r1,
    datamunge_cad_Vec3d r2) {
  datamunge_cad_Mat3d r;
  for (size_t j = 0; j < 3; ++j) {
    r.m[0][j] = component(r0, j);
    r.m[1][j] = component(r1, j);
    r.m[2][j] = component(r2, j);
  }
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_rotation(datamunge_cad_Vec3d axis, double angle) {
  const datamunge_cad_Vec3d u = datamunge_cad_Vec3d_normalized(axis);
  const double              c = cos(angle);
  const double              s = sin(angle);
  const double              t = 1.0 - c;
  datamunge_cad_Mat3d       r;
  r.m[0][0] = t * u.x * u.x + c;
  r.m[0][1] = t * u.x * u.y - s * u.z;
  r.m[0][2] = t * u.x * u.z + s * u.y;
  r.m[1][0] = t * u.x * u.y + s * u.z;
  r.m[1][1] = t * u.y * u.y + c;
  r.m[1][2] = t * u.y * u.z - s * u.x;
  r.m[2][0] = t * u.x * u.z - s * u.y;
  r.m[2][1] = t * u.y * u.z + s * u.x;
  r.m[2][2] = t * u.z * u.z + c;
  return r;
}

datamunge_cad_Vec3d datamunge_cad_Mat3d_multiply_vector(
    datamunge_cad_Mat3d self,
    datamunge_cad_Vec3d v) {
  return (datamunge_cad_Vec3d){self.m[0][0] * v.x + self.m[0][1] * v.y + self.m[0][2] * v.z,
                               self.m[1][0] * v.x + self.m[1][1] * v.y + self.m[1][2] * v.z,
                               self.m[2][0] * v.x + self.m[2][1] * v.y + self.m[2][2] * v.z};
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_multiply(datamunge_cad_Mat3d self, datamunge_cad_Mat3d o) {
  datamunge_cad_Mat3d r = datamunge_cad_Mat3d_zero();
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      for (size_t k = 0; k < 3; ++k)
        r.m[i][j] += self.m[i][k] * o.m[k][j];
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_add(datamunge_cad_Mat3d self, datamunge_cad_Mat3d o) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = self.m[i][j] + o.m[i][j];
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_scale(datamunge_cad_Mat3d self, double s) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = self.m[i][j] * s;
  return r;
}

double datamunge_cad_Mat3d_determinant(datamunge_cad_Mat3d self) {
  return self.m[0][0] * (self.m[1][1] * self.m[2][2] - self.m[1][2] * self.m[2][1]) -
         self.m[0][1] * (self.m[1][0] * self.m[2][2] - self.m[1][2] * self.m[2][0]) +
         self.m[0][2] * (self.m[1][0] * self.m[2][1] - self.m[1][1] * self.m[2][0]);
}

datamunge_cad_Mat3d datamunge_cad_Mat3d_transpose(datamunge_cad_Mat3d self) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = self.m[j][i];
  return r;
}

int datamunge_cad_Mat3d_inverse(
    datamunge_cad_Mat3d  self,
    datamunge_cad_Mat3d* out,
    double               tolerance) {
  if (!out)
    return 0;
  const double det = datamunge_cad_Mat3d_determinant(self);
  if (fabs(det) <= tolerance)
    return 0;
  const double        inv_det = 1.0 / det;
  datamunge_cad_Mat3d r;
  r.m[0][0] = (self.m[1][1] * self.m[2][2] - self.m[1][2] * self.m[2][1]) * inv_det;
  r.m[0][1] = (self.m[0][2] * self.m[2][1] - self.m[0][1] * self.m[2][2]) * inv_det;
  r.m[0][2] = (self.m[0][1] * self.m[1][2] - self.m[0][2] * self.m[1][1]) * inv_det;
  r.m[1][0] = (self.m[1][2] * self.m[2][0] - self.m[1][0] * self.m[2][2]) * inv_det;
  r.m[1][1] = (self.m[0][0] * self.m[2][2] - self.m[0][2] * self.m[2][0]) * inv_det;
  r.m[1][2] = (self.m[0][2] * self.m[1][0] - self.m[0][0] * self.m[1][2]) * inv_det;
  r.m[2][0] = (self.m[1][0] * self.m[2][1] - self.m[1][1] * self.m[2][0]) * inv_det;
  r.m[2][1] = (self.m[0][1] * self.m[2][0] - self.m[0][0] * self.m[2][1]) * inv_det;
  r.m[2][2] = (self.m[0][0] * self.m[1][1] - self.m[0][1] * self.m[1][0]) * inv_det;
  *out      = r;
  return 1;
}

int datamunge_cad_Mat3d_solve(
    datamunge_cad_Mat3d  self,
    datamunge_cad_Vec3d  b,
    datamunge_cad_Vec3d* out,
    double               tolerance) {
  if (!out)
    return 0;
  datamunge_cad_Mat3d inv;
  if (!datamunge_cad_Mat3d_inverse(self, &inv, tolerance))
    return 0;
  *out = datamunge_cad_Mat3d_multiply_vector(inv, b);
  return 1;
}

datamunge_cad_Mat4d datamunge_cad_Mat4d_translation(datamunge_cad_Vec3d t) {
  datamunge_cad_Mat4d r = identity4();
  r.m[0][3]             = t.x;
  r.m[1][3]             = t.y;
  r.m[2][3]             = t.z;
  return r;
}

datamunge_cad_Mat4d datamunge_cad_Mat4d_scaling(datamunge_cad_Vec3d s) {
  datamunge_cad_Mat4d r = identity4();
  r.m[0][0]             = s.x;
  r.m[1][1]             = s.y;
  r.m[2][2]             = s.z;
  return r;
}

datamunge_cad_Mat4d datamunge_cad_Mat4d_rotation(datamunge_cad_Vec3d axis, double angle) {
  const datamunge_cad_Mat3d rot = datamunge_cad_Mat3d_rotation(axis, angle);
  datamunge_cad_Mat4d       r   = identity4();
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = rot.m[i][j];
  return r;
}

datamunge_cad_Mat4d datamunge_cad_Mat4d_frame(
    datamunge_cad_Vec3d origin,
    datamunge_cad_Vec3d z_axis,
    datamunge_cad_Vec3d x_axis) {
  // STEP's AXIS2_PLACEMENT_3D semantics exactly: the axis (z) is
  // authoritative, the ref_direction (x) is only a hint for where zero
  // parameter lies and is projected perpendicular to z rather than
  // being trusted to already be so. Files in the wild routinely carry
  // an x that is a degree or two off, and a kernel that assumes
  // orthonormality produces a subtly sheared placement from them.
  const datamunge_cad_Vec3d z = datamunge_cad_Vec3d_normalized(z_axis);
  datamunge_cad_Vec3d       x = datamunge_cad_Vec3d_subtract(
      x_axis, datamunge_cad_Vec3d_scale(z, datamunge_cad_Vec3d_dot(z, x_axis)));
  if (datamunge_cad_Vec3d_length_squared(x) <= DBL_EPSILON) {
    x = datamunge_cad_Vec3d_any_perpendicular(z);
  } else {
    x = datamunge_cad_Vec3d_normalized(x);
  }
  const datamunge_cad_Vec3d y = datamunge_cad_Vec3d_cross(z, x);
  datamunge_cad_Mat4d       r = identity4();
  for (size_t i = 0; i < 3; ++i) {
    r.m[i][0] = component(x, i);
    r.m[i][1] = component(y, i);
    r.m[i][2] = component(z, i);
    r.m[i][3] = component(origin, i);
  }
  return r;
}

datamunge_cad_Mat3d datamunge_cad_Mat4d_linear_part(datamunge_cad_Mat4d self) {
  datamunge_cad_Mat3d r;
  for (size_t i = 0; i < 3; ++i)
    for (size_t j = 0; j < 3; ++j)
      r.m[i][j] = self.m[i][j];
  return r;
}

datamunge_cad_Mat4d datamunge_cad_Mat4d_multiply(
    const datamunge_cad_Mat4d a,
    const datamunge_cad_Mat4d b) {
  datamunge_cad_Mat4d result;
  multiply_transform(a.m, b.m, result.m);
  return result;
}

datamunge_cad_Vec3d datamunge_cad_Mat4d_transform_point(
    const datamunge_cad_Mat4d a,
    datamunge_cad_Vec3d       p) {
  return transform_point(a.m, p);
}

datamunge_cad_Vec3d datamunge_cad_Mat4d_transform_vector(
    const datamunge_cad_Mat4d a,
    datamunge_cad_Vec3d       v) {
  return transform_vector(a.m, v);
}

datamunge_cad_Vec3d datamunge_cad_Mat4d_transform_normal(
    datamunge_cad_Mat4d self,
    datamunge_cad_Vec3d n) {
  datamunge_cad_Mat3d inv;
  if (!datamunge_cad_Mat3d_inverse(
          datamunge_cad_Mat4d_linear_part(self), &inv, DATAMUNGE_CAD_MATH_LINEAR_TOL))
    return datamunge_cad_Mat4d_transform_vector(self, n);
  return datamunge_cad_Mat3d_multiply_vector(datamunge_cad_Mat3d_transpose(inv), n);
}

double datamunge_cad_Mat4d_linear_determinant(datamunge_cad_Mat4d self) {
  return self.m[0][0] * (self.m[1][1] * self.m[2][2] - self.m[1][2] * self.m[2][1]) -
         self.m[0][1] * (self.m[1][0] * self.m[2][2] - self.m[1][2] * self.m[2][0]) +
         self.m[0][2] * (self.m[1][0] * self.m[2][1] - self.m[1][1] * self.m[2][0]);
}

int datamunge_cad_Mat4d_inverse(
    datamunge_cad_Mat4d  self,
    datamunge_cad_Mat4d* out,
    double               tolerance) {
  if (!out)
    return 0;
  // Gauss-Jordan with partial pivoting on [M | I]. The affine shortcut
  // (invert the 3x3, negate the translation through it) would be faster
  // and is correct for every matrix this kernel actually builds -- but
  // STEP and glTF can both hand us a general matrix, and a silently
  // wrong inverse for one is far more expensive than the handful of
  // extra operations here.
  double a[4][8];
  for (size_t i = 0; i < 4; ++i) {
    for (size_t j = 0; j < 4; ++j) {
      a[i][j]     = self.m[i][j];
      a[i][j + 4] = (i == j) ? 1.0 : 0.0;
    }
  }
  for (size_t col = 0; col < 4; ++col) {
    size_t pivot = col;
    for (size_t r = col + 1; r < 4; ++r) {
      if (fabs(a[r][col]) > fabs(a[pivot][col]))
        pivot = r;
    }
    if (fabs(a[pivot][col]) <= tolerance)
      return 0;
    if (pivot != col) {
      for (size_t j = 0; j < 8; ++j)
        swap(&a[col][j], &a[pivot][j]);
    }
    const double inv_pivot = 1.0 / a[col][col];
    for (size_t j = 0; j < 8; ++j)
      a[col][j] *= inv_pivot;
    for (size_t r = 0; r < 4; ++r) {
      if (r == col)
        continue;
      const double factor = a[r][col];
      if (factor == 0.0)
        continue;
      for (size_t j = 0; j < 8; ++j)
        a[r][j] -= factor * a[col][j];
    }
  }
  for (size_t i = 0; i < 4; ++i)
    for (size_t j = 0; j < 4; ++j)
      out->m[i][j] = a[i][j + 4];
  return 1;
}

// Legendre P_n(x) and its derivative, by the standard three-term
// recurrence. Returns P_n, writes P'_n. The derivative form used here,
// n*(x*P_n - P_{n-1})/(x^2 - 1), is singular at x = +/-1 -- which is
// harmless because no Gauss-Legendre node is ever at an endpoint.
/** @brief Evaluates a Legendre polynomial and its derivative. */
static double LegendreP(int n, double x, double* deriv) {
  double p_prev = 1.0; // P_0
  double p_curr = x;   // P_1
  if (n == 0) {
    *deriv = 0.0;
    return 1.0;
  }
  for (int k = 1; k < n; ++k) {
    const double kd     = (double)(k + 1);
    const double p_next = ((2.0 * kd - 1.0) * x * p_curr - (kd - 1.0) * p_prev) / kd;
    p_prev              = p_curr;
    p_curr              = p_next;
  }
  *deriv = (double)n * (x * p_curr - p_prev) / (x * x - 1.0);
  return p_curr;
}

// QUADPACK's dqk15 tables: the 15 Kronrod abscissae on [-1,1] given as
// the 8 non-negative ones in decreasing order (index 7 is the centre),
// their Kronrod weights, and the 7-point Gauss weights for the subset at
// odd indices. Tabulated rather than computed: unlike Gauss-Legendre
// (whose nodes are roots of a polynomial a few lines of recurrence
// produce), the Kronrod extension's nodes come from a Stieltjes
// polynomial whose construction is a substantial algorithm in its own
// right and is not worth carrying for one fixed order.
/** @brief Nonnegative abscissae of the Kronrod rule. */
static const double kXgk[8] = {
    0.991455371120813,
    0.949107912342759,
    0.864864423359769,
    0.741531185599394,
    0.586087235467691,
    0.405845151377397,
    0.207784955007898,
    0.000000000000000};
/** @brief Kronrod weights. */
static const double kWgk[8] = {
    0.022935322010529,
    0.063092092629979,
    0.104790010322250,
    0.140653259715525,
    0.169004726639267,
    0.190350578064785,
    0.204432940075298,
    0.209482141084728};
/** @brief Gauss weights at the corresponding Kronrod nodes. */
static const double kWg[4] = {
    0.129484966168870,
    0.279705391489277,
    0.381830050505119,
    0.417959183673469};

// One G7-K15 panel over [a,b]: returns the Kronrod estimate and writes
// QUADPACK's own error estimate, which is not simply |K - G| -- that
// difference is an unreliable bound on its own (it can be accidentally
// tiny for an integrand the rule is resolving badly). The scaling below
// is dqk15's: the raw difference is normalized by resasc, the integral of
// |f - mean|, and raised to the 3/2 power, which reflects the actual
// asymptotic relationship between the two rules' errors.
/** @brief Evaluates one Gauss-Kronrod panel and its error estimate. */
static datamunge_status GaussKronrod15(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    double*                value,
    double*                abs_err) {
  const double center          = 0.5 * (a + b);
  const double half_length     = 0.5 * (b - a);
  const double abs_half_length = fabs(half_length);

  double fc = 0.0;
  DATAMUNGE_TRY(f(center, context, &fc));
  double result_k   = kWgk[7] * fc;
  double result_g   = kWg[3] * fc;
  double result_abs = fabs(result_k);

  double fv1[7];
  double fv2[7];
  for (int j = 0; j < 7; ++j) {
    const double offset = half_length * kXgk[j];
    DATAMUNGE_TRY(f(center - offset, context, &fv1[j]));
    DATAMUNGE_TRY(f(center + offset, context, &fv2[j]));
    const double fsum = fv1[j] + fv2[j];
    result_k += kWgk[j] * fsum;
    result_abs += kWgk[j] * (fabs(fv1[j]) + fabs(fv2[j]));
    // The Gauss subset sits at the odd Kronrod indices 1,3,5 (plus
    // the centre, already added above).
    if (j % 2 == 1)
      result_g += kWg[(j - 1) / 2] * fsum;
  }

  const double mean       = result_k * 0.5;
  double       result_asc = kWgk[7] * fabs(fc - mean);
  for (int j = 0; j < 7; ++j) {
    result_asc += kWgk[j] * (fabs(fv1[j] - mean) + fabs(fv2[j] - mean));
  }

  const double result = result_k * half_length;
  result_abs *= abs_half_length;
  result_asc *= abs_half_length;

  double err = fabs((result_k - result_g) * half_length);
  if (result_asc != 0.0 && err != 0.0) {
    err = result_asc * minimum(1.0, pow(200.0 * err / result_asc, 1.5));
  }
  // Floor at the unavoidable round-off of summing |f| over the panel --
  // no adaptive scheme can do better than this, and without the floor a
  // smooth integrand drives the bisection to max_depth chasing noise.
  const double round_off_floor = 50.0 * DBL_EPSILON * result_abs;
  if (result_abs > DBL_MIN / (50.0 * DBL_EPSILON)) {
    err = maximum(round_off_floor, err);
  }
  *abs_err = err;
  *value   = result;
  return DATAMUNGE_OK;
}

/** @brief Bisects a panel until its error or depth satisfies the request. */
static datamunge_status AdaptiveQuadratureRec(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    double                 abs_tol,
    int                    depth,
    int                    max_depth,
    double*                value,
    double*                out_error) {
  double err   = 0.0;
  double whole = 0.0;
  DATAMUNGE_TRY(GaussKronrod15(f, context, a, b, &whole, &err));
  if (err <= abs_tol || depth >= max_depth) {
    *out_error += err;
    *value = whole;
    return DATAMUNGE_OK;
  }
  const double mid = 0.5 * (a + b);
  // Halving the tolerance per side keeps the *total* error under
  // abs_tol; giving each side the full tolerance (a common shortcut)
  // silently doubles the achievable error at every level of recursion.
  double left = 0.0;
  DATAMUNGE_TRY(AdaptiveQuadratureRec(
      f, context, a, mid, abs_tol * 0.5, depth + 1, max_depth, &left, out_error));
  double right = 0.0;
  DATAMUNGE_TRY(AdaptiveQuadratureRec(
      f, context, mid, b, abs_tol * 0.5, depth + 1, max_depth, &right, out_error));
  *value = left + right;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_newton_bracketed(
    datamunge_cad_ScalarDerivativeFn f,
    void*                            context,
    double                           a,
    double                           b,
    double*                          root,
    datamunge_cad_SolveOptions       opt,
    datamunge_cad_SolveResult*       result) {
  if (!f || !root || !result)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing CAD scalar solver callback or output");
  datamunge_cad_SolveResult res      = {DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, 0, 0.0};
  double                    deriv_lo = 0.0;
  double                    deriv_hi = 0.0;
  double                    f_lo     = 0.0;
  DATAMUNGE_TRY(f(a, context, &f_lo, &deriv_lo));
  double f_hi = 0.0;
  DATAMUNGE_TRY(f(b, context, &f_hi, &deriv_hi));
  if (f_lo == 0.0) {
    *root      = a;
    res.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  if (f_hi == 0.0) {
    *root      = b;
    res.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  if ((f_lo > 0.0) == (f_hi > 0.0)) {
    // No sign change: there may still be a root in here, but nothing
    // in this routine can guarantee finding it, and silently
    // returning one endpoint would be worse than saying so.
    res.status = DATAMUNGE_CAD_SOLVE_DIVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  // Orient so that f(lo) < 0 < f(hi); every bracket update below then
  // reads the same way regardless of which end started negative.
  double lo = a;
  double hi = b;
  if (f_lo > 0.0)
    swap(&lo, &hi);

  double x         = 0.5 * (lo + hi);
  double step_prev = fabs(hi - lo);
  double step      = step_prev;
  double deriv     = 0.0;
  double fx        = 0.0;
  DATAMUNGE_TRY(f(x, context, &fx, &deriv));
  for (int i = 0; i < opt.max_iterations; ++i) {
    res.iterations = i + 1;
    // Take a bisection step when the Newton step would leave the
    // bracket, or when it is not at least halving the interval every
    // two iterations. Without that second test a Newton iteration
    // near an inflection can creep inside the bracket forever.
    const bool newton_out_of_range = ((x - hi) * deriv - fx) * ((x - lo) * deriv - fx) > 0.0;
    const bool newton_too_slow     = fabs(2.0 * fx) > fabs(step_prev * deriv);
    step_prev                      = step;
    if (newton_out_of_range || newton_too_slow) {
      step = 0.5 * (hi - lo);
      x    = lo + step;
    } else {
      step = fx / deriv;
      x -= step;
    }
    if (fabs(step) < opt.x_tol) {
      *root        = x;
      res.status   = DATAMUNGE_CAD_SOLVE_CONVERGED;
      res.residual = fabs(fx);
      *result      = res;
      return DATAMUNGE_OK;
    }
    DATAMUNGE_TRY(f(x, context, &fx, &deriv));
    if (fabs(fx) <= opt.f_tol) {
      *root        = x;
      res.status   = DATAMUNGE_CAD_SOLVE_CONVERGED;
      res.residual = fabs(fx);
      *result      = res;
      return DATAMUNGE_OK;
    }
    if (fx < 0.0) {
      lo = x;
    } else {
      hi = x;
    }
  }
  *root        = x;
  res.residual = fabs(fx);
  res.status   = DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS;
  *result      = res;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_brent_root(
    datamunge_cad_ScalarFn     f,
    void*                      context,
    double                     a,
    double                     b,
    double*                    root,
    datamunge_cad_SolveOptions opt,
    datamunge_cad_SolveResult* result) {
  if (!f || !root || !result)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing CAD scalar solver callback or output");
  datamunge_cad_SolveResult res = {DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, 0, 0.0};
  double                    fa  = 0.0;
  DATAMUNGE_TRY(f(a, context, &fa));
  double fb = 0.0;
  DATAMUNGE_TRY(f(b, context, &fb));
  if (fa == 0.0) {
    *root      = a;
    res.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  if (fb == 0.0) {
    *root      = b;
    res.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  if ((fa > 0.0) == (fb > 0.0)) {
    res.status = DATAMUNGE_CAD_SOLVE_DIVERGED;
    *result    = res;
    return DATAMUNGE_OK;
  }
  double c  = a;
  double fc = fa;
  double d  = b - a;
  double e  = d;
  for (int i = 0; i < opt.max_iterations; ++i) {
    res.iterations = i + 1;
    if ((fb > 0.0) == (fc > 0.0)) {
      c  = a;
      fc = fa;
      d  = b - a;
      e  = d;
    }
    if (fabs(fc) < fabs(fb)) {
      a  = b;
      b  = c;
      c  = a;
      fa = fb;
      fb = fc;
      fc = fa;
    }
    const double tol1 = 2.0 * DBL_EPSILON * fabs(b) + 0.5 * opt.x_tol;
    const double xm   = 0.5 * (c - b);
    if (fabs(xm) <= tol1 || fb == 0.0) {
      *root        = b;
      res.status   = DATAMUNGE_CAD_SOLVE_CONVERGED;
      res.residual = fabs(fb);
      *result      = res;
      return DATAMUNGE_OK;
    }
    if (fabs(e) >= tol1 && fabs(fa) > fabs(fb)) {
      // Inverse quadratic interpolation through (a,fa),(b,fb),(c,fc)
      // -- or plain secant when only two distinct points exist.
      const double s = fb / fa;
      double       p = 0.0;
      double       q = 0.0;
      if (a == c) {
        p = 2.0 * xm * s;
        q = 1.0 - s;
      } else {
        const double qq = fa / fc;
        const double r  = fb / fc;
        p               = s * (2.0 * xm * qq * (qq - r) - (b - a) * (r - 1.0));
        q               = (qq - 1.0) * (r - 1.0) * (s - 1.0);
      }
      if (p > 0.0)
        q = -q;
      p                 = fabs(p);
      const double min1 = 3.0 * xm * q - fabs(tol1 * q);
      const double min2 = fabs(e * q);
      if (2.0 * p < minimum(min1, min2)) {
        e = d;
        d = p / q;
      } else {
        d = xm;
        e = d;
      }
    } else {
      d = xm;
      e = d;
    }
    a  = b;
    fa = fb;
    if (fabs(d) > tol1) {
      b += d;
    } else {
      b += (xm > 0.0 ? tol1 : -tol1);
    }
    DATAMUNGE_TRY(f(b, context, &fb));
  }
  *root        = b;
  res.residual = fabs(fb);
  res.status   = DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS;
  *result      = res;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_brent_minimize(
    datamunge_cad_ScalarFn     f,
    void*                      context,
    double                     a,
    double                     b,
    double*                    arg_min,
    double*                    min_value,
    datamunge_cad_SolveOptions opt,
    datamunge_cad_SolveResult* result) {
  if (!f || !arg_min || !min_value || !result)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "missing CAD scalar solver callback or output");
  datamunge_cad_SolveResult res = {DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, 0, 0.0};
  // The golden ratio's conjugate, the fraction Brent's method falls back
  // to whenever the parabolic fit is not usable.
  const double kGolden = 0.3819660112501051;
  double       x       = a + kGolden * (b - a);
  double       w       = x;
  double       v       = x;
  double       fx      = 0.0;
  DATAMUNGE_TRY(f(x, context, &fx));
  double fw = fx;
  double fv = fx;
  double d  = 0.0;
  double e  = 0.0;
  for (int i = 0; i < opt.max_iterations; ++i) {
    res.iterations    = i + 1;
    const double xm   = 0.5 * (a + b);
    const double tol1 = sqrt(DBL_EPSILON) * fabs(x) + opt.x_tol;
    const double tol2 = 2.0 * tol1;
    if (fabs(x - xm) <= tol2 - 0.5 * (b - a)) {
      *arg_min     = x;
      *min_value   = fx;
      res.status   = DATAMUNGE_CAD_SOLVE_CONVERGED;
      res.residual = fx;
      *result      = res;
      return DATAMUNGE_OK;
    }
    bool use_golden = true;
    if (fabs(e) > tol1) {
      // Fit a parabola through (x,fx), (w,fw), (v,fv).
      const double r = (x - w) * (fx - fv);
      double       q = (x - v) * (fx - fw);
      double       p = (x - v) * q - (x - w) * r;
      q              = 2.0 * (q - r);
      if (q > 0.0)
        p = -p;
      q                   = fabs(q);
      const double e_prev = e;
      e                   = d;
      // Accept the parabolic step only if it lands inside the
      // bracket and is less than half the step before last --
      // Brent's own guard against the fit walking off a flat region.
      if (fabs(p) < fabs(0.5 * q * e_prev) && p > q * (a - x) && p < q * (b - x)) {
        d                    = p / q;
        const double u_trial = x + d;
        if (u_trial - a < tol2 || b - u_trial < tol2)
          d = (xm > x ? tol1 : -tol1);
        use_golden = false;
      }
    }
    if (use_golden) {
      e = (x >= xm) ? (a - x) : (b - x);
      d = kGolden * e;
    }
    const double u  = (fabs(d) >= tol1) ? (x + d) : (x + (d > 0.0 ? tol1 : -tol1));
    double       fu = 0.0;
    DATAMUNGE_TRY(f(u, context, &fu));
    if (fu <= fx) {
      if (u >= x) {
        a = x;
      } else {
        b = x;
      }
      v  = w;
      fv = fw;
      w  = x;
      fw = fx;
      x  = u;
      fx = fu;
    } else {
      if (u < x) {
        a = u;
      } else {
        b = u;
      }
      if (fu <= fw || w == x) {
        v  = w;
        fv = fw;
        w  = u;
        fw = fu;
      } else if (fu <= fv || v == x || v == w) {
        v  = u;
        fv = fu;
      }
    }
  }
  *arg_min     = x;
  *min_value   = fx;
  res.residual = fx;
  res.status   = DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS;
  *result      = res;
  return DATAMUNGE_OK;
}

/** @brief Largest quadrature order retained per thread. */
enum {
  GAUSS_CACHE_ORDER = 32 /**< Common integration orders, with larger rules built on demand. */
};

/** @brief Immutable rules constructed on first use by each thread. */
typedef struct GaussCache {
  double
      nodes[GAUSS_CACHE_ORDER * (GAUSS_CACHE_ORDER + 1) / 2]; /**< Packed triangular node array. */
  double weights[GAUSS_CACHE_ORDER * (GAUSS_CACHE_ORDER + 1) / 2]; /**< Packed triangular weight
                                                                      array. */
  unsigned char ready[GAUSS_CACHE_ORDER]; /**< Orders whose rules have been filled. */
} GaussCache;

DATAMUNGE_THREAD_STORAGE(GaussCache, gauss_cache, {0})

/** @brief Fills a Gauss-Legendre rule by solving for one side of its symmetric roots. */
static void fill_gauss_rule(int n, double* nodes, double* weights) {
  const size_t count = (size_t)n;
  const size_t half  = (count + 1) / 2;
  for (size_t i = 0; i < half; ++i) {
    double x          = cos(DATAMUNGE_CAD_MATH_PI * ((double)i + 0.75) / ((double)n + 0.5));
    double derivative = 0.0;
    for (int iter = 0; iter < 100; ++iter) {
      const double p  = LegendreP(n, x, &derivative);
      const double dx = p / derivative;
      x -= dx;
      if (fabs(dx) <= 1e-15)
        break;
    }
    LegendreP(n, x, &derivative);
    const double weight    = 2.0 / ((1.0 - x * x) * derivative * derivative);
    nodes[i]               = -x;
    nodes[count - 1 - i]   = x;
    weights[i]             = weight;
    weights[count - 1 - i] = weight;
  }
}

/** @brief Borrows a common rule, or signals to the caller to use temporary storage. */
static int cached_gauss_rule(int n, const double** nodes, const double** weights) {
  if (n > GAUSS_CACHE_ORDER)
    return 0;
  GaussCache* cache = gauss_cache();
  if (!cache)
    return 0;
  const size_t offset = (size_t)n * (size_t)(n - 1) / 2;
  if (!cache->ready[n - 1]) {
    fill_gauss_rule(n, cache->nodes + offset, cache->weights + offset);
    cache->ready[n - 1] = 1;
  }
  *nodes   = cache->nodes + offset;
  *weights = cache->weights + offset;
  return 1;
}

datamunge_status datamunge_cad_gauss_legendre_rule(int n, double* nodes, double* weights) {
  if (n < 1)
    return DATAMUNGE_OK;
  if (!nodes || !weights)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD quadrature output");
  if ((size_t)n > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD rule too large");
  const double* cached_nodes;
  const double* cached_weights;
  if (cached_gauss_rule(n, &cached_nodes, &cached_weights)) {
    memcpy(nodes, cached_nodes, (size_t)n * sizeof(double));
    memcpy(weights, cached_weights, (size_t)n * sizeof(double));
  } else {
    fill_gauss_rule(n, nodes, weights);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_cad_gauss_legendre(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    int                    n,
    double*                value) {
  if (!value || (!f && n > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD integrand or output");
  const double half = 0.5 * (b - a);
  if (n < 1) {
    *value = 0.0 * half;
    return DATAMUNGE_OK;
  }
  const double* nodes;
  const double* weights;
  double*       temporary = NULL;
  if (!cached_gauss_rule(n, &nodes, &weights)) {
    if ((size_t)n > SIZE_MAX / (2 * sizeof(double))) {
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD rule too large");
    }
    temporary = datamunge_alloc((size_t)n * 2 * sizeof(double));
    if (!temporary)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD quadrature rule");
    fill_gauss_rule(n, temporary, temporary + n);
    nodes   = temporary;
    weights = temporary + n;
  }
  const double     mid    = 0.5 * (a + b);
  double           sum    = 0.0;
  datamunge_status status = DATAMUNGE_OK;
  for (int i = 0; i < n; ++i) {
    double sample = 0.0;
    status        = f(mid + half * nodes[i], context, &sample);
    if (status != DATAMUNGE_OK)
      break;
    sum += weights[i] * sample;
  }
  datamunge_free(temporary);
  if (status == DATAMUNGE_OK)
    *value = sum * half;
  return status;
}

datamunge_status datamunge_cad_adaptive_quadrature(
    datamunge_cad_ScalarFn f,
    void*                  context,
    double                 a,
    double                 b,
    double                 abs_tol,
    int                    max_depth,
    double*                value,
    double*                out_error) {
  if (!f || !value)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD integrand or output");
  double error = 0.0, integral = 0.0;
  DATAMUNGE_TRY(AdaptiveQuadratureRec(f, context, a, b, abs_tol, 0, max_depth, &integral, &error));
  if (out_error)
    *out_error = error;
  *value = integral;
  return DATAMUNGE_OK;
}

void datamunge_cad_matrix_identity(datamunge_mat_f64 out) {
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j)
      *datamunge_mat_f64_at(out, i, j) = i == j ? 1.0 : 0.0;
}

void datamunge_cad_matrix_transpose(datamunge_cmat_f64 a, datamunge_mat_f64 out) {
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j)
      *datamunge_mat_f64_at(out, j, i) = datamunge_cmat_f64_get(a, i, j);
}

void datamunge_cad_matrix_multiply(
    datamunge_cmat_f64 a,
    datamunge_cmat_f64 b,
    datamunge_mat_f64  out) {
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j)
      *datamunge_mat_f64_at(out, i, j) = 0.0;
  if (a.cols != b.rows)
    return;
  for (size_t i = 0; i < a.rows; ++i) {
    for (size_t k = 0; k < a.cols; ++k) {
      const double aik = datamunge_cmat_f64_get(a, i, k);
      if (aik == 0.0)
        continue;
      for (size_t j = 0; j < b.cols; ++j)
        *datamunge_mat_f64_at(out, i, j) += aik * datamunge_cmat_f64_get(b, k, j);
    }
  }
}

void datamunge_cad_matrix_multiply_vector(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out) {
  for (size_t i = 0; i < a.rows; ++i) {
    double sum = 0.0;
    if (a.cols == b.size) {
      for (size_t j = 0; j < a.cols; ++j)
        sum += datamunge_cmat_f64_get(a, i, j) * datamunge_cvec_f64_get(b, j);
    }
    *datamunge_vec_f64_at(out, i) = sum;
  }
}

/** @brief Copies a strided matrix into row-major working storage. */
static void dense_copy(datamunge_cmat_f64 matrix, double* work) {
  if (matrix.col_stride == 1 && matrix.row_stride == (ptrdiff_t)matrix.cols) {
    memcpy(work, matrix.data, matrix.rows * matrix.cols * sizeof(double));
    return;
  }
  for (size_t i = 0; i < matrix.rows; ++i)
    for (size_t j = 0; j < matrix.cols; ++j)
      work[i * matrix.cols + j] = datamunge_cmat_f64_get(matrix, i, j);
}

/** @brief Exchanges two elements of a factorization. */
static void dense_swap(double* a, double* b) {
  double value = *a;
  *a           = *b;
  *b           = value;
}

/** @brief Factors a dense system and writes a solution into working storage. */
typedef int (*dense_solver)(datamunge_cmat_f64, datamunge_cvec_f64, double, double* restrict, double* restrict);

/** @brief Validates views, allocates scratch space, and publishes only a completed solution. */
static datamunge_status dense_solve(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved,
    int                valid_shape,
    size_t             scratch_cols,
    dense_solver       solve) {
  if (!solved)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD solve result");
  *solved = 0;
  if (!valid_shape || b.size != a.rows || out.size != a.cols)
    return DATAMUNGE_OK;
  if (!a.cols) {
    *solved = 1;
    return DATAMUNGE_OK;
  }
  if (!a.data || !b.data || !out.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD dense solve storage");
  const size_t max_elements = SIZE_MAX / sizeof(double);
  if (a.cols > max_elements - scratch_cols || a.rows > max_elements / (a.cols + scratch_cols))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD dense workspace is too large");
  const size_t elements = a.rows * (a.cols + scratch_cols);
  double       small_work[192];
  double*      work = elements <= sizeof(small_work) / sizeof(*small_work)
                          ? small_work
                          : datamunge_alloc(elements * sizeof(double));
  if (!work)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD dense workspace");
  double* x = work + a.rows * (a.cols + scratch_cols - 1);
  *solved   = solve(a, b, tolerance, work, x);
  if (*solved) {
    for (size_t i = 0; i < a.cols; ++i)
      *datamunge_vec_f64_at(out, i) = x[i];
  }
  if (work != small_work)
    datamunge_free(work);
  return DATAMUNGE_OK;
}

/** @brief Applies partial-pivoted LU and back substitution in place. */
static int solve_lu_in_place(double* restrict a, double* restrict x, size_t n, double tol) {
  for (size_t col = 0; col < n; ++col) {
    size_t pivot = col;
    for (size_t r = col + 1; r < n; ++r) {
      if (fabs(a[r * n + col]) > fabs(a[pivot * n + col]))
        pivot = r;
    }
    if (fabs(a[pivot * n + col]) <= tol)
      return 0;
    if (pivot != col) {
      for (size_t j = 0; j < n; ++j)
        dense_swap(&a[col * n + j], &a[pivot * n + j]);
      dense_swap(&x[col], &x[pivot]);
    }
    const double diag = a[col * n + col];
    for (size_t r = col + 1; r < n; ++r) {
      const double factor = a[r * n + col] / diag;
      if (factor == 0.0)
        continue;
      a[r * n + col] = 0.0;
      for (size_t j = col + 1; j < n; ++j)
        a[r * n + j] -= factor * a[col * n + j];
      x[r] -= factor * x[col];
    }
  }
  // Back substitution. Reverse iteration over an unsigned index, so the
  // loop counts down from n and the body uses i-1 -- the idiom that
  // avoids the wrap-around bug the naive `for (size_t i = n-1; i >= 0)`
  // has.
  for (size_t i = n; i-- > 0;) {
    double sum = x[i];
    for (size_t j = i + 1; j < n; ++j)
      sum -= a[i * n + j] * x[j];
    x[i] = sum / a[i * n + i];
  }
  return 1;
}
/** @brief Copies the input matrix and right-hand side before solving. */
static int dense_lu(
    datamunge_cmat_f64 matrix,
    datamunge_cvec_f64 rhs,
    double             tol,
    double* restrict work,
    double* restrict x) {
  dense_copy(matrix, work);
  for (size_t i = 0; i < matrix.cols; ++i)
    x[i] = datamunge_cvec_f64_get(rhs, i);
  return solve_lu_in_place(work, x, matrix.cols, tol);
}

datamunge_status datamunge_cad_matrix_solve_lu(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved) {
  return dense_solve(a, b, out, tolerance, solved, a.rows == a.cols, 1, dense_lu);
}

/** @brief Solves a square positive-definite system using the lower triangle. */
static int dense_cholesky(
    datamunge_cmat_f64 matrix,
    datamunge_cvec_f64 rhs,
    double             tol,
    double* restrict work,
    double* restrict x) {
  const size_t n = matrix.cols;
  double*      l = work;
  double*      y = work + n * n;
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      double sum = datamunge_cmat_f64_get(matrix, i, j);
      for (size_t k = 0; k < j; ++k)
        sum -= l[i * n + k] * l[j * n + k];
      if (i == j) {
        // A non-positive pivot means the matrix is not positive
        // definite. That is not an error here -- it is the signal
        // LevenbergMarquardt reads to know its damping is still
        // too small -- so it returns false rather than aborting.
        if (sum <= tol)
          return 0;
        l[i * n + j] = sqrt(sum);
      } else {
        l[i * n + j] = sum / l[j * n + j];
      }
    }
  }
  for (size_t i = 0; i < n; ++i) {
    double sum = datamunge_cvec_f64_get(rhs, i);
    for (size_t k = 0; k < i; ++k)
      sum -= l[i * n + k] * y[k];
    y[i] = sum / l[i * n + i];
  }
  for (size_t i = n; i-- > 0;) {
    double sum = y[i];
    for (size_t k = i + 1; k < n; ++k)
      sum -= l[k * n + i] * x[k];
    x[i] = sum / l[i * n + i];
  }
  return 1;
}

datamunge_status datamunge_cad_matrix_solve_cholesky(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved) {
  return dense_solve(a, b, out, tolerance, solved, a.rows == a.cols, 2, dense_cholesky);
}

/** @brief Solves a nonempty, full-column-rank least-squares system using Householder QR. */
static int dense_least_squares(
    datamunge_cmat_f64 matrix,
    datamunge_cvec_f64 rhs,
    double             tol,
    double* restrict work,
    double* restrict x) {
  const size_t m = matrix.rows;
  const size_t n = matrix.cols;
  double*      a = work;
  double*      v = work + m * n;
  dense_copy(matrix, a);
  for (size_t i = 0; i < m; ++i)
    x[i] = datamunge_cvec_f64_get(rhs, i);
  for (size_t k = 0; k < n; ++k) {
    double norm = 0.0;
    for (size_t i = k; i < m; ++i)
      norm += a[i * n + k] * a[i * n + k];
    norm = sqrt(norm);
    if (norm <= tol)
      return 0; // rank-deficient
    // Sign chosen to move *away* from the existing diagonal entry:
    // the opposite choice can cancel catastrophically when the column
    // is already nearly axis-aligned, which for a fitting matrix is
    // the common case rather than the exotic one.
    const double alpha = (a[k * n + k] > 0.0) ? -norm : norm;
    for (size_t i = k; i < m; ++i)
      v[i - k] = a[i * n + k];
    v[0] -= alpha;
    double v_norm_sq = 0.0;
    for (size_t i = 0; i < m - k; ++i)
      v_norm_sq += v[i] * v[i];
    if (v_norm_sq <= tol * tol) {
      a[k * n + k] = alpha;
      continue;
    }
    for (size_t j = k; j < n; ++j) {
      double dot = 0.0;
      for (size_t i = k; i < m; ++i)
        dot += v[i - k] * a[i * n + j];
      const double factor = 2.0 * dot / v_norm_sq;
      for (size_t i = k; i < m; ++i)
        a[i * n + j] -= factor * v[i - k];
    }
    double dot_rhs = 0.0;
    for (size_t i = k; i < m; ++i)
      dot_rhs += v[i - k] * x[i];
    const double factor_rhs = 2.0 * dot_rhs / v_norm_sq;
    for (size_t i = k; i < m; ++i)
      x[i] -= factor_rhs * v[i - k];
  }
  for (size_t i = n; i-- > 0;) {
    double sum = x[i];
    for (size_t j = i + 1; j < n; ++j)
      sum -= a[i * n + j] * x[j];
    if (fabs(a[i * n + i]) <= tol)
      return 0;
    x[i] = sum / a[i * n + i];
  }
  return 1;
}

datamunge_status datamunge_cad_matrix_solve_least_squares(
    datamunge_cmat_f64 a,
    datamunge_cvec_f64 b,
    datamunge_vec_f64  out,
    double             tolerance,
    int*               solved) {
  return dense_solve(
      a, b, out, tolerance, solved, a.rows >= a.cols && a.cols != 0, 2, dense_least_squares);
}
/** @brief Orthogonalizes tall matrix columns and accumulates optional right rotations. */
static double jacobi_sweep(double* a, double* v, size_t m, size_t n) {
  double worst = 0.0;
  for (size_t p = 0; p + 1 < n; ++p) {
    for (size_t q = p + 1; q < n; ++q) {
      double alpha = 0.0;
      double beta  = 0.0;
      double gamma = 0.0;
      for (size_t i = 0; i < m; ++i) {
        const double ap = a[i * n + p];
        const double aq = a[i * n + q];
        alpha += ap * ap;
        beta += aq * aq;
        gamma += ap * aq;
      }
      if (alpha <= 0.0 || beta <= 0.0)
        continue;
      // The measure of how far these two columns are from being
      // orthogonal, scaled so it is comparable across columns of
      // very different lengths -- which is the whole point of the
      // one-sided form, and what gives the small singular values
      // their relative accuracy.
      const double off = fabs(gamma) / sqrt(alpha * beta);
      worst            = maximum(worst, off);
      if (off <= 1e-15)
        continue;
      // The rotation that makes them orthogonal, in the stable
      // form (t from the smaller root of the quadratic, rather
      // than theta from an arctangent).
      const double zeta = (beta - alpha) / (2.0 * gamma);
      const double t    = (zeta >= 0.0) ? 1.0 / (zeta + sqrt(1.0 + zeta * zeta))
                                        : -1.0 / (-zeta + sqrt(1.0 + zeta * zeta));
      const double c    = 1.0 / sqrt(1.0 + t * t);
      const double s    = c * t;
      for (size_t i = 0; i < m; ++i) {
        const double ap = a[i * n + p];
        const double aq = a[i * n + q];
        a[i * n + p]    = c * ap - s * aq;
        a[i * n + q]    = s * ap + c * aq;
      }
      if (v)
        for (size_t i = 0; i < n; ++i) {
          const double vp = v[i * n + p];
          const double vq = v[i * n + q];
          v[i * n + p]    = c * vp - s * vq;
          v[i * n + q]    = s * vp + c * vq;
        }
    }
  }
  return worst;
}

/** @brief Norm and original column number of a rotated SVD column. */
typedef struct singular_column {
  double sigma;  /**< Norm before normalization. */
  size_t column; /**< Column before sorting. */
} singular_column;

/** @brief Sorts descending, with equal norms in source order and NaNs last. */
static int compare_singular_columns(const void* lhs, const void* rhs) {
  const singular_column* a     = lhs;
  const singular_column* b     = rhs;
  const int              a_nan = isnan(a->sigma) != 0;
  const int              b_nan = isnan(b->sigma) != 0;
  if (a_nan != b_nan)
    return a_nan ? 1 : -1;
  if (a->sigma > b->sigma)
    return -1;
  if (a->sigma < b->sigma)
    return 1;
  return (a->column > b->column) - (a->column < b->column);
}

/** @brief Validates and allocates contiguous storage for a binary64 array. */
static datamunge_status allocate_matrix(size_t rows, size_t cols, double** data) {
  if (cols && rows > SIZE_MAX / sizeof(double) / cols)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD matrix dimensions overflow");
  *data = datamunge_alloc(rows * cols * sizeof(double));
  if (!*data)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD matrix workspace");
  return DATAMUNGE_OK;
}

/** @brief Computes a tall matrix's thin decomposition with optional factors. */
static datamunge_status
svd_tall(datamunge_cmat_f64 a, datamunge_mat_f64* u, datamunge_vec_f64 s, datamunge_mat_f64* v) {
  const size_t m = a.rows;
  const size_t n = a.cols;
  if (n > SIZE_MAX / sizeof(singular_column))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD singular value workspace is too large");
  double*          work   = NULL;
  double*          right  = NULL;
  singular_column* order  = NULL;
  datamunge_status status = allocate_matrix(m, n, &work);
  if (status != DATAMUNGE_OK)
    goto done;
  if (v) {
    status = allocate_matrix(n, n, &right);
    if (status != DATAMUNGE_OK)
      goto done;
    datamunge_cad_matrix_identity(datamunge_mat_f64_of(right, n, n));
  }
  order = datamunge_alloc(n * sizeof(*order));
  if (!order) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD singular value order");
    goto done;
  }

  dense_copy(a, work);
  for (int sweep = 0; sweep < 30; ++sweep) {
    if (jacobi_sweep(work, right, m, n) <= 1e-15)
      break;
  }
  for (size_t j = 0; j < n; ++j) {
    double norm = 0.0;
    for (size_t i = 0; i < m; ++i)
      norm += work[i * n + j] * work[i * n + j];
    order[j] = (singular_column){sqrt(norm), j};
  }
  qsort(order, n, sizeof(*order), compare_singular_columns);
  for (size_t k = 0; k < n; ++k) {
    const double sigma          = order[k].sigma;
    const size_t j              = order[k].column;
    *datamunge_vec_f64_at(s, k) = sigma;
    if (v) {
      for (size_t i = 0; i < n; ++i)
        *datamunge_mat_f64_at(*v, i, k) = right[i * n + j];
    }
    if (u) {
      for (size_t i = 0; i < m; ++i)
        *datamunge_mat_f64_at(*u, i, k) = sigma > 0.0 ? work[i * n + j] / sigma : 0.0;
    }
  }

done:
  datamunge_free(order);
  datamunge_free(right);
  datamunge_free(work);
  return status;
}

datamunge_status datamunge_cad_matrix_svd(
    datamunge_cmat_f64 a,
    datamunge_mat_f64* u,
    datamunge_vec_f64  s,
    datamunge_mat_f64* v) {
  const size_t k = a.rows < a.cols ? a.rows : a.cols;
  if (!k || !a.data || s.size != k || !s.data ||
      (u && (!u->data || u->rows != a.rows || u->cols != k)) ||
      (v && (!v->data || v->rows != a.cols || v->cols != k)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD SVD views");

  if (a.rows >= a.cols)
    return svd_tall(a, u, s, v);
  // Transposing interchanges the two orthogonal factors.
  const datamunge_cmat_f64 transpose = {a.data, a.cols, a.rows, a.col_stride, a.row_stride};
  return svd_tall(transpose, v, s, u);
}

datamunge_status
datamunge_cad_matrix_rank(datamunge_cmat_f64 a, double relative_tolerance, size_t* rank) {
  const size_t k = a.rows < a.cols ? a.rows : a.cols;
  if (!rank || !k || !a.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD rank views");
  double* values;
  DATAMUNGE_TRY(allocate_matrix(k, 1, &values));
  const datamunge_status status =
      datamunge_cad_matrix_svd(a, NULL, datamunge_vec_f64_of(values, k), NULL);
  if (status == DATAMUNGE_OK) {
    const double cutoff = values[0] * relative_tolerance;
    size_t       result = 0;
    for (size_t j = 0; j < k; ++j) {
      if (values[j] > cutoff)
        ++result;
    }
    *rank = result;
  }
  datamunge_free(values);
  return status;
}

/** @brief Removes the component of a candidate along one normalized vector. */
static void project_away(double* candidate, const double* direction, size_t n) {
  double dot = 0.0;
  for (size_t i = 0; i < n; ++i)
    dot += candidate[i] * direction[i];
  for (size_t i = 0; i < n; ++i)
    candidate[i] -= dot * direction[i];
}

/** @brief Builds an orthonormal complement by pivoting over the coordinate axes. */
static size_t nullspace_complement(
    const double*  range,
    size_t         rank,
    size_t         n,
    unsigned char* used,
    double*        candidate,
    double*        best,
    double*        basis) {
  size_t count = 0;
  while (count < n - rank) {
    double best_norm = -1.0;
    size_t best_axis = 0;
    for (size_t axis = 0; axis < n; ++axis) {
      if (used[axis])
        continue;
      memset(candidate, 0, n * sizeof(*candidate));
      candidate[axis] = 1.0;
      // Reorthogonalize after one pass to limit the loss of accuracy
      // from subtracting components along nearly spanned directions.
      for (int pass = 0; pass < 2; ++pass) {
        for (size_t j = 0; j < rank; ++j)
          project_away(candidate, range + j * n, n);
        for (size_t j = 0; j < count; ++j)
          project_away(candidate, basis + j * n, n);
      }
      double norm = 0.0;
      for (size_t i = 0; i < n; ++i)
        norm += candidate[i] * candidate[i];
      norm = sqrt(norm);
      if (norm > best_norm) {
        best_norm     = norm;
        best_axis     = axis;
        double* saved = best;
        best          = candidate;
        candidate     = saved;
      }
    }
    if (best_norm <= 1e-9)
      break;
    for (size_t i = 0; i < n; ++i)
      basis[count * n + i] = best[i] / best_norm;
    ++count;
    used[best_axis] = 1;
  }
  return count;
}

datamunge_status datamunge_cad_matrix_nullspace(
    datamunge_cmat_f64 a,
    double             relative_tolerance,
    double**           basis,
    size_t*            count) {
  const size_t n = a.cols, k = a.rows < n ? a.rows : n;
  if (!basis || !count || !k || !a.data)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD null-space views");
  double*        values       = NULL;
  double*        right        = NULL;
  double*        scratch      = NULL;
  unsigned char* used         = NULL;
  double*        result       = NULL;
  size_t         result_count = 0;

  datamunge_status status = allocate_matrix(k, 1, &values);
  if (status != DATAMUNGE_OK)
    goto done;
  status = allocate_matrix(k, n, &right);
  if (status != DATAMUNGE_OK)
    goto done;
  datamunge_mat_f64 columns = {right, n, k, 1, (ptrdiff_t)n};
  status = datamunge_cad_matrix_svd(a, NULL, datamunge_vec_f64_of(values, k), &columns);
  if (status != DATAMUNGE_OK)
    goto done;

  const double cutoff = values[0] * relative_tolerance;
  size_t       rank   = 0;
  for (size_t j = 0; j < k; ++j) {
    if (values[j] <= cutoff)
      continue;
    if (rank != j)
      memcpy(right + rank * n, right + j * n, n * sizeof(*right));
    ++rank;
  }
  if (rank == n)
    goto done;

  status = allocate_matrix(n - rank, n, &result);
  if (status != DATAMUNGE_OK)
    goto done;
  status = allocate_matrix(n, 2, &scratch);
  if (status != DATAMUNGE_OK)
    goto done;
  used = datamunge_calloc(n, sizeof(*used));
  if (!used) {
    status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CAD null-space pivots");
    goto done;
  }
  result_count = nullspace_complement(right, rank, n, used, scratch, scratch + n, result);

done:
  datamunge_free(used);
  datamunge_free(scratch);
  datamunge_free(right);
  datamunge_free(values);
  if (status == DATAMUNGE_OK && result_count) {
    *basis = result;
    *count = result_count;
  } else {
    datamunge_free(result);
    if (status == DATAMUNGE_OK) {
      *basis = NULL;
      *count = 0;
    }
  }
  return status;
}

/** @brief Computes the squared Euclidean norm in coefficient order. */
static double squared_norm(const double* values, size_t n) {
  double sum = 0.0;
  for (size_t i = 0; i < n; ++i)
    sum += values[i] * values[i];
  return sum;
}

datamunge_status datamunge_cad_newton_solve(
    datamunge_cad_SystemFn     evaluate,
    void*                      context,
    datamunge_vec_f64          x,
    datamunge_cad_SolveOptions options,
    datamunge_cad_SolveResult* result) {
  const size_t n = x.size;
  if (!result || (n && (!evaluate || !x.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD Newton solve views");
  datamunge_cad_SolveResult state = {DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, 0, 0.0};
  if (!n || options.max_iterations <= 0) {
    if (!n)
      state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result = state;
    return DATAMUNGE_OK;
  }
  if (n > SIZE_MAX - 2)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD Newton workspace is too large");
  enum { small_order = 8 };
  double  small_work[small_order * (small_order + 2)];
  double* work = small_work;
  if (n > small_order)
    DATAMUNGE_TRY(allocate_matrix(n, n + 2, &work));
  double*                 residual = work + n * n;
  double*                 dx       = residual + n;
  const datamunge_mat_f64 jac      = datamunge_mat_f64_of(work, n, n);
  const datamunge_vec_f64 r        = datamunge_vec_f64_of(residual, n);
  datamunge_status        status   = DATAMUNGE_OK;
  memset(residual, 0, n * sizeof(*residual));

  for (int it = 0; it < options.max_iterations; ++it) {
    state.iterations = it + 1;
    memset(work, 0, n * n * sizeof(*work));
    status = evaluate(datamunge_vec_f64_const(x), context, r, jac);
    if (status != DATAMUNGE_OK)
      break;
    state.residual = sqrt(squared_norm(residual, n));
    if (state.residual <= options.f_tol) {
      state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
      break;
    }
    for (size_t i = 0; i < n; ++i)
      dx[i] = -residual[i];
    if (!solve_lu_in_place(work, dx, n, 1e-14)) {
      state.status = DATAMUNGE_CAD_SOLVE_SINGULAR;
      break;
    }
    double step_squared = 0.0;
    for (size_t i = 0; i < n; ++i) {
      *datamunge_vec_f64_at(x, i) += dx[i];
      step_squared += dx[i] * dx[i];
    }
    if (sqrt(step_squared) <= options.x_tol) {
      state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
      break;
    }
  }
  if (work != small_work)
    datamunge_free(work);
  if (status == DATAMUNGE_OK)
    *result = state;
  return status;
}

/** @brief Forms J^T J and -J^T r in row-major storage in the CAD summation order. */
static void normal_equations(
    const double* jac,
    const double* residual,
    size_t        m,
    size_t        n,
    double*       normal,
    double*       rhs) {
  memset(normal, 0, n * n * sizeof(*normal));
  for (size_t i = 0; i < n; ++i) {
    double* row = normal + i * n;
    for (size_t k = 0; k < m; ++k) {
      const double* jrow  = jac + k * n;
      const double  value = jrow[i];
      if (value != 0.0) {
        for (size_t j = 0; j < n; ++j)
          row[j] += value * jrow[j];
      }
    }
    double gradient = 0.0;
    for (size_t k = 0; k < m; ++k)
      gradient += jac[k * n + i] * residual[k];
    rhs[i] = -gradient;
  }
}

datamunge_status datamunge_cad_levenberg_marquardt(
    datamunge_cad_SystemFn     evaluate,
    void*                      context,
    datamunge_vec_f64          x,
    size_t                     residual_count,
    datamunge_cad_SolveOptions options,
    double                     lambda0,
    datamunge_cad_SolveResult* result) {
  const size_t n = x.size, m = residual_count;
  if (!result || (n && m && (!evaluate || !x.data)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD least-squares solve views");
  datamunge_cad_SolveResult state = {DATAMUNGE_CAD_SOLVE_MAX_ITERATIONS, 0, 0.0};
  if (!n || !m) {
    state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
    *result      = state;
    return DATAMUNGE_OK;
  }
  if (n > (SIZE_MAX - 4) / 3)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD least-squares workspace is too large");

  enum { small_order = 8 };
  double       small_evaluations[small_order * (2 * small_order + 2)];
  double       small_normal[small_order * (3 * small_order + 4)];
  double*      evaluations     = small_evaluations;
  double*      normal_work     = small_normal;
  const size_t evaluation_cols = 2 * n + 2;
  if (m > sizeof(small_evaluations) / sizeof(*small_evaluations) / evaluation_cols)
    DATAMUNGE_TRY(allocate_matrix(m, evaluation_cols, &evaluations));
  datamunge_status status          = DATAMUNGE_OK;
  const size_t     evaluation_size = m * (n + 1);
  double*          current         = evaluations;
  double*          trial           = current + evaluation_size;
  memset(current, 0, evaluation_size * sizeof(*current));
  status = evaluate(
      datamunge_vec_f64_const(x),
      context,
      datamunge_vec_f64_of(current, m),
      datamunge_mat_f64_of(current + m, m, n));
  if (status != DATAMUNGE_OK)
    goto done;
  double current_cost = squared_norm(current, m);
  if (options.max_iterations <= 0) {
    state.residual = sqrt(current_cost);
    goto done;
  }
  if (n > small_order) {
    status = allocate_matrix(n, 3 * n + 4, &normal_work);
    if (status != DATAMUNGE_OK)
      goto done;
  }
  double* damped    = normal_work + n * n;
  double* factor    = damped + n * n;
  double* rhs       = factor + n * n + n;
  double* dx        = rhs + n;
  double* candidate = dx + n;
  double  lambda    = lambda0;
  for (int it = 0; it < options.max_iterations; ++it) {
    state.iterations = it + 1;
    state.residual   = sqrt(current_cost);
    if (state.residual <= options.f_tol) {
      state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
      break;
    }

    normal_equations(current + m, current, m, n, normal_work, rhs);
    double largest_diagonal = 0.0;
    for (size_t i = 0; i < n; ++i) {
      largest_diagonal = maximum(largest_diagonal, normal_work[i * n + i]);
    }
    const double damping_floor = largest_diagonal > 0.0 ? largest_diagonal * 1e-6 : 1.0;
    int          stepped       = 0;
    for (int inner = 0; inner < 32 && lambda < 1e14; ++inner) {
      memcpy(damped, normal_work, n * n * sizeof(*damped));
      // The curvature floor prevents an almost flat direction from taking a
      // disproportionately large step in an under-constrained sketch.
      for (size_t i = 0; i < n; ++i)
        damped[i * n + i] += lambda * maximum(normal_work[i * n + i], damping_floor);
      if (dense_cholesky(
              datamunge_cmat_f64_of(damped, n, n),
              datamunge_cvec_f64_of(rhs, n),
              1e-14,
              factor,
              dx)) {
        for (size_t i = 0; i < n; ++i)
          candidate[i] = *datamunge_vec_f64_at(x, i) + dx[i];
        const double dx_norm = sqrt(squared_norm(dx, n));
        memset(trial, 0, evaluation_size * sizeof(*trial));
        status = evaluate(
            datamunge_cvec_f64_of(candidate, n),
            context,
            datamunge_vec_f64_of(trial, m),
            datamunge_mat_f64_of(trial + m, m, n));
        if (status != DATAMUNGE_OK)
          goto done;
        const double trial_cost = squared_norm(trial, m);
        if (trial_cost < current_cost) {
          for (size_t i = 0; i < n; ++i)
            *datamunge_vec_f64_at(x, i) = candidate[i];
          double* previous = current;
          current          = trial;
          trial            = previous;
          current_cost     = trial_cost;
          lambda           = maximum(lambda * 0.1, 1e-14);
          stepped          = 1;
          if (dx_norm <= options.x_tol)
            state.status = DATAMUNGE_CAD_SOLVE_CONVERGED;
          break;
        }
      }
      lambda *= 10.0;
    }
    if (state.status == DATAMUNGE_CAD_SOLVE_CONVERGED || !stepped)
      break;
  }
  state.residual = sqrt(current_cost);

done:
  if (normal_work != small_normal)
    datamunge_free(normal_work);
  if (evaluations != small_evaluations)
    datamunge_free(evaluations);
  if (status == DATAMUNGE_OK)
    *result = state;
  return status;
}
