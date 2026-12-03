/** @file calculus.c
 *  @brief Adaptive Simpson quadrature and Taylor series of expressions (calculus.h). */
#include <datamunge/algebra/calculus.h>

#include <math.h>

/** @brief f(x) with only @p var bound. */
static datamunge_status at(const datamunge_algebra_ExprNode* f, datamunge_text var, double x, double* out,
                           const datamunge_algebra_ExprNode** unbound) {
  return datamunge_algebra_ExprNode_evaluate(f, &var, 1, &x, 1, out, unbound);
}

datamunge_status datamunge_algebra_simpson_estimate(const datamunge_algebra_ExprNode* f, datamunge_text var, double a,
                                                    double b, double* out,
                                                    const datamunge_algebra_ExprNode** unbound) {
  double fa, fb, fm;
  DATAMUNGE_TRY(at(f, var, a, &fa, unbound));
  DATAMUNGE_TRY(at(f, var, b, &fb, unbound));
  DATAMUNGE_TRY(at(f, var, (a + b) / 2.0, &fm, unbound));
  *out = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_adaptive_simpson_recurse(const datamunge_algebra_ExprNode* f, datamunge_text var,
                                                            double a, double b, double whole, double tol, int depth,
                                                            double* out,
                                                            const datamunge_algebra_ExprNode** unbound) {
  const double m = (a + b) / 2.0;
  double left, right, delta, lo, hi;
  DATAMUNGE_TRY(datamunge_algebra_simpson_estimate(f, var, a, m, &left, unbound));
  DATAMUNGE_TRY(datamunge_algebra_simpson_estimate(f, var, m, b, &right, unbound));
  delta = left + right - whole;
  if (depth <= 0 || fabs(delta) <= 15.0 * tol) {
    *out = left + right + delta / 15.0;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(datamunge_algebra_adaptive_simpson_recurse(f, var, a, m, left, tol / 2.0, depth - 1, &lo, unbound));
  DATAMUNGE_TRY(datamunge_algebra_adaptive_simpson_recurse(f, var, m, b, right, tol / 2.0, depth - 1, &hi, unbound));
  *out = lo + hi;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algebra_definite_integral(const datamunge_algebra_ExprNode* f, datamunge_text var, double a,
                                                     double b, double tolerance, int max_depth, double* out,
                                                     const datamunge_algebra_ExprNode** unbound) {
  double whole, r;
  if (unbound) *unbound = NULL;
  if (a == b) {
    *out = 0.0;
    return DATAMUNGE_OK;
  }
  if (a > b) {
    DATAMUNGE_TRY(datamunge_algebra_definite_integral(f, var, b, a, tolerance, max_depth, &r, unbound));
    *out = -r;
    return DATAMUNGE_OK;
  }
  DATAMUNGE_TRY(datamunge_algebra_simpson_estimate(f, var, a, b, &whole, unbound));
  return datamunge_algebra_adaptive_simpson_recurse(f, var, a, b, whole, tolerance, max_depth, out, unbound);
}

datamunge_status datamunge_algebra_taylor_series(const datamunge_algebra_ExprNode* f, datamunge_text var,
                                                 double center, int order, double* coefficients,
                                                 const datamunge_algebra_ExprNode** unbound) {
  datamunge_algebra_ExprNode* current;
  double factorial = 1.0;
  datamunge_status s = DATAMUNGE_OK;
  int k;
  if (unbound) *unbound = NULL;
  if (order < 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "taylor_series: order must be nonnegative");
  current = (datamunge_algebra_ExprNode*)f;
  datamunge_algebra_ExprNode_retain(current);
  for (k = 0; k <= order; ++k) {
    double v;
    if ((s = at(current, var, center, &v, unbound)) != DATAMUNGE_OK) break;
    coefficients[k] = v / factorial;
    if (k < order) {
      datamunge_algebra_ExprNode *d, *next;
      if ((s = datamunge_algebra_ExprNode_differentiate(current, var, &d)) != DATAMUNGE_OK) break;
      s = datamunge_algebra_ExprNode_simplify(d, &next);
      datamunge_algebra_ExprNode_release(d);
      if (s != DATAMUNGE_OK) break;
      datamunge_algebra_ExprNode_release(current);
      current = next;
      factorial *= (double)(k + 1);
    }
  }
  datamunge_algebra_ExprNode_release(current);
  return s;
}
