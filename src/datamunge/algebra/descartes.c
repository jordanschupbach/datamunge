/** @file descartes.c
 *  @brief Descartes' rule of signs.
 */
#include <datamunge/algebra/descartes.h>

#include <stdbool.h>

/** @brief Sign changes of c, with odd-degree coefficients negated when @p flip. */
static int sign_changes(const double* c, size_t n, bool flip) {
  int changes = 0;
  int prev_sign = 0;
  for (size_t i = n; i-- > 0;) {
    const double v = (flip && (i % 2 == 1)) ? -c[i] : c[i];
    if (v == 0.0) continue;
    const int s = v > 0 ? 1 : -1;
    if (prev_sign != 0 && s != prev_sign) ++changes;
    prev_sign = s;
  }
  return changes;
}

int datamunge_algebra_descartes_sign_changes(const double* c, size_t n) { return sign_changes(c, n, false); }

int datamunge_algebra_descartes_negative_root_bound(const double* c, size_t n) { return sign_changes(c, n, true); }
