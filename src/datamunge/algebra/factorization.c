/** @file factorization.c
 *  @brief Real factorization behind datamunge/algebra/factorization.h. */
#include <datamunge/algebra/factorization.h>
#include <datamunge/algebra/polynomial_roots.h>
#include <datamunge/algebra/square_free.h>
#include <math.h>
#include <stdbool.h>

#include "detail/poly_buf.h"

static void put_linear(datamunge_algebra_RealFactor* f, double re, int multiplicity) {
  f->factor[0] = -re;
  f->factor[1] = 1.0;
  f->factor[2] = 0.0;
  f->factor_size = 2;
  f->multiplicity = multiplicity;
}

datamunge_status datamunge_algebra_factor_over_reals(const double* c, size_t n, double conjugate_tolerance,
                                                     datamunge_algebra_RealFactor** out, size_t* count,
                                                     double* leading_coefficient) {
  *out = NULL;
  *count = 0;
  dm_poly p = DM_POLY_INIT;
  DATAMUNGE_TRY(dm_poly_from(&p, c, n));
  if (dm_poly_is_zero(&p) || dm_poly_degree(&p) <= 0) {
    *leading_coefficient = dm_poly_is_zero(&p) ? 0.0 : dm_poly_coefficient(&p, 0);
    dm_poly_free(&p);
    return DATAMUNGE_OK;
  }
  const double lead = dm_poly_coefficient(&p, dm_poly_degree(&p));

  datamunge_algebra_SquareFreeFactor* sf = NULL;
  size_t nsf = 0;
  datamunge_algebra_RealFactor* factors = NULL;
  datamunge_algebra_Complex* roots = NULL;
  bool* used = NULL;
  size_t nf = 0;
  datamunge_status st = datamunge_algebra_square_free_factorization(p.c, p.n, &sf, &nsf);
  if (st != DATAMUNGE_OK) goto done;
  {
    /* Each piece contributes at most its degree factors. */
    size_t cap = 0;
    for (size_t s = 0; s < nsf; ++s) cap += sf[s].factor_size;
    factors = (datamunge_algebra_RealFactor*)datamunge_alloc((cap ? cap : 1) * sizeof *factors);
    if (!factors) {
      st = dm_poly_no_memory();
      goto done;
    }
  }
  for (size_t s = 0; s < nsf; ++s) {
    size_t nr = 0;
    st = datamunge_algebra_complex_roots(sf[s].factor, sf[s].factor_size, 200, 1e-12, &roots, &nr);
    if (st != DATAMUNGE_OK) goto done;
    used = (bool*)datamunge_alloc(nr ? nr : 1);
    if (!used) {
      st = dm_poly_no_memory();
      goto done;
    }
    for (size_t i = 0; i < nr; ++i) used[i] = false;
    const int mult = sf[s].multiplicity;
    for (size_t i = 0; i < nr; ++i) {
      if (used[i]) continue;
      used[i] = true;
      if (fabs(roots[i].im) <= conjugate_tolerance) {
        put_linear(&factors[nf++], roots[i].re, mult);
        continue;
      }
      bool paired = false;
      for (size_t j = i + 1; j < nr; ++j) {
        if (used[j]) continue;
        if (fabs(roots[j].re - roots[i].re) <= conjugate_tolerance &&
            fabs(roots[j].im + roots[i].im) <= conjugate_tolerance) {
          used[j] = true;
          const double b = -2.0 * roots[i].re;
          const double cc = roots[i].re * roots[i].re + roots[i].im * roots[i].im;
          datamunge_algebra_RealFactor* f = &factors[nf++];
          f->factor[0] = cc;
          f->factor[1] = b;
          f->factor[2] = 1.0;
          f->factor_size = 3;
          f->multiplicity = mult;
          paired = true;
          break;
        }
      }
      /* Unpaired non-real root (numerical noise at the tolerance boundary): treat as real. */
      if (!paired) put_linear(&factors[nf++], roots[i].re, mult);
    }
    datamunge_free(used);
    used = NULL;
    datamunge_free(roots);
    roots = NULL;
  }
  *out = factors;
  *count = nf;
  *leading_coefficient = lead;
  factors = NULL;
done:
  datamunge_free(used);
  datamunge_free(roots);
  datamunge_free(factors);
  datamunge_algebra_SquareFreeFactor_free_array(sf, nsf);
  dm_poly_free(&p);
  return st;
}
