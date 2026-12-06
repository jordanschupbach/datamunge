/** @file square_free.c
 *  @brief Yun's square-free factorization over double coefficients.
 */
#include <datamunge/algebra/square_free.h>

#include <datamunge/algebra/poly_gcd.h>
#include <datamunge/algebra/polynomial.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algebra_SquareFreeFactor_free_array(datamunge_algebra_SquareFreeFactor* factors, size_t count) {
  size_t i;
  if (!factors) return;
  for (i = 0; i < count; ++i) datamunge_free(factors[i].factor);
  datamunge_free(factors);
}

/* q = a / b (quotient only), written to q with capacity max(na, 1); r is scratch of the same size. */
static datamunge_status quotient(const double* a, size_t na, const double* b, size_t nb, double* q, size_t* nq,
                                 double* r) {
  size_t nr;
  return datamunge_algebra_polynomial_divmod(a, na, b, nb, q, nq, r, &nr);
}

datamunge_status datamunge_algebra_square_free_factorization(const double* c, size_t n,
                                                             datamunge_algebra_SquareFreeFactor** out,
                                                             size_t* count) {
  /* Every intermediate polynomial has at most N coefficients. */
  double *buf = NULL, *a, *b, *g, *w, *y, *z, *t, *r;
  size_t N, na, nb, ng, nw, ny, nz, nt, nf = 0, cap, k;
  int i;
  datamunge_algebra_SquareFreeFactor* factors = NULL;
  datamunge_status st = DATAMUNGE_OK;
  *out = NULL;
  *count = 0;
  N = n ? n : 1;
  if (N > ((size_t)-1) / (8 * sizeof(double))) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  buf = (double*)datamunge_alloc(8 * N * sizeof(double));
  if (!buf) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  a = buf;
  b = a + N;
  g = b + N;
  w = g + N;
  y = w + N;
  z = y + N;
  t = z + N;
  r = t + N;
  if (n == 0) {
    a[0] = 0.0;
    na = 1;
  } else {
    memcpy(a, c, n * sizeof(double));
    na = datamunge_algebra_polynomial_trim(a, n);
  }
  if ((int)na - 1 <= 0) goto done;
  cap = na;
  factors = (datamunge_algebra_SquareFreeFactor*)datamunge_alloc(cap * sizeof *factors);
  if (!factors) goto oom;

  nb = datamunge_algebra_polynomial_derivative(a, na, b);
  st = datamunge_algebra_poly_gcd(a, na, b, nb, g, &ng);
  if (st != DATAMUNGE_OK) goto done;
  st = quotient(a, na, g, ng, w, &nw, r);
  if (st != DATAMUNGE_OK) goto done;
  st = quotient(b, nb, g, ng, y, &ny, r);
  if (st != DATAMUNGE_OK) goto done;

  i = 1;
  while ((int)nw - 1 > 0) {
    /* z = y - w' */
    nt = datamunge_algebra_polynomial_derivative(w, nw, t);
    nz = datamunge_algebra_polynomial_add(y, ny, t, nt, 1, z);
    st = datamunge_algebra_poly_gcd(w, nw, z, nz, g, &ng);
    if (st != DATAMUNGE_OK) goto done;
    if ((int)ng - 1 > 0) {
      datamunge_algebra_SquareFreeFactor* f;
      if (nf == cap) {
        datamunge_algebra_SquareFreeFactor* grown =
            (datamunge_algebra_SquareFreeFactor*)datamunge_realloc(factors, 2 * cap * sizeof *factors);
        if (!grown) goto oom;
        factors = grown;
        cap *= 2;
      }
      f = &factors[nf];
      f->factor = (double*)datamunge_alloc(ng * sizeof(double));
      if (!f->factor) goto oom;
      f->factor_size = datamunge_algebra_monic(g, ng, f->factor);
      f->multiplicity = i;
      ++nf;
    }
    st = quotient(w, nw, g, ng, t, &nt, r);
    if (st != DATAMUNGE_OK) goto done;
    memcpy(w, t, nt * sizeof(double));
    nw = nt;
    st = quotient(z, nz, g, ng, y, &ny, r);
    if (st != DATAMUNGE_OK) goto done;
    ++i;
  }
  if (nf) {
    *out = factors;
    *count = nf;
    factors = NULL;
  }
  goto done;
oom:
  st = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
done:
  if (factors)
    for (k = 0; k < nf; ++k) datamunge_free(factors[k].factor);
  datamunge_free(factors);
  datamunge_free(buf);
  return st;
}
