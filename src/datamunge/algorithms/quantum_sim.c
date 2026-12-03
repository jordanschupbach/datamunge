/** @file quantum_sim.c
 *  @brief State-vector gate kernels with Annex G complex products (see quantum_sim.h). */
#include <datamunge/algorithms/quantum_sim.h>
#include <math.h>

typedef datamunge_algorithms_c128 c128;

/** @brief Complex product with C Annex G recovery of infinities (as std::complex<double>). */
static c128 qs_mul(c128 x, c128 y) {
  double a = x.re, b = x.im, c = y.re, d = y.im;
  const double ac = a * c, bd = b * d, ad = a * d, bc = b * c;
  c128 r;
  r.re = ac - bd;
  r.im = ad + bc;
  if (isnan(r.re) && isnan(r.im)) {
    int recalc = 0;
    if (isinf(a) || isinf(b)) {
      a = copysign(isinf(a) ? 1.0 : 0.0, a);
      b = copysign(isinf(b) ? 1.0 : 0.0, b);
      if (isnan(c)) c = copysign(0.0, c);
      if (isnan(d)) d = copysign(0.0, d);
      recalc = 1;
    }
    if (isinf(c) || isinf(d)) {
      c = copysign(isinf(c) ? 1.0 : 0.0, c);
      d = copysign(isinf(d) ? 1.0 : 0.0, d);
      if (isnan(a)) a = copysign(0.0, a);
      if (isnan(b)) b = copysign(0.0, b);
      recalc = 1;
    }
    if (!recalc && (isinf(ac) || isinf(bd) || isinf(ad) || isinf(bc))) {
      if (isnan(a)) a = copysign(0.0, a);
      if (isnan(b)) b = copysign(0.0, b);
      if (isnan(c)) c = copysign(0.0, c);
      if (isnan(d)) d = copysign(0.0, d);
      recalc = 1;
    }
    if (recalc) {
      r.re = INFINITY * (a * c - b * d);
      r.im = INFINITY * (a * d + b * c);
    }
  }
  return r;
}

static c128 qs_add(c128 x, c128 y) {
  c128 r;
  r.re = x.re + y.re;
  r.im = x.im + y.im;
  return r;
}

static c128 qs_c(double re, double im) {
  c128 r;
  r.re = re;
  r.im = im;
  return r;
}

/** @brief std::norm: re^2 + im^2. */
static double qs_norm(c128 z) { return z.re * z.re + z.im * z.im; }

/** @brief std::polar(1, theta). */
static c128 qs_polar(double theta) { return qs_c(1.0 * cos(theta), 1.0 * sin(theta)); }

void datamunge_algorithms_qstate_zero(c128* s, size_t size) {
  for (size_t i = 0; i < size; ++i) s[i] = qs_c(0.0, 0.0);
  if (size) s[0] = qs_c(1.0, 0.0);
}

void datamunge_algorithms_apply_single(c128* s, size_t size, int q, c128 m00, c128 m01, c128 m10, c128 m11) {
  const size_t step = (size_t)1 << q;
  for (size_t i = 0; i < size; ++i)
    if ((i & step) == 0) {
      const c128 a = s[i], b = s[i | step];
      s[i] = qs_add(qs_mul(m00, a), qs_mul(m01, b));
      s[i | step] = qs_add(qs_mul(m10, a), qs_mul(m11, b));
    }
}

void datamunge_algorithms_h_gate(c128* s, size_t size, int q) {
  const double r = 1.0 / sqrt(2.0);
  datamunge_algorithms_apply_single(s, size, q, qs_c(r, 0), qs_c(r, 0), qs_c(r, 0), qs_c(-r, 0));
}

void datamunge_algorithms_x_gate(c128* s, size_t size, int q) {
  datamunge_algorithms_apply_single(s, size, q, qs_c(0, 0), qs_c(1, 0), qs_c(1, 0), qs_c(0, 0));
}

void datamunge_algorithms_phase_gate(c128* s, size_t size, int q, double theta) {
  datamunge_algorithms_apply_single(s, size, q, qs_c(1, 0), qs_c(0, 0), qs_c(0, 0), qs_polar(theta));
}

void datamunge_algorithms_cnot(c128* s, size_t size, int control, int target) {
  const size_t cs = (size_t)1 << control, ts = (size_t)1 << target;
  for (size_t i = 0; i < size; ++i)
    if ((i & cs) && !(i & ts)) {
      const c128 t = s[i];
      s[i] = s[i | ts];
      s[i | ts] = t;
    }
}

void datamunge_algorithms_controlled_phase(c128* s, size_t size, int control, int target, double theta) {
  const size_t cs = (size_t)1 << control, ts = (size_t)1 << target;
  const c128 p = qs_polar(theta);
  for (size_t i = 0; i < size; ++i)
    if ((i & cs) && (i & ts)) s[i] = qs_mul(s[i], p);
}

void datamunge_algorithms_swap_qubits(c128* s, size_t size, int a, int b) {
  if (a == b) return;
  datamunge_algorithms_cnot(s, size, a, b);
  datamunge_algorithms_cnot(s, size, b, a);
  datamunge_algorithms_cnot(s, size, a, b);
}

double datamunge_algorithms_prob_one(const c128* s, size_t size, int q) {
  const size_t step = (size_t)1 << q;
  double p = 0.0;
  for (size_t i = 0; i < size; ++i)
    if (i & step) p += qs_norm(s[i]);
  return p;
}

void datamunge_algorithms_probabilities(const c128* s, size_t size, double* out) {
  for (size_t i = 0; i < size; ++i) out[i] = qs_norm(s[i]);
}

size_t datamunge_algorithms_most_probable(const c128* s, size_t size) {
  size_t best = 0;
  double bp = -1.0;
  for (size_t i = 0; i < size; ++i) {
    const double p = qs_norm(s[i]);
    if (p > bp) {
      bp = p;
      best = i;
    }
  }
  return best;
}
