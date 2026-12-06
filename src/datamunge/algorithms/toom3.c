/** @file toom3.c
 *  @brief Exact Toom-3/Karatsuba/schoolbook recursion and decimal carry (C port of toom3.cpp).
 *
 *  Coefficients are portable signed 128-bit values with the overflow semantics of GCC's
 *  __builtin_*_overflow on __int128. Temporaries live in one stack-like arena addressed by
 *  offsets: each recursive call releases its temporaries and moves its result down. Where the
 *  C++ evaluated several counted arguments of one call, the order below follows GCC's
 *  right-to-left argument evaluation. */
#include <datamunge/algorithms/toom3.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

#include "../base/platform/int128.h"

typedef struct Wide {
  uint64_t lo;
  uint64_t hi; /* two's complement */
} Wide;

static int wide_neg_sign(Wide a) { return (a.hi >> 63) != 0; }
static int wide_is_zero(Wide a) { return a.lo == 0 && a.hi == 0; }

static Wide wide_from(long long v) {
  Wide w;
  w.lo = (uint64_t)v;
  w.hi = v < 0 ? UINT64_MAX : 0;
  return w;
}

static Wide wide_add_raw(Wide a, Wide b) {
  Wide r;
  r.lo = a.lo + b.lo;
  r.hi = a.hi + b.hi + (r.lo < a.lo);
  return r;
}

static Wide wide_negate(Wide a) {
  Wide r;
  r.lo = ~a.lo + 1;
  r.hi = ~a.hi + (r.lo == 0);
  return r;
}

/* |a| as an unsigned 128-bit value (2^127 for the minimum). */
static Wide wide_mag(Wide a) { return wide_neg_sign(a) ? wide_negate(a) : a; }

/* Unsigned 128-bit division by a small divisor; returns the remainder. */
static unsigned udiv_small(Wide* v, unsigned d) {
  uint64_t parts[4] = {v->hi >> 32, v->hi & 0xffffffffu, v->lo >> 32, v->lo & 0xffffffffu}, rem = 0;
  int j;
  for (j = 0; j < 4; ++j) {
    uint64_t cur = (rem << 32) | parts[j];
    parts[j] = cur / d;
    rem = cur % d;
  }
  v->hi = (parts[0] << 32) | parts[1];
  v->lo = (parts[2] << 32) | parts[3];
  return (unsigned)rem;
}

/* Signed truncating division and remainder by a small positive divisor (C++ / and %). */
static Wide wide_div_small(Wide a, unsigned d, int* rem) {
  int neg = wide_neg_sign(a);
  Wide m = wide_mag(a);
  unsigned r = udiv_small(&m, d);
  *rem = neg ? -(int)r : (int)r;
  return neg ? wide_negate(m) : m;
}

#define TOOM_DIGITS 44

static void decimal(Wide x, char* out) {
  char digits[TOOM_DIGITS];
  size_t k = 0, i = 0;
  int neg = wide_neg_sign(x);
  Wide m = wide_mag(x);
  do digits[k++] = (char)('0' + udiv_small(&m, 10));
  while (!wide_is_zero(m));
  if (neg) out[i++] = '-';
  while (k) out[i++] = digits[--k];
  out[i] = '\0';
}

typedef struct Coeffs {
  size_t off, n;
} Coeffs;

typedef struct Ctx {
  const datamunge_algorithms_ToomOptions* o;
  datamunge_algorithms_ToomRun* r;
  size_t retained, step_cap;
  int capture;
  Wide* data;
  size_t top, cap;
} Ctx;

#define AT(c, v, i) ((c)->data[(v).off + (i)])

static datamunge_status oom(void) { return datamunge_error(DATAMUNGE_NO_MEMORY, "Toom: out of memory"); }

static datamunge_status alloc_coeffs(Ctx* c, size_t n, Coeffs* out) {
  size_t i;
  if (n > SIZE_MAX / sizeof(Wide) - c->top) return oom();
  if (c->top + n > c->cap) {
    size_t cap = c->cap ? c->cap : 1024;
    Wide* g;
    while (cap < c->top + n) cap *= 2;
    g = (Wide*)datamunge_realloc(c->data, cap * sizeof(Wide));
    if (!g) return oom();
    c->data = g;
    c->cap = cap;
  }
  out->off = c->top;
  out->n = n;
  c->top += n;
  for (i = 0; i < n; ++i) c->data[out->off + i] = wide_from(0);
  return DATAMUNGE_OK;
}

/* Releases everything above mark and moves r down to it. */
static Coeffs pop_to(Ctx* c, size_t mark, Coeffs r) {
  Coeffs out;
  memmove(c->data + mark, c->data + r.off, r.n * sizeof(Wide));
  out.off = mark;
  out.n = r.n;
  c->top = mark + r.n;
  return out;
}

static datamunge_status count(Ctx* c) {
  if (c->r->operations == SIZE_MAX || (c->o->max_operations && c->r->operations >= c->o->max_operations))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom arithmetic work");
  ++c->r->operations;
  return DATAMUNGE_OK;
}

static datamunge_status plus(Ctx* c, Wide a, Wide b, Wide* out) {
  Wide x;
  DATAMUNGE_TRY(count(c));
  x = wide_add_raw(a, b);
  if (wide_neg_sign(a) == wide_neg_sign(b) && wide_neg_sign(x) != wide_neg_sign(a))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Toom coefficient addition");
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status minus(Ctx* c, Wide a, Wide b, Wide* out) {
  Wide x;
  DATAMUNGE_TRY(count(c));
  x = wide_add_raw(a, wide_negate(b));
  if (wide_neg_sign(a) != wide_neg_sign(b) && wide_neg_sign(x) != wide_neg_sign(a))
    return datamunge_error(DATAMUNGE_OVERFLOW, "Toom coefficient subtraction");
  *out = x;
  return DATAMUNGE_OK;
}

static datamunge_status times(Ctx* c, Wide a, Wide b, Wide* out) {
  Wide ma, mb, m = {0};
  int neg, overflow = 0;
  uint64_t low, high;
  DATAMUNGE_TRY(count(c));
  ma = wide_mag(a);
  mb = wide_mag(b);
  neg = wide_neg_sign(a) != wide_neg_sign(b);
  if (ma.hi && mb.hi) {
    overflow = 1;
  } else {
    uint64_t cross_hi, cross_lo, sum;
    high = datamunge_mul64(ma.lo, mb.lo, &low);
    cross_hi = ma.hi ? datamunge_mul64(ma.hi, mb.lo, &cross_lo) : datamunge_mul64(ma.lo, mb.hi, &cross_lo);
    sum = high + cross_lo;
    if (cross_hi || sum < high) overflow = 1;
    m.lo = low;
    m.hi = sum;
  }
  if (!overflow) {
    if (wide_is_zero(m)) neg = 0;
    if (m.hi >> 63) /* magnitude >= 2^127: only exactly -2^127 fits */
      overflow = !(neg && m.hi == ((uint64_t)1 << 63) && m.lo == 0);
  }
  if (overflow) return datamunge_error(DATAMUNGE_OVERFLOW, "Toom coefficient multiplication");
  *out = neg ? wide_negate(m) : m;
  return DATAMUNGE_OK;
}

static datamunge_status divide_exact(Ctx* c, Wide a, unsigned b, Wide* out) {
  int rem;
  Wide q;
  DATAMUNGE_TRY(count(c));
  q = wide_div_small(a, b, &rem);
  if (rem) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Toom nonexact interpolation");
  *out = q;
  return DATAMUNGE_OK;
}

static datamunge_status slice(Ctx* c, Coeffs a, size_t lo, size_t k, Coeffs* out) {
  size_t length, i;
  if (lo >= a.n || k == 0) return alloc_coeffs(c, 1, out);
  length = k < a.n - lo ? k : a.n - lo;
  DATAMUNGE_TRY(alloc_coeffs(c, length, out));
  for (i = 0; i < length; ++i) AT(c, *out, i) = AT(c, a, lo + i);
  return DATAMUNGE_OK;
}

static datamunge_status add(Ctx* c, Coeffs a, Coeffs b, int subtract, Coeffs* out) {
  size_t i;
  DATAMUNGE_TRY(alloc_coeffs(c, a.n > b.n ? a.n : b.n, out));
  for (i = 0; i < a.n; ++i) AT(c, *out, i) = AT(c, a, i);
  for (i = 0; i < b.n; ++i) {
    Wide x;
    if (subtract) DATAMUNGE_TRY(minus(c, AT(c, *out, i), AT(c, b, i), &x));
    else DATAMUNGE_TRY(plus(c, AT(c, *out, i), AT(c, b, i), &x));
    AT(c, *out, i) = x;
  }
  return DATAMUNGE_OK;
}

static datamunge_status scale(Ctx* c, Coeffs a, int b, Coeffs* out) {
  size_t i;
  DATAMUNGE_TRY(alloc_coeffs(c, a.n, out));
  for (i = 0; i < a.n; ++i) {
    Wide x;
    DATAMUNGE_TRY(times(c, AT(c, a, i), wide_from(b), &x));
    AT(c, *out, i) = x;
  }
  return DATAMUNGE_OK;
}

static datamunge_status divide(Ctx* c, Coeffs a, unsigned b, Coeffs* out) {
  size_t i;
  DATAMUNGE_TRY(alloc_coeffs(c, a.n, out));
  for (i = 0; i < a.n; ++i) {
    Wide x;
    DATAMUNGE_TRY(divide_exact(c, AT(c, a, i), b, &x));
    AT(c, *out, i) = x;
  }
  return DATAMUNGE_OK;
}

static datamunge_status shift(Ctx* c, Coeffs a, size_t k, Coeffs* out) {
  size_t i;
  if (k > SIZE_MAX - a.n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom shifted geometry");
  DATAMUNGE_TRY(alloc_coeffs(c, a.n + k, out));
  for (i = 0; i < a.n; ++i) AT(c, *out, k + i) = AT(c, a, i);
  return DATAMUNGE_OK;
}

/* ---- capture ---- */

static void free_coeff_strings(datamunge_algorithms_ToomCoefficients* s) {
  datamunge_free(s->values);
  s->values = NULL;
  s->count = 0;
}

static void free_step(datamunge_algorithms_ToomStep* s) {
  size_t k;
  free_coeff_strings(&s->left);
  free_coeff_strings(&s->right);
  for (k = 0; k < 5; ++k) {
    free_coeff_strings(&s->products[k]);
    free_coeff_strings(&s->interpolated[k]);
  }
  free_coeff_strings(&s->result);
}

void datamunge_algorithms_ToomRun_free(datamunge_algorithms_ToomRun* run) {
  size_t k;
  if (!run) return;
  for (k = 0; k < run->step_count; ++k) free_step(&run->steps[k]);
  datamunge_free(run->steps);
  datamunge_free(run->value);
  memset(run, 0, sizeof *run);
}

/* One block: n string pointers followed by n fixed-width string slots. */
static datamunge_status strings(Ctx* c, Coeffs a, datamunge_algorithms_ToomCoefficients* out) {
  size_t mh = c->o->max_history_values, i;
  char* text;
  if (a.n > SIZE_MAX - c->retained || (mh && (c->retained > mh || a.n > mh - c->retained)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom captured coefficients");
  c->retained += a.n;
  if (a.n > SIZE_MAX / (sizeof(char*) + TOOM_DIGITS)) return oom();
  out->values = (char**)datamunge_alloc(a.n * (sizeof(char*) + TOOM_DIGITS) + 1);
  if (!out->values) return oom();
  out->count = a.n;
  text = (char*)(out->values + a.n);
  for (i = 0; i < a.n; ++i) {
    out->values[i] = text + i * TOOM_DIGITS;
    decimal(AT(c, a, i), out->values[i]);
  }
  return DATAMUNGE_OK;
}

static datamunge_status record(Ctx* c, const char* kind, size_t depth, size_t split, Coeffs a, Coeffs b, Coeffs out,
                               const Coeffs* products, const Coeffs* coefficients) {
  datamunge_algorithms_ToomRun* r = c->r;
  datamunge_algorithms_ToomStep* s;
  size_t mh = c->o->max_history_values, k;
  if (c->o->max_records && r->step_count >= c->o->max_records)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom records");
  if (c->retained == SIZE_MAX || (mh && c->retained >= mh))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom record units");
  ++c->retained;
  if (r->step_count == c->step_cap) {
    size_t cap = c->step_cap ? 2 * c->step_cap : 64;
    datamunge_algorithms_ToomStep* g = (datamunge_algorithms_ToomStep*)datamunge_realloc(r->steps, cap * sizeof *g);
    if (!g) return oom();
    r->steps = g;
    c->step_cap = cap;
  }
  s = &r->steps[r->step_count++]; /* counted now so a partial step is released with the run */
  memset(s, 0, sizeof *s);
  s->kind = kind;
  s->depth = depth;
  s->split = split;
  DATAMUNGE_TRY(strings(c, a, &s->left));
  DATAMUNGE_TRY(strings(c, b, &s->right));
  if (products) {
    for (k = 0; k < 5; ++k) DATAMUNGE_TRY(strings(c, products[k], &s->products[k]));
    s->product_count = 5;
  }
  if (coefficients) {
    for (k = 0; k < 5; ++k) DATAMUNGE_TRY(strings(c, coefficients[k], &s->interpolated[k]));
    s->interpolated_count = 5;
  }
  return strings(c, out, &s->result);
}

/* ---- recursion ---- */

static datamunge_status schoolbook(Ctx* c, Coeffs a, Coeffs b, size_t depth, Coeffs* out) {
  size_t mark = c->top, i, j;
  Coeffs r;
  if (a.n > SIZE_MAX - b.n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom leaf geometry");
  ++c->r->schoolbook_calls;
  DATAMUNGE_TRY(alloc_coeffs(c, a.n + b.n, &r));
  for (i = 0; i < a.n; ++i)
    for (j = 0; j < b.n; ++j) {
      Wide product = {0}, x;
      DATAMUNGE_TRY(times(c, AT(c, a, i), AT(c, b, j), &product));
      ++c->r->scalar_products;
      DATAMUNGE_TRY(plus(c, AT(c, r, i + j), product, &x));
      AT(c, r, i + j) = x;
    }
  if (c->capture) DATAMUNGE_TRY(record(c, "schoolbook", depth, 0, a, b, r, NULL, NULL));
  *out = pop_to(c, mark, r);
  return DATAMUNGE_OK;
}

static datamunge_status karatsuba(Ctx* c, Coeffs a, Coeffs b, size_t depth, Coeffs* out) {
  size_t n = a.n > b.n ? a.n : b.n, half, mark = c->top;
  Coeffs a0, a1, b0, b1, z0, z1, z2, sa, sb, t, s1, s2, r;
  if (n <= c->o->karatsuba_leaf) return schoolbook(c, a, b, depth, out);
  ++c->r->karatsuba_calls;
  half = n / 2;
  DATAMUNGE_TRY(slice(c, a, 0, half, &a0));
  DATAMUNGE_TRY(slice(c, a, half, n - half, &a1));
  DATAMUNGE_TRY(slice(c, b, 0, half, &b0));
  DATAMUNGE_TRY(slice(c, b, half, n - half, &b1));
  DATAMUNGE_TRY(karatsuba(c, a0, b0, depth + 1, &z0));
  DATAMUNGE_TRY(karatsuba(c, a1, b1, depth + 1, &z2));
  DATAMUNGE_TRY(add(c, b0, b1, 0, &sb)); /* right argument first */
  DATAMUNGE_TRY(add(c, a0, a1, 0, &sa));
  DATAMUNGE_TRY(karatsuba(c, sa, sb, depth + 1, &z1));
  DATAMUNGE_TRY(add(c, z1, z0, 1, &t));
  DATAMUNGE_TRY(add(c, t, z2, 1, &z1));
  DATAMUNGE_TRY(shift(c, z2, 2 * half, &s2)); /* right argument first */
  DATAMUNGE_TRY(shift(c, z1, half, &s1));
  DATAMUNGE_TRY(add(c, z0, s1, 0, &t));
  DATAMUNGE_TRY(add(c, t, s2, 0, &r));
  while (r.n > 1 && wide_is_zero(AT(c, r, r.n - 1))) --r.n;
  if (c->capture) DATAMUNGE_TRY(record(c, "karatsuba", depth, half, a, b, r, NULL, NULL));
  *out = pop_to(c, mark, r);
  return DATAMUNGE_OK;
}

/* add(add(x0, scale(x1, 2)), scale(x2, 4)) with GCC's right-to-left argument order. */
static datamunge_status eval2(Ctx* c, Coeffs x0, Coeffs x1, Coeffs x2, Coeffs* out) {
  Coeffs s4, s2, t;
  DATAMUNGE_TRY(scale(c, x2, 4, &s4));
  DATAMUNGE_TRY(scale(c, x1, 2, &s2));
  DATAMUNGE_TRY(add(c, x0, s2, 0, &t));
  return add(c, t, s4, 0, out);
}

static datamunge_status toom(Ctx* c, Coeffs a, Coeffs b, size_t depth, Coeffs* out) {
  size_t n = a.n > b.n ? a.n : b.n, k, mark = c->top;
  Coeffs a0, a1, a2, b0, b1, b2, p1, pm1, p2, q1, qm1, q2, w[5], cc[5], s, t, u, v, r;
  if (n <= c->o->toom_leaf) return karatsuba(c, a, b, depth, out);
  ++c->r->toom_calls;
  k = n / 3 + (n % 3 != 0);
  DATAMUNGE_TRY(slice(c, a, 0, k, &a0));
  DATAMUNGE_TRY(slice(c, a, k, k, &a1));
  DATAMUNGE_TRY(slice(c, a, 2 * k, k, &a2));
  DATAMUNGE_TRY(slice(c, b, 0, k, &b0));
  DATAMUNGE_TRY(slice(c, b, k, k, &b1));
  DATAMUNGE_TRY(slice(c, b, 2 * k, k, &b2));
  DATAMUNGE_TRY(add(c, a0, a1, 0, &t));
  DATAMUNGE_TRY(add(c, t, a2, 0, &p1));
  DATAMUNGE_TRY(add(c, a0, a1, 1, &t));
  DATAMUNGE_TRY(add(c, t, a2, 0, &pm1));
  DATAMUNGE_TRY(eval2(c, a0, a1, a2, &p2));
  DATAMUNGE_TRY(add(c, b0, b1, 0, &t));
  DATAMUNGE_TRY(add(c, t, b2, 0, &q1));
  DATAMUNGE_TRY(add(c, b0, b1, 1, &t));
  DATAMUNGE_TRY(add(c, t, b2, 0, &qm1));
  DATAMUNGE_TRY(eval2(c, b0, b1, b2, &q2));
  DATAMUNGE_TRY(toom(c, a0, b0, depth + 1, &w[0]));
  DATAMUNGE_TRY(toom(c, p1, q1, depth + 1, &w[1]));
  DATAMUNGE_TRY(toom(c, pm1, qm1, depth + 1, &w[2]));
  DATAMUNGE_TRY(toom(c, p2, q2, depth + 1, &w[3]));
  DATAMUNGE_TRY(toom(c, a2, b2, depth + 1, &w[4]));
  cc[0] = w[0];
  cc[4] = w[4];
  /* c2 = (w1 + w2) / 2 - c0 - c4 */
  DATAMUNGE_TRY(add(c, w[1], w[2], 0, &t));
  DATAMUNGE_TRY(divide(c, t, 2, &u));
  DATAMUNGE_TRY(add(c, u, cc[0], 1, &t));
  DATAMUNGE_TRY(add(c, t, cc[4], 1, &cc[2]));
  /* s = (w1 - w2) / 2 */
  DATAMUNGE_TRY(add(c, w[1], w[2], 1, &t));
  DATAMUNGE_TRY(divide(c, t, 2, &s));
  /* t = ((w3 - c0) - 4 c2 - 16 c4) / 2, right arguments first */
  DATAMUNGE_TRY(scale(c, cc[4], 16, &v));
  DATAMUNGE_TRY(scale(c, cc[2], 4, &u));
  DATAMUNGE_TRY(add(c, w[3], cc[0], 1, &t));
  DATAMUNGE_TRY(add(c, t, u, 1, &u));
  DATAMUNGE_TRY(add(c, u, v, 1, &t));
  DATAMUNGE_TRY(divide(c, t, 2, &t));
  /* c3 = (t - s) / 3, c1 = s - c3 */
  DATAMUNGE_TRY(add(c, t, s, 1, &u));
  DATAMUNGE_TRY(divide(c, u, 3, &cc[3]));
  DATAMUNGE_TRY(add(c, s, cc[3], 1, &cc[1]));
  /* r = c0 + c1 x^k + c2 x^2k + c3 x^3k + c4 x^4k (shifts are uncounted and cannot fail here) */
  DATAMUNGE_TRY(shift(c, cc[1], k, &u));
  DATAMUNGE_TRY(add(c, cc[0], u, 0, &r));
  DATAMUNGE_TRY(shift(c, cc[2], 2 * k, &u));
  DATAMUNGE_TRY(add(c, r, u, 0, &r));
  DATAMUNGE_TRY(shift(c, cc[3], 3 * k, &u));
  DATAMUNGE_TRY(add(c, r, u, 0, &r));
  DATAMUNGE_TRY(shift(c, cc[4], 4 * k, &u));
  DATAMUNGE_TRY(add(c, r, u, 0, &r));
  if (c->capture) DATAMUNGE_TRY(record(c, "toom3", depth, k, a, b, r, w, cc));
  *out = pop_to(c, mark, r);
  return DATAMUNGE_OK;
}

static datamunge_status parse(Ctx* c, const char* s, size_t len, Coeffs* out) {
  size_t i;
  if (!len) return alloc_coeffs(c, 1, out);
  DATAMUNGE_TRY(alloc_coeffs(c, len, out));
  for (i = 0; i < len; ++i) AT(c, *out, i) = wide_from(s[len - 1 - i] - '0');
  return DATAMUNGE_OK;
}

datamunge_algorithms_ToomOptions datamunge_algorithms_ToomOptions_default(void) {
  datamunge_algorithms_ToomOptions o = {10000, 48, 32, 100000000, 100000, 1000000};
  return o;
}

static datamunge_status carry_out(Ctx* c, Coeffs coefficients, char** value) {
  Wide carry = wide_from(0);
  size_t i, len = 0, cap = coefficients.n + 48;
  char* rev = (char*)datamunge_alloc(cap + 1);
  if (!rev) return oom();
#define CHECKED(expr)                     \
  do {                                    \
    datamunge_status st_ = (expr);        \
    if (st_ != DATAMUNGE_OK) {            \
      datamunge_free(rev);                \
      return st_;                         \
    }                                     \
  } while (0)
  for (i = 0; i < coefficients.n; ++i) {
    Wide total = {0}, diff = {0};
    int digit, ignored;
    CHECKED(plus(c, AT(c, coefficients, i), carry, &total));
    (void)wide_div_small(total, 10, &digit); /* digit = total % 10 */
    if (digit < 0) digit += 10;
    CHECKED(minus(c, total, wide_from(digit), &diff));
    carry = wide_div_small(diff, 10, &ignored);
    rev[len++] = (char)('0' + digit);
  }
  if (wide_neg_sign(carry)) {
    datamunge_free(rev);
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Toom negative final carry");
  }
  while (!wide_is_zero(carry)) {
    int d;
    CHECKED(count(c));
    carry = wide_div_small(carry, 10, &d);
    rev[len++] = (char)('0' + d); /* the carry is below 2^127, so at most 39 more digits */
  }
#undef CHECKED
  while (len > 1 && rev[len - 1] == '0') --len;
  for (i = 0; i < len / 2; ++i) {
    char t = rev[i];
    rev[i] = rev[len - 1 - i];
    rev[len - 1 - i] = t;
  }
  rev[len] = '\0';
  *value = rev;
  return DATAMUNGE_OK;
}

static datamunge_status execute(const char* a, size_t a_len, const char* b, size_t b_len,
                                const datamunge_algorithms_ToomOptions* options, int capture,
                                datamunge_algorithms_ToomRun* out) {
  datamunge_algorithms_ToomOptions o = options ? *options : datamunge_algorithms_ToomOptions_default();
  datamunge_algorithms_ToomRun r;
  datamunge_status st;
  Ctx c;
  Coeffs pa, pb, product;
  size_t i;
  memset(out, 0, sizeof *out);
  if (!o.toom_leaf || !o.karatsuba_leaf) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Toom positive crossovers");
  if (o.max_digits && (a_len > o.max_digits || b_len > o.max_digits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Toom complete digits");
  for (i = 0; i < a_len; ++i)
    if ((unsigned char)a[i] < '0' || (unsigned char)a[i] > '9')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Toom decimal bytes");
  for (i = 0; i < b_len; ++i)
    if ((unsigned char)b[i] < '0' || (unsigned char)b[i] > '9')
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Toom decimal bytes");
  memset(&r, 0, sizeof r);
  memset(&c, 0, sizeof c);
  c.o = &o;
  c.r = &r;
  c.capture = capture;
  if ((st = parse(&c, a, a_len, &pa)) == DATAMUNGE_OK && (st = parse(&c, b, b_len, &pb)) == DATAMUNGE_OK &&
      (st = toom(&c, pa, pb, 0, &product)) == DATAMUNGE_OK)
    st = carry_out(&c, product, &r.value);
  datamunge_free(c.data);
  if (st != DATAMUNGE_OK) {
    datamunge_algorithms_ToomRun_free(&r);
    return st;
  }
  *out = r;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_toom3_run(const char* a, size_t a_len, const char* b, size_t b_len,
                                                const datamunge_algorithms_ToomOptions* options,
                                                datamunge_algorithms_ToomRun* out) {
  return execute(a, a_len, b, b_len, options, 0, out);
}

datamunge_status datamunge_algorithms_toom3_trace(const char* a, size_t a_len, const char* b, size_t b_len,
                                                  const datamunge_algorithms_ToomOptions* options,
                                                  datamunge_algorithms_ToomRun* out) {
  return execute(a, a_len, b, b_len, options, 1, out);
}
