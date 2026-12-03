/** @file karatsuba.c
 *  @brief Decimal Karatsuba arithmetic with checked entry and leaf-work capture (see karatsuba.h). */
#include <datamunge/algorithms/karatsuba.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>
#include <string.h>

/** @brief Owned little-endian decimal digits. */
typedef struct kara_digits {
  int* d;   /**< Digits. */
  size_t n; /**< Count. */
} kara_digits;

/** @brief Per-run state. */
typedef struct kara_run {
  datamunge_algorithms_KaratsubaOptions o;    /**< Ceilings. */
  datamunge_algorithms_KaratsubaWork work;    /**< Counters. */
  bool capture;                               /**< Whether calls are recorded. */
  datamunge_algorithms_KaratsubaCall* calls;  /**< Records. */
  size_t call_count;                          /**< Used records. */
  size_t call_cap;                            /**< Capacity. */
} kara_run;

/** @brief Allocates @p n digits (at least one slot). */
static datamunge_status kara_new(kara_digits* v, size_t n) {
  if (n > (size_t)PTRDIFF_MAX / sizeof(int)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba digit storage");
  v->d = datamunge_alloc((n ? n : 1) * sizeof(int));
  v->n = n;
  return v->d ? DATAMUNGE_OK : DATAMUNGE_NO_MEMORY;
}

/** @brief Releases digits. */
static void kara_drop(kara_digits* v) {
  datamunge_free(v->d);
  v->d = NULL;
  v->n = 0;
}

/** @brief Drops high zero digits, keeping at least one. */
static void kara_trim(kara_digits* v) {
  while (v->n > 1 && v->d[v->n - 1] == 0) --v->n;
}

/** @brief Copies digits [lo, hi) of @p a. */
static datamunge_status kara_slice(const kara_digits* a, size_t lo, size_t hi, kara_digits* out) {
  DATAMUNGE_TRY(kara_new(out, hi - lo));
  if (hi > lo) memcpy(out->d, a->d + lo, (hi - lo) * sizeof(int));
  return DATAMUNGE_OK;
}

/** @brief Exact sum, keeping the highest input positions unless the carry grows them. */
static datamunge_status kara_add(const kara_digits* a, const kara_digits* b, kara_digits* out) {
  const size_t m = a->n < b->n ? b->n : a->n;
  DATAMUNGE_TRY(kara_new(out, m + 1));
  size_t k = 0;
  int carry = 0;
  for (size_t i = 0; i < a->n || i < b->n || carry; ++i) {
    int s = carry;
    if (i < a->n) s += a->d[i];
    if (i < b->n) s += b->d[i];
    out->d[k++] = s % 10;
    carry = s / 10;
  }
  if (k == 0) out->d[k++] = 0;
  out->n = k;
  return DATAMUNGE_OK;
}

/** @brief Normalized difference a - b with a >= b. */
static datamunge_status kara_sub(const kara_digits* a, const kara_digits* b, kara_digits* out) {
  DATAMUNGE_TRY(kara_new(out, a->n));
  int borrow = 0;
  for (size_t i = 0; i < a->n; ++i) {
    int s = a->d[i] - borrow - (i < b->n ? b->d[i] : 0);
    if (s < 0) {
      s += 10;
      borrow = 1;
    } else {
      borrow = 0;
    }
    out->d[i] = s;
  }
  kara_trim(out);
  return DATAMUNGE_OK;
}

/** @brief Multiplies by 10^k (zero stays a single digit). */
static datamunge_status kara_shift(const kara_digits* a, size_t k, kara_digits* out) {
  if (a->n == 1 && a->d[0] == 0) return kara_slice(a, 0, 1, out);
  if (k > SIZE_MAX - a->n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba digit storage");
  DATAMUNGE_TRY(kara_new(out, k + a->n));
  for (size_t i = 0; i < k; ++i) out->d[i] = 0;
  memcpy(out->d + k, a->d, a->n * sizeof(int));
  return DATAMUNGE_OK;
}

/** @brief Schoolbook product (one operand has at most 32 digits). */
static datamunge_status kara_schoolbook(const kara_digits* a, const kara_digits* b, kara_digits* out) {
  if (a->n > SIZE_MAX - b->n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba leaf shape");
  const size_t n = a->n + b->n;
  if (n > (size_t)PTRDIFF_MAX / sizeof(long long)) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba leaf shape");
  long long* acc = datamunge_alloc((n ? n : 1) * sizeof(long long));
  if (!acc) return DATAMUNGE_NO_MEMORY;
  for (size_t i = 0; i < n; ++i) acc[i] = 0;
  for (size_t i = 0; i < a->n; ++i)
    for (size_t j = 0; j < b->n; ++j) acc[i + j] += (long long)a->d[i] * b->d[j];
  /* the product of n digits fits n positions; spare slots only guard the carry loop */
  const datamunge_status st = kara_new(out, n + 24);
  if (st != DATAMUNGE_OK) {
    datamunge_free(acc);
    return st;
  }
  long long carry = 0;
  for (size_t i = 0; i < n; ++i) {
    const long long cur = acc[i] + carry;
    out->d[i] = (int)(cur % 10);
    carry = cur / 10;
  }
  size_t k = n;
  while (carry) {
    out->d[k++] = (int)(carry % 10);
    carry /= 10;
  }
  datamunge_free(acc);
  out->n = k;
  kara_trim(out);
  return DATAMUNGE_OK;
}

/** @brief Adds @p amount to @p counter with overflow checking. */
static datamunge_status kara_work(size_t* counter, size_t amount) {
  if (amount > SIZE_MAX - *counter) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba counter overflow");
  *counter += amount;
  return DATAMUNGE_OK;
}

/** @brief Appends a call record. */
static datamunge_status kara_push(kara_run* r, const datamunge_algorithms_KaratsubaCall* c) {
  if (r->call_count == r->call_cap) {
    const size_t cap = r->call_cap ? 2 * r->call_cap : 16;
    if (cap > (size_t)PTRDIFF_MAX / sizeof *c) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba call storage");
    void* p = datamunge_realloc(r->calls, cap * sizeof *c);
    if (!p) return DATAMUNGE_NO_MEMORY;
    r->calls = p;
    r->call_cap = cap;
  }
  r->calls[r->call_count++] = *c;
  return DATAMUNGE_OK;
}

/** @brief Recursive multiplication of digit vectors; @p product receives normalized digits. */
static datamunge_status kara_multiply(const kara_digits* x, const kara_digits* y, kara_run* r, size_t parent,
                                      datamunge_algorithms_KaratsubaRole role, size_t depth, kara_digits* product) {
  if ((r->o.max_calls && r->work.recursive_calls >= r->o.max_calls) || (r->o.max_depth && depth > r->o.max_depth) ||
      x->n > (size_t)PTRDIFF_MAX || y->n > (size_t)PTRDIFF_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba actual recursion admission");
  const size_t id = r->work.recursive_calls;
  DATAMUNGE_TRY(kara_work(&r->work.recursive_calls, 1));
  if (r->work.max_depth < depth) r->work.max_depth = depth;
  const bool leaf = x->n <= 32 || y->n <= 32;
  const size_t m = leaf ? 0 : (y->n < x->n ? y->n : x->n) / 2;
  if (r->capture) {
    const datamunge_algorithms_KaratsubaCall c = {parent, role, depth, x->n, y->n, m, leaf, 0};
    DATAMUNGE_TRY(kara_push(r, &c));
  }
  if (leaf) {
    DATAMUNGE_TRY(kara_work(&r->work.schoolbook_leaves, 1));
    if (y->n && x->n > SIZE_MAX / y->n) return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba digit count");
    DATAMUNGE_TRY(kara_work(&r->work.digit_products, x->n * y->n));
    DATAMUNGE_TRY(kara_schoolbook(x, y, product));
  } else {
    kara_digits t[13];
    memset(t, 0, sizeof t);
    kara_digits *x0 = &t[0], *x1 = &t[1], *y0 = &t[2], *y1 = &t[3], *z0 = &t[4], *z2 = &t[5], *zs = &t[6],
                *xs = &t[7], *ys = &t[8], *d1 = &t[9], *z1 = &t[10], *s2 = &t[11], *s1 = &t[12];
    kara_digits sum1 = {NULL, 0};
    datamunge_status st;
    if ((st = kara_slice(x, 0, m, x0)) || (st = kara_slice(x, m, x->n, x1)) || (st = kara_slice(y, 0, m, y0)) ||
        (st = kara_slice(y, m, y->n, y1)) ||
        (st = kara_multiply(x0, y0, r, id, DATAMUNGE_ALGORITHMS_KARATSUBA_LOW, depth + 1, z0)) ||
        (st = kara_multiply(x1, y1, r, id, DATAMUNGE_ALGORITHMS_KARATSUBA_HIGH, depth + 1, z2)) ||
        (st = kara_add(x0, x1, xs)) || (st = kara_add(y0, y1, ys)) ||
        (st = kara_multiply(xs, ys, r, id, DATAMUNGE_ALGORITHMS_KARATSUBA_SUM, depth + 1, zs)) ||
        (st = kara_sub(zs, z2, d1)) || (st = kara_sub(d1, z0, z1)) || (st = kara_shift(z2, 2 * m, s2)) ||
        (st = kara_shift(z1, m, s1)) || (st = kara_add(s2, s1, &sum1)) || (st = kara_add(&sum1, z0, product))) {
      for (size_t i = 0; i < 13; ++i) kara_drop(&t[i]);
      kara_drop(&sum1);
      return st;
    }
    for (size_t i = 0; i < 13; ++i) kara_drop(&t[i]);
    kara_drop(&sum1);
  }
  if (r->capture) r->calls[id].product_digits = product->n;
  return DATAMUNGE_OK;
}

/** @brief Validates operands and runs one multiplication. */
static datamunge_status kara_execute(datamunge_text a, datamunge_text b, datamunge_algorithms_KaratsubaOptions o,
                                     bool capture, datamunge_algorithms_KaratsubaTrace* out) {
  memset(out, 0, sizeof *out);
  for (size_t i = 0; i < a.size; ++i) {
    const unsigned char c = (unsigned char)a.data[i];
    if (c < '0' || c > '9') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karatsuba decimal input");
  }
  for (size_t i = 0; i < b.size; ++i) {
    const unsigned char c = (unsigned char)b.data[i];
    if (c < '0' || c > '9') return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Karatsuba decimal input");
  }
  if (a.size > SIZE_MAX - b.size || a.size > (size_t)PTRDIFF_MAX || b.size > (size_t)PTRDIFF_MAX ||
      (o.max_input_digits && a.size + b.size > o.max_input_digits))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "Karatsuba complete input ceiling");
  kara_digits x = {NULL, 0}, y = {NULL, 0}, p = {NULL, 0};
  kara_run r;
  memset(&r, 0, sizeof r);
  r.o = o;
  r.capture = capture;
  datamunge_status st = kara_new(&x, a.size ? a.size : 1);
  if (!st) st = kara_new(&y, b.size ? b.size : 1);
  if (!st) {
    for (size_t i = 0; i < a.size; ++i) x.d[i] = a.data[a.size - 1 - i] - '0';
    if (!a.size) x.d[0] = 0;
    for (size_t i = 0; i < b.size; ++i) y.d[i] = b.data[b.size - 1 - i] - '0';
    if (!b.size) y.d[0] = 0;
    kara_trim(&x);
    kara_trim(&y);
    st = kara_multiply(&x, &y, &r, SIZE_MAX, DATAMUNGE_ALGORITHMS_KARATSUBA_ROOT, 0, &p);
  }
  char* s = NULL;
  if (!st) {
    kara_trim(&p);
    s = datamunge_alloc(p.n + 1);
    if (!s) st = DATAMUNGE_NO_MEMORY;
    else {
      for (size_t i = 0; i < p.n; ++i) s[i] = (char)('0' + p.d[p.n - 1 - i]);
      s[p.n] = '\0';
    }
  }
  kara_drop(&x);
  kara_drop(&y);
  if (st) {
    kara_drop(&p);
    datamunge_free(r.calls);
    return st;
  }
  out->product = s;
  out->product_size = p.n;
  out->work = r.work;
  out->calls = r.calls;
  out->call_count = r.call_count;
  kara_drop(&p);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_karatsuba_multiply(datamunge_text a, datamunge_text b, char** out) {
  *out = NULL;
  const datamunge_algorithms_KaratsubaOptions none = {0, 0, 0};
  datamunge_algorithms_KaratsubaTrace t;
  DATAMUNGE_TRY(kara_execute(a, b, none, false, &t));
  *out = t.product;
  t.product = NULL;
  datamunge_algorithms_KaratsubaTrace_free(&t);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_algorithms_karatsuba_trace(datamunge_text a, datamunge_text b,
                                                      datamunge_algorithms_KaratsubaOptions options,
                                                      datamunge_algorithms_KaratsubaTrace* out) {
  return kara_execute(a, b, options, true, out);
}

void datamunge_algorithms_KaratsubaTrace_free(datamunge_algorithms_KaratsubaTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->product);
  datamunge_free(trace->calls);
  memset(trace, 0, sizeof *trace);
}
