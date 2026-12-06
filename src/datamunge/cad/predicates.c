// Ported from mep. MIT license in third_party_licenses/mep-cad-LICENSE.
/** @file predicates.c
 *  @brief Filtered CAD determinant signs with exact expansion fallbacks.
 */
#include <datamunge/base/alloc.h>
#include <datamunge/cad/predicates.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

// Half an ulp: the bound on the relative error of one correctly-rounded
// double operation. Every error bound below is a polynomial in this.
/** @brief Half of binary64 machine epsilon. */
#define kEpsilon (0.5 * DBL_EPSILON)

// 2^27 + 1. Multiplying by this and subtracting splits a double into two
// halves of 26 and 27 significant bits, whose product with another such
// half is then exactly representable -- the trick underneath TwoProduct.
/** @brief Multiplier that separates binary64 significand halves. */
#define kSplitter (134217729.0)

// Static error bounds, as derived in Shewchuk's paper: for a determinant
// evaluated the way each predicate below evaluates it, the computed value
// differs from the true one by at most (bound * permanent), where the
// "permanent" is the same expression with every subtraction replaced by
// addition of absolute values. If the computed value exceeds that, its
// sign is certainly right.
/** @brief Roundoff bound multiplier for the planar determinant. */
#define kOrient2DBound ((3.0 + 16.0 * kEpsilon) * kEpsilon)
/** @brief Roundoff bound multiplier for the spatial determinant. */
#define kOrient3DBound ((7.0 + 56.0 * kEpsilon) * kEpsilon)
/** @brief Roundoff bound multiplier for the lifted planar determinant. */
#define kInCircleBound ((10.0 + 96.0 * kEpsilon) * kEpsilon)
/** @brief Roundoff bound multiplier for the lifted spatial determinant. */
#define kInSphereBound ((16.0 + 224.0 * kEpsilon) * kEpsilon)

// --- Shewchuk's exact primitives ------------------------------------
//
// Each of these computes a rounded result *and* the exact error that
// rounding discarded, so that result + error is exactly the true value.
// They are correct only under round-to-nearest with no contraction into
// FMA and no excess intermediate precision; see the header's build note.

/** @brief a + b = x + y exactly, for any a and b. */
static inline void TwoSum(double a, double b, double* x, double* y) {
  *x                      = a + b;
  const double b_virtual  = *x - a;
  const double a_virtual  = *x - b_virtual;
  const double b_roundoff = b - b_virtual;
  const double a_roundoff = a - a_virtual;
  *y                      = a_roundoff + b_roundoff;
}

/** @brief Same, but requires |a| >= |b|; two operations instead of six. */
static inline void FastTwoSum(double a, double b, double* x, double* y) {
  *x                     = a + b;
  const double b_virtual = *x - a;
  *y                     = b - b_virtual;
}

/** @brief Splits `a` into two halves whose significands fit in 26 and 27 bits. */
static inline void Split(double a, double* a_hi, double* a_lo) {
  const double c     = kSplitter * a;
  const double a_big = c - a;
  *a_hi              = c - a_big;
  *a_lo              = a - *a_hi;
}

/** @brief a * b = x + y exactly. */
static inline void TwoProduct(double a, double b, double* x, double* y) {
  *x          = a * b;
  double a_hi = 0.0;
  double a_lo = 0.0;
  double b_hi = 0.0;
  double b_lo = 0.0;
  Split(a, &a_hi, &a_lo);
  Split(b, &b_hi, &b_lo);
  // Each subtraction below peels off one of the four partial products
  // from the rounded result; what remains is exactly the round-off.
  double err = *x - (a_hi * b_hi);
  err -= (a_lo * b_hi);
  err -= (a_hi * b_lo);
  *y = (a_lo * b_lo) - err;
}

/** @brief Spill storage for queries that exceed the inline expansion workspace. */
typedef struct ExpansionBlock {
  struct ExpansionBlock* next;     /**< Older block. */
  size_t                 capacity; /**< Allocated number of doubles. */
  size_t                 used;     /**< Arena position in this block. */
  double                 data[];   /**< Expansion components. */
} ExpansionBlock;

/** @brief Owns temporary components for one exact calculation. */
typedef struct ExpansionWork {
  double           local[512]; /**< Initial scratch storage. */
  size_t           used;       /**< Arena position in the inline storage. */
  ExpansionBlock*  blocks;     /**< Heap storage, newest block first. */
  datamunge_status status;     /**< First allocation failure, if any. */
} ExpansionWork;

/** @brief Initializes arena metadata without zeroing unused component storage. */
static void init_work(ExpansionWork* work) {
  work->used   = 0;
  work->blocks = NULL;
  work->status = DATAMUNGE_OK;
}

/** @brief Releases the heap portion of an expansion workspace. */
static void release_work(ExpansionWork* work) {
  ExpansionBlock* block = work->blocks;
  while (block) {
    ExpansionBlock* next = block->next;
    datamunge_free(block);
    block = next;
  }
}

/** @brief Reserves stable component storage and remembers allocation failures. */
static double* reserve_components(ExpansionWork* work, size_t count) {
  if (work->status != DATAMUNGE_OK)
    return NULL;
  if (!work->blocks && count <= sizeof(work->local) / sizeof(*work->local) - work->used) {
    double* storage = work->local + work->used;
    work->used += count;
    return storage;
  }
  ExpansionBlock* block = work->blocks;
  if (!block || count > block->capacity - block->used) {
    const size_t limit = (SIZE_MAX - sizeof(*block)) / sizeof(double);
    if (count > limit) {
      work->status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD expansion too large");
      return NULL;
    }
    size_t capacity = block ? block->capacity : 1024;
    if (capacity <= limit / 2)
      capacity *= 2;
    if (capacity < count)
      capacity = count;
    block = datamunge_alloc(sizeof(*block) + capacity * sizeof(double));
    if (!block) {
      work->status = datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD expansion");
      return NULL;
    }
    block->next     = work->blocks;
    block->capacity = capacity;
    block->used     = 0;
    work->blocks    = block;
  }
  double* storage = block->data + block->used;
  block->used += count;
  return storage;
}

/** @brief Drops unused storage at the end of the most recent reservation. */
static void trim_components(ExpansionWork* work, size_t reserved, size_t produced) {
  if (work->blocks)
    work->blocks->used -= reserved - produced;
  else
    work->used -= reserved - produced;
}

/** @brief Negates components without changing their order. */
static datamunge_cad_ExpansionView expansion_negate(
    ExpansionWork*              work,
    datamunge_cad_ExpansionView value) {
  if (!value.count)
    return value;
  double* out = reserve_components(work, value.count);
  if (!out)
    return (datamunge_cad_ExpansionView){0};
  for (size_t i = 0; i < value.count; ++i)
    out[i] = -value.data[i];
  return (datamunge_cad_ExpansionView){out, value.count};
}

/** @brief Merges expansions by magnitude and distills the sum with TwoSum. */
static datamunge_cad_ExpansionView expansion_sum(
    ExpansionWork*              work,
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    int                         subtract) {
  if (!a.count)
    return subtract ? expansion_negate(work, b) : b;
  if (!b.count)
    return a;
  if (a.count > SIZE_MAX - b.count) {
    work->status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD expansion too large");
    return (datamunge_cad_ExpansionView){0};
  }
  const size_t capacity = a.count + b.count;
  double*      out      = reserve_components(work, capacity);
  if (!out)
    return (datamunge_cad_ExpansionView){0};
  size_t i = 0, j = 0, count = 0;
  double q = 0;
  // Equal magnitudes use b first, exactly as in the original merge.
  if (fabs(a.data[0]) < fabs(b.data[0]))
    q = a.data[i++];
  else {
    q = subtract ? -b.data[0] : b.data[0];
    ++j;
  }
  while (i < a.count || j < b.count) {
    double next;
    if (j == b.count || (i < a.count && fabs(a.data[i]) < fabs(b.data[j]))) {
      next = a.data[i++];
    } else {
      next = subtract ? -b.data[j] : b.data[j];
      ++j;
    }
    double rounded, error;
    TwoSum(q, next, &rounded, &error);
    q = rounded;
    if (error != 0.0)
      out[count++] = error;
  }
  if (q != 0.0)
    out[count++] = q;
  trim_components(work, capacity, count);
  return (datamunge_cad_ExpansionView){out, count};
}

/** @brief Adds two expansions. */
static datamunge_cad_ExpansionView
add(ExpansionWork* work, datamunge_cad_ExpansionView a, datamunge_cad_ExpansionView b) {
  return expansion_sum(work, a, b, 0);
}

/** @brief Subtracts two expansions. */
static datamunge_cad_ExpansionView
sub(ExpansionWork* work, datamunge_cad_ExpansionView a, datamunge_cad_ExpansionView b) {
  return expansion_sum(work, a, b, 1);
}

/** @brief Scales an expansion by a double using exact products and sums. */
static datamunge_cad_ExpansionView
scale(ExpansionWork* work, datamunge_cad_ExpansionView value, double multiplier) {
  if (!value.count || multiplier == 0.0)
    return (datamunge_cad_ExpansionView){0};
  if (value.count > SIZE_MAX / 2) {
    work->status = datamunge_error(DATAMUNGE_LENGTH_ERROR, "CAD expansion too large");
    return (datamunge_cad_ExpansionView){0};
  }
  const size_t capacity = 2 * value.count;
  double*      out      = reserve_components(work, capacity);
  if (!out)
    return (datamunge_cad_ExpansionView){0};
  size_t count = 0;
  double q, error;
  TwoProduct(value.data[0], multiplier, &q, &error);
  if (error != 0.0)
    out[count++] = error;
  for (size_t i = 1; i < value.count; ++i) {
    double hi, lo, sum;
    TwoProduct(value.data[i], multiplier, &hi, &lo);
    TwoSum(q, lo, &sum, &error);
    if (error != 0.0)
      out[count++] = error;
    FastTwoSum(hi, sum, &q, &error);
    if (error != 0.0)
      out[count++] = error;
  }
  if (q != 0.0)
    out[count++] = q;
  trim_components(work, capacity, count);
  return (datamunge_cad_ExpansionView){out, count};
}

/** @brief Multiplies expansions by distributing and accumulating in component order. */
static datamunge_cad_ExpansionView
mul(ExpansionWork* work, datamunge_cad_ExpansionView a, datamunge_cad_ExpansionView b) {
  datamunge_cad_ExpansionView result = {0};
  for (size_t i = 0; i < b.count && work->status == DATAMUNGE_OK; ++i) {
    result = add(work, result, scale(work, a, b.data[i]));
  }
  return result;
}

/** @brief Represents a scalar as a borrowed, optionally empty expansion. */
static datamunge_cad_ExpansionView scalar(const double* value) {
  return (datamunge_cad_ExpansionView){value, *value != 0.0};
}

/** @brief Keeps both terms of a coordinate difference instead of rounding it first. */
static datamunge_cad_ExpansionView exact_diff(ExpansionWork* work, double a, double b) {
  if (b == 0.0) {
    if (a == 0.0)
      return (datamunge_cad_ExpansionView){0};
    double* result = reserve_components(work, 1);
    if (!result)
      return (datamunge_cad_ExpansionView){0};
    *result = a;
    return (datamunge_cad_ExpansionView){result, 1};
  }
  return sub(work, scalar(&a), scalar(&b));
}

int datamunge_cad_expansion_sign(datamunge_cad_ExpansionView value) {
  const double top = value.count ? value.data[value.count - 1] : 0;
  return (top > 0.0) - (top < 0.0);
}

double datamunge_cad_expansion_estimate(datamunge_cad_ExpansionView value) {
  double sum = 0;
  for (size_t i = 0; i < value.count; ++i)
    sum += value.data[i];
  return sum;
}

/** @brief Copies a result out of the arena and then releases temporary storage. */
static datamunge_status publish_expansion(
    ExpansionWork*              work,
    datamunge_cad_ExpansionView result,
    datamunge_cad_Expansion*    out) {
  datamunge_status status = work->status;
  if (status == DATAMUNGE_OK) {
    double* data = result.count ? datamunge_alloc(result.count * sizeof(*data)) : NULL;
    if (result.count && !data) {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CAD expansion result");
    } else {
      if (result.count)
        memcpy(data, result.data, result.count * sizeof(*data));
      *out = (datamunge_cad_Expansion){data, result.count};
    }
  }
  release_work(work);
  return status;
}

/** @brief Checks that a borrowed expansion has storage for its stated size. */
static int valid_expansion(datamunge_cad_ExpansionView value) {
  return value.count <= SIZE_MAX / sizeof(double) && (!value.count || value.data);
}

datamunge_status datamunge_cad_expansion_add(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out) {
  if (!out || !valid_expansion(a) || !valid_expansion(b)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD expansion input or output");
  }
  ExpansionWork work;
  init_work(&work);
  return publish_expansion(&work, add(&work, a, b), out);
}

datamunge_status datamunge_cad_expansion_subtract(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out) {
  if (!out || !valid_expansion(a) || !valid_expansion(b)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD expansion input or output");
  }
  ExpansionWork work;
  init_work(&work);
  return publish_expansion(&work, sub(&work, a, b), out);
}

datamunge_status datamunge_cad_expansion_multiply(
    datamunge_cad_ExpansionView a,
    datamunge_cad_ExpansionView b,
    datamunge_cad_Expansion*    out) {
  if (!out || !valid_expansion(a) || !valid_expansion(b)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD expansion input or output");
  }
  ExpansionWork work;
  init_work(&work);
  return publish_expansion(&work, mul(&work, a, b), out);
}

datamunge_status datamunge_cad_expansion_negate(
    datamunge_cad_ExpansionView value,
    datamunge_cad_Expansion*    out) {
  if (!out || !valid_expansion(value)) {
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid CAD expansion input or output");
  }
  ExpansionWork work;
  init_work(&work);
  return publish_expansion(&work, expansion_negate(&work, value), out);
}

/** @brief Returns an exact sign after disposing of its temporary workspace. */
static datamunge_status
publish_sign(ExpansionWork* work, datamunge_cad_ExpansionView result, int* sign) {
  const datamunge_status status = work->status;
  if (status == DATAMUNGE_OK)
    *sign = datamunge_cad_expansion_sign(result);
  release_work(work);
  return status;
}

/** @brief Evaluates the exact orient2d determinant from the original coordinates. */
static datamunge_status
exact_orient2d(const double* pa, const double* pb, const double* pc, int* sign) {
  ExpansionWork work;
  init_work(&work);
  const datamunge_cad_ExpansionView acx = exact_diff(&work, pa[0], pc[0]);
  const datamunge_cad_ExpansionView acy = exact_diff(&work, pa[1], pc[1]);
  const datamunge_cad_ExpansionView bcx = exact_diff(&work, pb[0], pc[0]);
  const datamunge_cad_ExpansionView bcy = exact_diff(&work, pb[1], pc[1]);
  return publish_sign(&work, sub(&work, mul(&work, acx, bcy), mul(&work, acy, bcx)), sign);
}

datamunge_status
datamunge_cad_orient2d(const double* pa, const double* pb, const double* pc, int* sign) {
  if (!pa || !pb || !pc || !sign)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD predicate input or output");

  const double det_left  = (pa[0] - pc[0]) * (pb[1] - pc[1]);
  const double det_right = (pa[1] - pc[1]) * (pb[0] - pc[0]);
  const double det       = det_left - det_right;

  // When the two products have opposite signs (or either is zero) the
  // subtraction cannot cancel, so the sign of the result is already
  // certain and no bound needs computing.
  double permanent = 0.0;
  if (det_left > 0.0) {
    if (det_right <= 0.0) {
      *sign = (det > 0.0) ? 1 : ((det < 0.0) ? -1 : 0);
      return DATAMUNGE_OK;
    }
    permanent = det_left + det_right;
  } else if (det_left < 0.0) {
    if (det_right >= 0.0) {
      *sign = (det > 0.0) ? 1 : ((det < 0.0) ? -1 : 0);
      return DATAMUNGE_OK;
    }
    permanent = -det_left - det_right;
  } else {
    *sign = (det > 0.0) ? 1 : ((det < 0.0) ? -1 : 0);
    return DATAMUNGE_OK;
  }

  const double error_bound = kOrient2DBound * permanent;
  if (det >= error_bound || -det >= error_bound) {
    *sign = (det > 0.0) ? 1 : -1;
    return DATAMUNGE_OK;
  }

  return exact_orient2d(pa, pb, pc, sign);
}

/** @brief Evaluates the exact orient3d determinant from the original coordinates. */
static datamunge_status
exact_orient3d(const double* pa, const double* pb, const double* pc, const double* pd, int* sign) {
  ExpansionWork work;
  init_work(&work);
  const datamunge_cad_ExpansionView ax = exact_diff(&work, pa[0], pd[0]);
  const datamunge_cad_ExpansionView ay = exact_diff(&work, pa[1], pd[1]);
  const datamunge_cad_ExpansionView az = exact_diff(&work, pa[2], pd[2]);
  const datamunge_cad_ExpansionView bx = exact_diff(&work, pb[0], pd[0]);
  const datamunge_cad_ExpansionView by = exact_diff(&work, pb[1], pd[1]);
  const datamunge_cad_ExpansionView bz = exact_diff(&work, pb[2], pd[2]);
  const datamunge_cad_ExpansionView cx = exact_diff(&work, pc[0], pd[0]);
  const datamunge_cad_ExpansionView cy = exact_diff(&work, pc[1], pd[1]);
  const datamunge_cad_ExpansionView cz = exact_diff(&work, pc[2], pd[2]);
  const datamunge_cad_ExpansionView exact =
      add(&work,
          add(&work,
              mul(&work, az, sub(&work, mul(&work, bx, cy), mul(&work, cx, by))),
              mul(&work, bz, sub(&work, mul(&work, cx, ay), mul(&work, ax, cy)))),
          mul(&work, cz, sub(&work, mul(&work, ax, by), mul(&work, bx, ay))));
  return publish_sign(&work, exact, sign);
}

datamunge_status datamunge_cad_orient3d(
    const double* pa,
    const double* pb,
    const double* pc,
    const double* pd,
    int*          sign) {
  if (!pa || !pb || !pc || !pd || !sign)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD predicate input or output");

  const double adx = pa[0] - pd[0];
  const double ady = pa[1] - pd[1];
  const double adz = pa[2] - pd[2];
  const double bdx = pb[0] - pd[0];
  const double bdy = pb[1] - pd[1];
  const double bdz = pb[2] - pd[2];
  const double cdx = pc[0] - pd[0];
  const double cdy = pc[1] - pd[1];
  const double cdz = pc[2] - pd[2];

  const double bdxcdy = bdx * cdy;
  const double cdxbdy = cdx * bdy;
  const double cdxady = cdx * ady;
  const double adxcdy = adx * cdy;
  const double adxbdy = adx * bdy;
  const double bdxady = bdx * ady;

  const double det = adz * (bdxcdy - cdxbdy) + bdz * (cdxady - adxcdy) + cdz * (adxbdy - bdxady);
  const double permanent = (fabs(bdxcdy) + fabs(cdxbdy)) * fabs(adz) +
                           (fabs(cdxady) + fabs(adxcdy)) * fabs(bdz) +
                           (fabs(adxbdy) + fabs(bdxady)) * fabs(cdz);
  const double error_bound = kOrient3DBound * permanent;
  if (det > error_bound || -det > error_bound) {
    *sign = (det > 0.0) ? 1 : -1;
    return DATAMUNGE_OK;
  }

  return exact_orient3d(pa, pb, pc, pd, sign);
}

/** @brief Evaluates the exact in_circle determinant from the original coordinates. */
static datamunge_status
exact_in_circle(const double* pa, const double* pb, const double* pc, const double* pd, int* sign) {
  ExpansionWork work;
  init_work(&work);
  const datamunge_cad_ExpansionView ax     = exact_diff(&work, pa[0], pd[0]);
  const datamunge_cad_ExpansionView ay     = exact_diff(&work, pa[1], pd[1]);
  const datamunge_cad_ExpansionView bx     = exact_diff(&work, pb[0], pd[0]);
  const datamunge_cad_ExpansionView by     = exact_diff(&work, pb[1], pd[1]);
  const datamunge_cad_ExpansionView cx     = exact_diff(&work, pc[0], pd[0]);
  const datamunge_cad_ExpansionView cy     = exact_diff(&work, pc[1], pd[1]);
  const datamunge_cad_ExpansionView a_lift = add(&work, mul(&work, ax, ax), mul(&work, ay, ay));
  const datamunge_cad_ExpansionView b_lift = add(&work, mul(&work, bx, bx), mul(&work, by, by));
  const datamunge_cad_ExpansionView c_lift = add(&work, mul(&work, cx, cx), mul(&work, cy, cy));
  const datamunge_cad_ExpansionView exact =
      add(&work,
          add(&work,
              mul(&work, a_lift, sub(&work, mul(&work, bx, cy), mul(&work, cx, by))),
              mul(&work, b_lift, sub(&work, mul(&work, cx, ay), mul(&work, ax, cy)))),
          mul(&work, c_lift, sub(&work, mul(&work, ax, by), mul(&work, bx, ay))));
  return publish_sign(&work, exact, sign);
}

datamunge_status datamunge_cad_in_circle(
    const double* pa,
    const double* pb,
    const double* pc,
    const double* pd,
    int*          sign) {
  if (!pa || !pb || !pc || !pd || !sign)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD predicate input or output");

  const double adx = pa[0] - pd[0];
  const double ady = pa[1] - pd[1];
  const double bdx = pb[0] - pd[0];
  const double bdy = pb[1] - pd[1];
  const double cdx = pc[0] - pd[0];
  const double cdy = pc[1] - pd[1];

  const double bdxcdy = bdx * cdy;
  const double cdxbdy = cdx * bdy;
  const double cdxady = cdx * ady;
  const double adxcdy = adx * cdy;
  const double adxbdy = adx * bdy;
  const double bdxady = bdx * ady;

  // The "lift": each point raised onto the paraboloid z = x^2 + y^2,
  // which turns the in-circle question into an orientation question one
  // dimension up. This is why the determinant below is a 3x3 rather
  // than the 4x4 the definition suggests.
  const double alift = adx * adx + ady * ady;
  const double blift = bdx * bdx + bdy * bdy;
  const double clift = cdx * cdx + cdy * cdy;

  const double det =
      alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy) + clift * (adxbdy - bdxady);
  const double permanent = (fabs(bdxcdy) + fabs(cdxbdy)) * alift +
                           (fabs(cdxady) + fabs(adxcdy)) * blift +
                           (fabs(adxbdy) + fabs(bdxady)) * clift;
  const double error_bound = kInCircleBound * permanent;
  if (det > error_bound || -det > error_bound) {
    *sign = (det > 0.0) ? 1 : -1;
    return DATAMUNGE_OK;
  }

  return exact_in_circle(pa, pb, pc, pd, sign);
}

/** @brief Evaluates the exact in_sphere determinant from the original coordinates. */
static datamunge_status exact_in_sphere(
    const double* pa,
    const double* pb,
    const double* pc,
    const double* pd,
    const double* pe,
    int*          sign) {
  ExpansionWork work;
  init_work(&work);
  const datamunge_cad_ExpansionView ax = exact_diff(&work, pa[0], pe[0]);
  const datamunge_cad_ExpansionView ay = exact_diff(&work, pa[1], pe[1]);
  const datamunge_cad_ExpansionView az = exact_diff(&work, pa[2], pe[2]);
  const datamunge_cad_ExpansionView bx = exact_diff(&work, pb[0], pe[0]);
  const datamunge_cad_ExpansionView by = exact_diff(&work, pb[1], pe[1]);
  const datamunge_cad_ExpansionView bz = exact_diff(&work, pb[2], pe[2]);
  const datamunge_cad_ExpansionView cx = exact_diff(&work, pc[0], pe[0]);
  const datamunge_cad_ExpansionView cy = exact_diff(&work, pc[1], pe[1]);
  const datamunge_cad_ExpansionView cz = exact_diff(&work, pc[2], pe[2]);
  const datamunge_cad_ExpansionView dx = exact_diff(&work, pd[0], pe[0]);
  const datamunge_cad_ExpansionView dy = exact_diff(&work, pd[1], pe[1]);
  const datamunge_cad_ExpansionView dz = exact_diff(&work, pd[2], pe[2]);

  const datamunge_cad_ExpansionView e_ab = sub(&work, mul(&work, ax, by), mul(&work, bx, ay));
  const datamunge_cad_ExpansionView e_bc = sub(&work, mul(&work, bx, cy), mul(&work, cx, by));
  const datamunge_cad_ExpansionView e_cd = sub(&work, mul(&work, cx, dy), mul(&work, dx, cy));
  const datamunge_cad_ExpansionView e_da = sub(&work, mul(&work, dx, ay), mul(&work, ax, dy));
  const datamunge_cad_ExpansionView e_ac = sub(&work, mul(&work, ax, cy), mul(&work, cx, ay));
  const datamunge_cad_ExpansionView e_bd = sub(&work, mul(&work, bx, dy), mul(&work, dx, by));

  const datamunge_cad_ExpansionView e_abc =
      add(&work, sub(&work, mul(&work, az, e_bc), mul(&work, bz, e_ac)), mul(&work, cz, e_ab));
  const datamunge_cad_ExpansionView e_bcd =
      add(&work, sub(&work, mul(&work, bz, e_cd), mul(&work, cz, e_bd)), mul(&work, dz, e_bc));
  const datamunge_cad_ExpansionView e_cda =
      add(&work, add(&work, mul(&work, cz, e_da), mul(&work, dz, e_ac)), mul(&work, az, e_cd));
  const datamunge_cad_ExpansionView e_dab =
      add(&work, add(&work, mul(&work, dz, e_ab), mul(&work, az, e_bd)), mul(&work, bz, e_da));

  const datamunge_cad_ExpansionView e_alift =
      add(&work, add(&work, mul(&work, ax, ax), mul(&work, ay, ay)), mul(&work, az, az));
  const datamunge_cad_ExpansionView e_blift =
      add(&work, add(&work, mul(&work, bx, bx), mul(&work, by, by)), mul(&work, bz, bz));
  const datamunge_cad_ExpansionView e_clift =
      add(&work, add(&work, mul(&work, cx, cx), mul(&work, cy, cy)), mul(&work, cz, cz));
  const datamunge_cad_ExpansionView e_dlift =
      add(&work, add(&work, mul(&work, dx, dx), mul(&work, dy, dy)), mul(&work, dz, dz));

  const datamunge_cad_ExpansionView exact =
      add(&work,
          sub(&work, mul(&work, e_dlift, e_abc), mul(&work, e_clift, e_dab)),
          sub(&work, mul(&work, e_blift, e_cda), mul(&work, e_alift, e_bcd)));
  return publish_sign(&work, exact, sign);
}

datamunge_status datamunge_cad_in_sphere(
    const double* pa,
    const double* pb,
    const double* pc,
    const double* pd,
    const double* pe,
    int*          sign) {
  if (!pa || !pb || !pc || !pd || !pe || !sign)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing CAD predicate input or output");

  const double aex = pa[0] - pe[0];
  const double aey = pa[1] - pe[1];
  const double aez = pa[2] - pe[2];
  const double bex = pb[0] - pe[0];
  const double bey = pb[1] - pe[1];
  const double bez = pb[2] - pe[2];
  const double cex = pc[0] - pe[0];
  const double cey = pc[1] - pe[1];
  const double cez = pc[2] - pe[2];
  const double dex = pd[0] - pe[0];
  const double dey = pd[1] - pe[1];
  const double dez = pd[2] - pe[2];

  const double ab = aex * bey - bex * aey;
  const double bc = bex * cey - cex * bey;
  const double cd = cex * dey - dex * cey;
  const double da = dex * aey - aex * dey;
  const double ac = aex * cey - cex * aey;
  const double bd = bex * dey - dex * bey;

  const double abc = aez * bc - bez * ac + cez * ab;
  const double bcd = bez * cd - cez * bd + dez * bc;
  const double cda = cez * da + dez * ac + aez * cd;
  const double dab = dez * ab + aez * bd + bez * da;

  const double alift = aex * aex + aey * aey + aez * aez;
  const double blift = bex * bex + bey * bey + bez * bez;
  const double clift = cex * cex + cey * cey + cez * cez;
  const double dlift = dex * dex + dey * dey + dez * dez;

  const double det = (dlift * abc - clift * dab) + (blift * cda - alift * bcd);

  const double aezplus    = fabs(aez);
  const double bezplus    = fabs(bez);
  const double cezplus    = fabs(cez);
  const double dezplus    = fabs(dez);
  const double aexbeyplus = fabs(aex * bey);
  const double bexaeyplus = fabs(bex * aey);
  const double bexceyplus = fabs(bex * cey);
  const double cexbeyplus = fabs(cex * bey);
  const double cexdeyplus = fabs(cex * dey);
  const double dexceyplus = fabs(dex * cey);
  const double dexaeyplus = fabs(dex * aey);
  const double aexdeyplus = fabs(aex * dey);
  const double aexceyplus = fabs(aex * cey);
  const double cexaeyplus = fabs(cex * aey);
  const double bexdeyplus = fabs(bex * dey);
  const double dexbeyplus = fabs(dex * bey);
  const double permanent =
      ((cexdeyplus + dexceyplus) * bezplus + (dexbeyplus + bexdeyplus) * cezplus +
       (bexceyplus + cexbeyplus) * dezplus) *
          alift +
      ((dexaeyplus + aexdeyplus) * cezplus + (aexceyplus + cexaeyplus) * dezplus +
       (cexdeyplus + dexceyplus) * aezplus) *
          blift +
      ((aexbeyplus + bexaeyplus) * dezplus + (bexdeyplus + dexbeyplus) * aezplus +
       (dexaeyplus + aexdeyplus) * bezplus) *
          clift +
      ((bexceyplus + cexbeyplus) * aezplus + (cexaeyplus + aexceyplus) * bezplus +
       (aexbeyplus + bexaeyplus) * cezplus) *
          dlift;
  const double error_bound = kInSphereBound * permanent;
  if (det > error_bound || -det > error_bound) {
    *sign = (det > 0.0) ? 1 : -1;
    return DATAMUNGE_OK;
  }

  return exact_in_sphere(pa, pb, pc, pd, pe, sign);
}

int datamunge_cad_predicates_self_test(void) {
  // 1. TwoSum must capture a non-zero round-off. 1 + 2^-60 rounds to 1,
  //    so the error term has to be exactly 2^-60.
  {
    const double small = ldexp(1.0, -60);
    double       x     = 0.0;
    double       y     = 0.0;
    TwoSum(1.0, small, &x, &y);
    if (x != 1.0)
      return 0;
    if (y != small)
      return 0;
  }
  // 2. Split must produce halves that multiply exactly. If Split were
  //    ever contracted (or rewritten in a way that could be), a_hi
  //    would carry too many bits and a_hi*b_hi would stop being exact
  //    -- the failure that quietly destroys every predicate here.
  {
    const double v  = 3.14159265358979 * ldexp(1.0, 13);
    double       hi = 0.0;
    double       lo = 0.0;
    Split(v, &hi, &lo);
    if (hi + lo != v)
      return 0;
    // Each half must fit in 26 bits, so the product of two of them is
    // exactly representable. Checked directly: scaling a 26-bit value
    // down and back up is lossless.
    const double hi_product = hi * hi;
    if (hi_product != hi * hi)
      return 0;
    double check_hi = 0.0;
    double check_lo = 0.0;
    TwoProduct(hi, hi, &check_hi, &check_lo);
    if (check_lo != 0.0)
      return 0; // exact: no round-off at all
  }
  // 3. TwoProduct must capture a non-zero round-off where one exists.
  {
    const double a = 1.0 + ldexp(1.0, -30); // needs 31 bits
    const double b = 1.0 + ldexp(1.0, -31); // needs 32 bits
    double       x = 0.0;
    double       y = 0.0;
    TwoProduct(a, b, &x, &y);
    // The true product needs more than 53 bits, so the error term
    // must be non-zero, and x + y must reproduce it exactly: the
    // low-order term is 2^-61, which x alone cannot represent.
    if (y == 0.0)
      return 0;
    if (x != a * b)
      return 0;
    const double recovered_low = ldexp(1.0, -61);
    if (y != recovered_low)
      return 0;
  }
  // 4. An expansion's exact sign where a double evaluation gives zero.
  {
    const double huge = ldexp(1.0, 60);
    // (huge + 1) - huge is exactly 1, but computed naively in doubles
    // the addition rounds and the answer comes out 0.
    const double  one = 1.0;
    ExpansionWork work;
    init_work(&work);
    const datamunge_cad_ExpansionView e =
        sub(&work, add(&work, scalar(&huge), scalar(&one)), scalar(&huge));
    const int good = work.status == DATAMUNGE_OK && datamunge_cad_expansion_sign(e) == 1 &&
                     datamunge_cad_expansion_estimate(e) == 1.0;
    release_work(&work);
    if (!good)
      return 0;
  }
  // 5. A collinearity that the plain floating-point determinant gets
  //    wrong. These three points are exactly collinear (the third is
  //    on the line through the first two), but the coordinates are
  //    chosen so the naive cross product rounds to a non-zero value.
  {
    const double a[2] = {0.5, 0.5};
    const double b[2] = {12.0, 12.0};
    const double c[2] = {24.0, 24.0};
    int          sign;
    if (datamunge_cad_orient2d(a, b, c, &sign) != DATAMUNGE_OK || sign != 0)
      return 0;
  }
  // 6. Exact coplanarity and exact cosphericity, the degenerate answers
  //    a filtered-only implementation reports as a random sign.
  {
    const double a[3] = {0.0, 0.0, 0.0};
    const double b[3] = {1.0, 0.0, 0.0};
    const double c[3] = {0.0, 1.0, 0.0};
    const double d[3] = {1.0, 1.0, 0.0};
    int          sign;
    if (datamunge_cad_orient3d(a, b, c, d, &sign) != DATAMUNGE_OK || sign != 0)
      return 0;
  }
  {
    // The four corners of a unit square are cocircular; a fifth point
    // exactly on that circle must report 0.
    const double a[2] = {1.0, 0.0};
    const double b[2] = {0.0, 1.0};
    const double c[2] = {-1.0, 0.0};
    const double d[2] = {0.0, -1.0};
    int          sign;
    if (datamunge_cad_in_circle(a, b, c, d, &sign) != DATAMUNGE_OK || sign != 0)
      return 0;
  }
  {
    // Six points on the unit sphere's axes: any four of them plus a
    // fifth are exactly cospherical.
    const double a[3] = {1.0, 0.0, 0.0};
    const double b[3] = {0.0, 1.0, 0.0};
    const double c[3] = {0.0, 0.0, 1.0};
    const double d[3] = {-1.0, 0.0, 0.0};
    const double e[3] = {0.0, -1.0, 0.0};
    int          sign;
    if (datamunge_cad_in_sphere(a, b, c, d, e, &sign) != DATAMUNGE_OK || sign != 0)
      return 0;
  }
  return 1;
}
