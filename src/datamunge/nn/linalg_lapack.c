/** @file linalg_lapack.c
 *  @brief Optional provider calls and row-major layout adapters. */
#include "linalg_lapack.h"

#include <datamunge/base/alloc.h>
#include <datamunge/nn/linalg_householder.h>
#include <limits.h>
#include <math.h>
#include "../base/platform/atomic.h"
#include <string.h>

typedef int64_t I64;

#if defined(__APPLE__) && (defined(DATAMUNGE_HAVE_LAPACK) || defined(DATAMUNGE_HAVE_CBLAS))
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#elif defined(DATAMUNGE_HAVE_CBLAS)
#include <cblas.h>
#endif

#if defined(DATAMUNGE_HAVE_LAPACK)
#if defined(__APPLE__)
typedef __LAPACK_int LI;
#else
// OpenBLAS built with INTERFACE64 (as in nixpkgs) takes 64-bit integers in its LAPACK entry
// points too. CMake asks the linked OpenBLAS and defines DATAMUNGE_LAPACK_ILP64; in a
// CBLAS comparison build its cblas.h, included above, also defines OPENBLAS_USE64BITINT.
#if defined(DATAMUNGE_LAPACK_ILP64) || defined(OPENBLAS_USE64BITINT)
typedef int64_t LI;
#else
typedef int LI;
#endif
// Fortran LAPACK entry points (reference / OpenBLAS / MKL naming). The hidden
// string-length arguments are omitted: every character argument has length 1.
// Matrices of a batch are factorised concurrently, so the LAPACK must be
// thread-safe (OpenBLAS's and reference LAPACK built with -frecursive are; the
// legacy f2c CLAPACK ABI in Accelerate is not, hence ACCELERATE_NEW_LAPACK).
void dgesdd_(
    const char* jobz,
    const LI*   m,
    const LI*   n,
    double*     a,
    const LI*   lda,
    double*     s,
    double*     u,
    const LI*   ldu,
    double*     vt,
    const LI*   ldvt,
    double*     work,
    const LI*   lwork,
    LI*         iwork,
    LI*         info);
void dgesvd_(
    const char* jobu,
    const char* jobvt,
    const LI*   m,
    const LI*   n,
    double*     a,
    const LI*   lda,
    double*     s,
    double*     u,
    const LI*   ldu,
    double*     vt,
    const LI*   ldvt,
    double*     work,
    const LI*   lwork,
    LI*         info);
void dsyevd_(
    const char* jobz,
    const char* uplo,
    const LI*   n,
    double*     a,
    const LI*   lda,
    double*     w,
    double*     work,
    const LI*   lwork,
    LI*         iwork,
    const LI*   liwork,
    LI*         info);
void dgeqrf_(
    const LI* m,
    const LI* n,
    double*   a,
    const LI* lda,
    double*   tau,
    double*   work,
    const LI* lwork,
    LI*       info);
void dorgqr_(
    const LI*     m,
    const LI*     n,
    const LI*     k,
    double*       a,
    const LI*     lda,
    const double* tau,
    double*       work,
    const LI*     lwork,
    LI*           info);
void dpotrf_(const char* uplo, const LI* n, double* a, const LI* lda, LI* info);
void dgetrf_(const LI* m, const LI* n, double* a, const LI* lda, LI* ipiv, LI* info);
void dgetrs_(
    const char*   trans,
    const LI*     n,
    const LI*     nrhs,
    const double* a,
    const LI*     lda,
    const LI*     ipiv,
    double*       b,
    const LI*     ldb,
    LI*           info);
void dgeev_(
    const char* jobvl,
    const char* jobvr,
    const LI*   n,
    double*     a,
    const LI*   lda,
    double*     wr,
    double*     wi,
    double*     vl,
    const LI*   ldvl,
    double*     vr,
    const LI*   ldvr,
    double*     work,
    const LI*   lwork,
    LI*         info);
// Level-3 BLAS, exported by every LAPACK library (used without a CBLAS).
void dtrsm_(
    const char*   side,
    const char*   uplo,
    const char*   transa,
    const char*   diag,
    const LI*     m,
    const LI*     n,
    const double* alpha,
    const double* a,
    const LI*     lda,
    double*       b,
    const LI*     ldb);
#endif
#endif

/** @brief Process-wide backend setting, initialized to the automatic policy. */
static atomic_int backend = DATAMUNGE_NN_LINALG_AUTO;

void datamunge_nn_linalg_backend_set(int value) {
  atomic_store(&backend, value);
}

int datamunge_nn_linalg_backend_get(void) {
  return atomic_load(&backend);
}

/** @brief Whether the configured provider supports decompositions. */
#if defined(DATAMUNGE_HAVE_LAPACK)
static const bool have_lapack = true;
#else
static const bool have_lapack = false;
#endif

bool datamunge_nn_lapack_available(void) {
  return have_lapack;
}

/// Smallest size (min(m, n), or n) from which Auto uses LAPACK: the measured
/// break-even of LAPACK against the built-in kernels for single matrices on
/// one and several threads (INT64_MAX: the built-in kernel was as fast or faster
/// at every measured size). Below the break-even the per-call overhead
/// (workspace queries, layout copies) dominates. geev is always used when
/// available: its balancing makes it more robust on badly scaled input, while
/// the built-in eig (faster for small batches) is only the fallback without
/// LAPACK. A single right-hand side never goes to trsm (triangular_solve_any).
static I64 lapack_min_size(datamunge_nn_LapackOperation op) {
#if defined(__APPLE__)
  // Accelerate on an M-series Mac, single matrices and batches with 1 and 10
  // threads, measured against the earlier unblocked QR / eigh / SVD (the
  // blocked kernels are 2-25x faster from n = 128; re-measure). LU and trsm
  // stay built-in up to 64 also because Accelerate's own threading
  // oversubscribes the pool on batches of 32 x 32 matrices (0.4x).
  switch (op) {
    case DATAMUNGE_NN_LAPACK_SVD:
      return 16; // 1.2x at 16, 4-5x at 64, 40x at 512
    case DATAMUNGE_NN_LAPACK_SVD_VALUES:
      return 8; // 1.0-1.2x at 8, 9x at 64
    case DATAMUNGE_NN_LAPACK_EIGH:
      return 96; // ~1x at 64, 1.9x at 96, 26x at 512
    case DATAMUNGE_NN_LAPACK_EIGH_VALUES:
      return 8; // 1.2-1.3x at 8, 2x at 64
    case DATAMUNGE_NN_LAPACK_QR:
      return 128; // 0.7-1.5x up to 128 (not monotone), 2.5x at 256
    case DATAMUNGE_NN_LAPACK_CHOLESKY:
      return 32; // 1.3x at 32, 25x at 512
    case DATAMUNGE_NN_LAPACK_LU:
      return 64; // 1.0-1.6x at 64, 5x at 512
    case DATAMUNGE_NN_LAPACK_TRSM:
      return 64; // 1.5-3x at 64, 13x at 512
    case DATAMUNGE_NN_LAPACK_EIG:
      return 0;
  }
#else
  // OpenBLAS 0.3.30 (AVX-512 kernels) on a 16-core Zen 5, n = 16-1024 on 1
  // and 8 threads (benchmarks/BLAS.md). Comments: LAPACK's speed relative to
  // the built-in kernel (1 thread / 8 threads where they differ).
  switch (op) {
    case DATAMUNGE_NN_LAPACK_SVD:
      return INT64_MAX; // 0.75-1.05x / 0.5-0.95x from 16
    case DATAMUNGE_NN_LAPACK_SVD_VALUES:
      return 8; // 1.05-2.4x (dqds against implicit QL), once 0.97x
    case DATAMUNGE_NN_LAPACK_EIGH:
      return INT64_MAX; // 0.6-1.0x from 16
    case DATAMUNGE_NN_LAPACK_EIGH_VALUES:
      return 384; // ~1x up to 256, 1.25-1.4x at 512, 1.3-1.8x at 1024
    case DATAMUNGE_NN_LAPACK_QR:
      return INT64_MAX; // 0.3-0.9x from 16 (once 1.1x: n = 64, 8 threads)
    case DATAMUNGE_NN_LAPACK_CHOLESKY:
      return 384; // 0.85-1.0x up to 256; 1.0-1.1x / 1.4x at 512-1024
    case DATAMUNGE_NN_LAPACK_LU:
      return 64; // 0.6-0.95x up to 48; 1.1-1.15x at 64-128; then 0.95-1.0x / 1.0-1.5x
    case DATAMUNGE_NN_LAPACK_TRSM:
      return 96; // k = n: 0.8-1.1x / 0.6-1.0x up to 64; then 0.8-1.1x / 1.1-2.1x
    case DATAMUNGE_NN_LAPACK_EIG:
      return 0;
  }
#endif
  return 0;
}

bool datamunge_nn_use_lapack(datamunge_nn_LapackOperation op, I64 size) {
  const int value = atomic_load_explicit(&backend, memory_order_relaxed);
  if (value == DATAMUNGE_NN_LINALG_BUILTIN || size <= 0)
    return false;
  bool available = have_lapack;
  if (op == DATAMUNGE_NN_LAPACK_TRSM) {
#if defined(DATAMUNGE_HAVE_CBLAS) || (defined(DATAMUNGE_HAVE_LAPACK) && !defined(__APPLE__))
    available = true;
#else
    available = false;
#endif
  }
  return available && (value == DATAMUNGE_NN_LINALG_LAPACK || size >= lapack_min_size(op));
}

#if defined(DATAMUNGE_HAVE_LAPACK)
/** @brief Check positive dimensions against the provider's integer ABI. */
static bool lapack_size(I64 n) {
  return n > 0 && (sizeof(LI) >= sizeof n || n <= INT_MAX);
}

/** @brief Compute the byte count for a packed matrix. */
static datamunge_status matrix_bytes(I64 m, I64 n, size_t* bytes) {
  if (!lapack_size(m) || !lapack_size(n) ||
      (uint64_t)m > PTRDIFF_MAX / sizeof(double) / (uint64_t)n)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LAPACK: matrix extent");
  *bytes = (size_t)m * (size_t)n * sizeof(double);
  return DATAMUNGE_OK;
}

/** @brief Report scratch allocation failure to the caller. */
static datamunge_status no_workspace(void) {
  return datamunge_error(DATAMUNGE_NO_MEMORY, "LAPACK: workspace allocation");
}

/** @brief Allocate a queried real workspace and return its provider length. */
static datamunge_status make_work(double query, LI* size, double** work) {
  if (!(query >= 0.0) || query >= 0x1p63 || (sizeof(LI) < sizeof(int64_t) && query > INT_MAX) ||
      query >= (double)(SIZE_MAX / sizeof(double)))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LAPACK: workspace extent");
  *size = query < 1.0 ? 1 : (LI)query;
  *work = datamunge_alloc((size_t)*size * sizeof **work);
  return *work ? DATAMUNGE_OK : no_workspace();
}

/** @brief SVD of a column-major matrix, with the queried provider workspace. */
static datamunge_status svd_query(
    bool    divide,
    char    job,
    LI      m,
    LI      n,
    double* a,
    double* s,
    double* u,
    double* vt,
    LI      ldvt,
    LI*     info) {
  LI     lwork = -1;
  double query = 0;
  LI*    iwork = NULL;
  if (divide) {
    const LI k = m < n ? m : n;
    iwork      = datamunge_calloc((size_t)k, 8 * sizeof *iwork);
    if (!iwork)
      return no_workspace();
    dgesdd_(&job, &m, &n, a, &m, s, u, &m, vt, &ldvt, &query, &lwork, iwork, info);
  } else {
    dgesvd_(&job, &job, &m, &n, a, &m, s, u, &m, vt, &ldvt, &query, &lwork, info);
  }
  double*          work   = NULL;
  datamunge_status status = *info == 0 ? make_work(query, &lwork, &work) : DATAMUNGE_OK;
  if (work) {
    if (divide)
      dgesdd_(&job, &m, &n, a, &m, s, u, &m, vt, &ldvt, work, &lwork, iwork, info);
    else
      dgesvd_(&job, &job, &m, &n, a, &m, s, u, &m, vt, &ldvt, work, &lwork, info);
  }
  datamunge_free(work);
  datamunge_free(iwork);
  return status;
}

datamunge_status datamunge_nn_lapack_svd(
    const double* a,
    double*       s,
    double*       u,
    double*       v,
    I64           m,
    I64           n,
    bool          full,
    bool*         done) {
  *done       = false;
  const I64 k = m < n ? m : n, uc = full ? m : k, vc = full ? n : k;
  size_t    bytes = 0, up_bytes = 0;
  DATAMUNGE_TRY(matrix_bytes(m, n, &bytes));
  if (u)
    DATAMUNGE_TRY(matrix_bytes(n, vc, &up_bytes));
  double* at = datamunge_alloc(bytes);
  double* up = u ? datamunge_alloc(up_bytes) : NULL;
  if (!at || (u && !up)) {
    datamunge_free(at);
    datamunge_free(up);
    return no_workspace();
  }

  /* Row-major A is column-major A^T. The provider writes U of A directly
   * via VT of A^T, and the remaining basis needs a layout conversion. */
  const char job   = !u ? 'N' : full ? 'A' : 'S';
  double     dummy = 0;
  double*    pu    = u ? up : &dummy;
  double*    pvt   = u ? u : &dummy;
  const LI   ldvt  = u ? (LI)uc : 1;
  LI         info  = 0;
  memcpy(at, a, bytes);
  datamunge_status status = svd_query(true, job, (LI)n, (LI)m, at, s, pu, pvt, ldvt, &info);
  if (status == DATAMUNGE_OK && info != 0) {
    memcpy(at, a, bytes);
    status = svd_query(false, job, (LI)n, (LI)m, at, s, pu, pvt, ldvt, &info);
  }
  if (status == DATAMUNGE_OK && info == 0) {
    *done = true;
    if (v)
      status = datamunge_nn_transpose_into_f64(up, n, v, vc, vc, n);
  }
  datamunge_free(up);
  datamunge_free(at);
  return status;
}

datamunge_status
datamunge_nn_lapack_eigh(const double* a, double* e, double* v, I64 n, bool* done) {
  *done        = false;
  size_t bytes = 0;
  DATAMUNGE_TRY(matrix_bytes(n, n, &bytes));
  double* w = datamunge_alloc(bytes);
  if (!w)
    return no_workspace();
  memcpy(w, a, bytes);

  const char job = v ? 'V' : 'N', uplo = 'U';
  const LI   order = (LI)n;
  LI         info = 0, lwork = -1, liwork = -1, iq = 0;
  double     query = 0;
  dsyevd_(&job, &uplo, &order, w, &order, e, &query, &lwork, &iq, &liwork, &info);
  datamunge_status status = DATAMUNGE_OK;
  if (info == 0) {
    liwork       = iq > 0 ? iq : 1;
    double* work = NULL;
    status       = make_work(query, &lwork, &work);
    if (status == DATAMUNGE_OK) {
      LI* iwork = datamunge_calloc((size_t)liwork, sizeof *iwork);
      if (iwork) {
        dsyevd_(&job, &uplo, &order, w, &order, e, work, &lwork, iwork, &liwork, &info);
        if (info == 0) {
          *done = true;
          if (v)
            status = datamunge_nn_transpose_into_f64(w, n, v, n, n, n);
        }
      } else {
        status = no_workspace();
      }
      datamunge_free(iwork);
      datamunge_free(work);
    }
  }
  datamunge_free(w);
  return status;
}

/** @brief Query workspace and run either stage of LAPACK's QR factorization. */
static datamunge_status qr_stage(bool form_q, LI m, LI n, LI k, double* a, double* tau, LI* info) {
  LI     lwork = -1;
  double query = 0;
  if (form_q)
    dorgqr_(&m, &n, &k, a, &m, tau, &query, &lwork, info);
  else
    dgeqrf_(&m, &n, a, &m, tau, &query, &lwork, info);
  if (*info != 0)
    return DATAMUNGE_OK;
  double* work = NULL;
  DATAMUNGE_TRY(make_work(query, &lwork, &work));
  if (form_q)
    dorgqr_(&m, &n, &k, a, &m, tau, work, &lwork, info);
  else
    dgeqrf_(&m, &n, a, &m, tau, work, &lwork, info);
  datamunge_free(work);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_lapack_qr(const double* a, double* q, double* r, I64 m, I64 n, bool full, bool* done) {
  *done       = false;
  const I64 k = m < n ? m : n, qcols = full ? m : k;
  const I64 ccols = n > qcols ? n : qcols;
  size_t    bytes = 0;
  DATAMUNGE_TRY(matrix_bytes(m, ccols, &bytes));
  double* c   = datamunge_alloc(bytes);
  double* tau = datamunge_alloc((size_t)k * sizeof *tau);
  if (!c || !tau) {
    datamunge_free(c);
    datamunge_free(tau);
    return no_workspace();
  }
  LI               info   = 0;
  datamunge_status status = datamunge_nn_transpose_into_f64(a, n, c, m, m, n);
  if (status == DATAMUNGE_OK) {
    memset(c + m * n, 0, bytes - (size_t)m * (size_t)n * sizeof *c);
    status = qr_stage(false, (LI)m, (LI)n, (LI)k, c, tau, &info);
  }
  if (status == DATAMUNGE_OK && info == 0) {
    for (I64 i = 0; i < qcols; ++i)
      for (I64 p = 0; p < n; ++p)
        r[i * n + p] = p >= i ? c[i + p * m] : 0.0;
    status = qr_stage(true, (LI)m, (LI)qcols, (LI)k, c, tau, &info);
    if (status == DATAMUNGE_OK && info == 0) {
      status = datamunge_nn_transpose_into_f64(c, m, q, qcols, qcols, m);
      *done  = status == DATAMUNGE_OK;
    }
  }
  datamunge_free(c);
  datamunge_free(tau);
  return status;
}

bool datamunge_nn_lapack_cholesky(const double* a, double* l, I64 n) {
  size_t bytes = 0;
  if (matrix_bytes(n, n, &bytes) != DATAMUNGE_OK)
    return false;
  memcpy(l, a, bytes);
  const char uplo  = 'U';
  const LI   order = (LI)n;
  LI         info  = 0;
  dpotrf_(&uplo, &order, l, &order, &info);
  if (info != 0)
    return false;
  for (I64 i = 0; i < n; ++i)
    memset(l + i * n + i + 1, 0, (size_t)(n - i - 1) * sizeof *l);
  return true;
}

datamunge_status
datamunge_nn_lapack_eig(const double* a, double* wr, double* wi, double* v, I64 n, bool* done) {
  *done        = false;
  size_t bytes = 0;
  DATAMUNGE_TRY(matrix_bytes(n, n, &bytes));
  double* c  = datamunge_alloc(bytes);
  double* vr = v ? datamunge_alloc(bytes) : NULL;
  if (!c || (v && !vr)) {
    datamunge_free(c);
    datamunge_free(vr);
    return no_workspace();
  }

  datamunge_status status = datamunge_nn_transpose_into_f64(a, n, c, n, n, n);
  if (status == DATAMUNGE_OK) {
    const char jobvl = 'N', jobvr = v ? 'V' : 'N';
    const LI   order = (LI)n, one = 1, ldvr = v ? order : one;
    LI         info = 0, lwork = -1;
    double     query = 0, dummy = 0;
    double*    right = v ? vr : &dummy;
    dgeev_(
        &jobvl,
        &jobvr,
        &order,
        c,
        &order,
        wr,
        wi,
        &dummy,
        &one,
        right,
        &ldvr,
        &query,
        &lwork,
        &info);
    if (info == 0) {
      double* work = NULL;
      status       = make_work(query, &lwork, &work);
      if (status == DATAMUNGE_OK) {
        dgeev_(
            &jobvl,
            &jobvr,
            &order,
            c,
            &order,
            wr,
            wi,
            &dummy,
            &one,
            right,
            &ldvr,
            work,
            &lwork,
            &info);
        datamunge_free(work);
        if (info == 0) {
          *done = true;
          if (v)
            status = datamunge_nn_transpose_into_f64(vr, n, v, n, n, n);
        }
      }
    }
  }
  datamunge_free(c);
  datamunge_free(vr);
  return status;
}

/** @brief Provider-native pivots and packed factors of the transposed matrix. */
struct datamunge_nn_LapackLu {
  LI      n;
  double* lu;
  LI*     pivots;
};

datamunge_status datamunge_nn_lapack_lu(const double* a, I64 n, datamunge_nn_LapackLu** factors) {
  *factors     = NULL;
  size_t bytes = 0;
  DATAMUNGE_TRY(matrix_bytes(n, n, &bytes));
  if ((uint64_t)n > (SIZE_MAX - sizeof(datamunge_nn_LapackLu)) / sizeof(LI))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "LAPACK: LU pivot extent");
  datamunge_nn_LapackLu* f = datamunge_alloc(sizeof *f + (size_t)n * sizeof *f->pivots);
  if (!f)
    return no_workspace();
  f->lu = datamunge_alloc(bytes);
  if (!f->lu) {
    datamunge_free(f);
    return no_workspace();
  }
  f->n      = (LI)n;
  f->pivots = (LI*)(f + 1);
  memcpy(f->lu, a, bytes);
  LI info = 0;
  dgetrf_(&f->n, &f->n, f->lu, &f->n, f->pivots, &info);
  if (info == 0)
    *factors = f;
  else
    datamunge_nn_lapack_lu_free(f);
  return DATAMUNGE_OK;
}

void datamunge_nn_lapack_lu_free(datamunge_nn_LapackLu* factors) {
  if (!factors)
    return;
  datamunge_free(factors->lu);
  datamunge_free(factors);
}

bool datamunge_nn_lapack_lu_apply(
    const datamunge_nn_LapackLu* f,
    const double*                b,
    double*                      x,
    double*                      scratch,
    I64                          k,
    bool                         adjoint) {
  if (k == 0)
    return true;
  if (!lapack_size(k))
    return false;
  const bool   linear = k == 1 || f->n == 1;
  const size_t bytes  = (size_t)f->n * (size_t)k * sizeof *b;
  if (linear)
    memcpy(scratch, b, bytes);
  else if (datamunge_nn_transpose_into_f64(b, k, scratch, f->n, f->n, k) != DATAMUNGE_OK)
    return false;
  const char trans = adjoint ? 'N' : 'T';
  const LI   nrhs  = (LI)k;
  LI         info  = 0;
  dgetrs_(&trans, &f->n, &nrhs, f->lu, &f->n, f->pivots, scratch, &f->n, &info);
  if (info != 0)
    return false;
  if (!linear)
    return datamunge_nn_transpose_into_f64(scratch, f->n, x, k, k, f->n) == DATAMUNGE_OK;
  memcpy(x, scratch, bytes);
  return true;
}

datamunge_status datamunge_nn_lapack_solve(
    const double* a,
    const double* b,
    double*       x,
    I64           n,
    I64           k,
    bool          adjoint,
    bool*         done) {
  *done        = false;
  size_t bytes = 0;
  if (k != 0)
    DATAMUNGE_TRY(matrix_bytes(n, k, &bytes));
  datamunge_nn_LapackLu* f;
  DATAMUNGE_TRY(datamunge_nn_lapack_lu(a, n, &f));
  if (!f)
    return DATAMUNGE_OK;
  double     local[64];
  const bool allocated = bytes > sizeof local;
  double*    scratch   = allocated ? datamunge_alloc(bytes) : local;
  if (!scratch) {
    datamunge_nn_lapack_lu_free(f);
    return no_workspace();
  }
  *done = datamunge_nn_lapack_lu_apply(f, b, x, scratch, k, adjoint);
  if (allocated)
    datamunge_free(scratch);
  datamunge_nn_lapack_lu_free(f);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_lapack_determinant(const double* a, I64 n, double* sign, double* logabs, double* det) {
  datamunge_nn_LapackLu* f;
  DATAMUNGE_TRY(datamunge_nn_lapack_lu(a, n, &f));
  if (!f) {
    *sign   = 0.0;
    *logabs = -INFINITY;
    *det    = 0.0;
    return DATAMUNGE_OK;
  }
  double s = 1.0, logd = 0.0, value = 1.0;
  for (I64 i = 0; i < n; ++i) {
    const double pivot = f->lu[i * n + i];
    if (f->pivots[i] != i + 1) {
      s     = -s;
      value = -value;
    }
    if (pivot < 0.0)
      s = -s;
    logd += log(fabs(pivot));
    value *= pivot;
  }
  datamunge_nn_lapack_lu_free(f);
  *sign   = s;
  *logabs = logd;
  *det    = value;
  return DATAMUNGE_OK;
}
#endif

#if defined(DATAMUNGE_HAVE_CBLAS) || (defined(DATAMUNGE_HAVE_LAPACK) && !defined(__APPLE__))
void datamunge_nn_lapack_trsm(
    const double* a,
    const double* b,
    double*       x,
    I64           n,
    I64           k,
    bool          lower,
    bool          adjoint) {
  memcpy(x, b, (size_t)n * (size_t)k * sizeof *x);
#if defined(DATAMUNGE_HAVE_CBLAS)
  cblas_dtrsm(
      CblasRowMajor,
      CblasLeft,
      lower ? CblasLower : CblasUpper,
      adjoint ? CblasTrans : CblasNoTrans,
      CblasNonUnit,
      (int)n,
      (int)k,
      1.0,
      a,
      (int)n,
      x,
      (int)k);
#else
  /* Row-major A X = B is X^T A^T = B^T in column-major. */
  const char   side = 'R', uplo = lower ? 'U' : 'L', trans = adjoint ? 'T' : 'N', diag = 'N';
  const LI     m = (LI)k, order = (LI)n;
  const double one = 1.0;
  dtrsm_(&side, &uplo, &trans, &diag, &m, &order, &one, a, &order, x, &m);
#endif
}
#endif
