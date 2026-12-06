// Batched dense linear algebra with gradients.
//
// Kernels work on one packed float64 matrix at a time (inputs are converted
// on the way in and results back to the input dtype on the way out) and run
// over the batch with parallel_for. Gradients mirror TensorFlow's
// linalg_grad.py and are built from differentiable ops, so they can be
// differentiated again.
//
// With DATAMUNGE_HAVE_LAPACK, large matrices go to LAPACK (and triangular
// solves to BLAS trsm: CBLAS with DATAMUNGE_HAVE_CBLAS, else the LAPACK
// library's Fortran dtrsm_); the built-in kernels stay
// for small matrices and as the fallback. LAPACK is column-major: a packed
// row-major matrix is the column-major transpose, which several drivers use
// directly instead of copying.

#include "datamunge/nn/linalg.hpp"

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/linalg.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <string_view>

#include "blas_dispatch.hpp"
#include "datamunge/nn/blas.hpp"
#include "datamunge/nn/parallel.hpp"
#include <datamunge/nn/parallel.h>
#include "detail.hpp"
#include "gemm.hpp"
#include "linalg_dispatch.h"
#include "linalg_householder.hpp"
#include "linalg_lapack.h"

namespace datamunge::nn {

using detail::nograd;

namespace {

using I64   = std::int64_t;
using Grads = std::vector<Tensor>;

// ---- shape helpers -------------------------------------------------------------------------

DType float_dtype(const Tensor& t) { return is_floating(t.dtype()) ? t.dtype() : DType::Float32; }

Tensor as_float(const Tensor& t) { return detail::as_dtype(t, float_dtype(t)); }

void require_matrix(const Tensor& a, const char* what) {
  if (a.dim() < 2)
    throw std::invalid_argument(std::string(what) + ": expected a tensor of rank >= 2, got " + shape_str(a.shape()));
}

void require_square(const Tensor& a, const char* what) {
  require_matrix(a, what);
  if (a.size(-1) != a.size(-2))
    throw std::invalid_argument(std::string(what) + ": expected square matrices, got " + shape_str(a.shape()));
}

Shape batch_shape(const Shape& s) { return Shape(s.begin(), s.end() - 2); }

Shape with_matrix(Shape batch, I64 m, I64 n) {
  batch.push_back(m);
  batch.push_back(n);
  return batch;
}

Tensor mT(const Tensor& x) { return swapaxes(x, -1, -2); }

/// Packed float64 copy (or alias) for read-only kernel input.
Tensor packed_f64(const Tensor& x) {
  NoGradGuard guard;
  return detail::cast_raw(x, DType::Float64).contiguous();
}

/// Converts a kernel result back to dtype.
Tensor from_f64(const Tensor& x, DType dtype) { return detail::cast_raw(x, dtype); }

/// Runs f(p) for every matrix p of the batch; `cost` is the work per matrix.
template <typename F>
void for_batch(I64 nb, I64 cost, F&& f) {
  const I64 grain = std::max<I64>(1, I64{1 << 16} / std::max<I64>(cost, 1));
  parallel_for(0, nb, grain, [&](I64 lo, I64 hi) {
    for (I64 p = lo; p < hi; ++p) f(p);
  });
}

/// A constant [m, n] mask of `dtype` with value(i, j) as entries.
template <typename F>
Tensor matrix_mask(I64 m, I64 n, DType dtype, F&& value) {
  Tensor  out = empty({m, n}, DType::Float64);
  double* p   = out.data_ptr<double>();
  for (I64 i = 0; i < m; ++i)
    for (I64 j = 0; j < n; ++j) p[i * n + j] = value(i, j);
  return from_f64(out, dtype);
}

Tensor eye_mask(I64 m, I64 n, DType dtype) {
  return matrix_mask(m, n, dtype, [](I64 i, I64 j) { return i == j ? 1.0 : 0.0; });
}

/// x * reciprocal(x^2 + eps), TF's _SafeReciprocal.
Tensor safe_reciprocal(const Tensor& x) { return mul(x, reciprocal(add(square(x), 1e-20))); }

/// f[..., i, j] = 1 / (v_j - v_i) off the diagonal, 0 on it.
Tensor pairwise_reciprocal(const Tensor& v) {
  const I64 n = v.size(-1);
  Tensor    f = safe_reciprocal(sub(expand_dims(v, -2), expand_dims(v, -1)));
  return mul(f, matrix_mask(n, n, v.dtype(), [](I64 i, I64 j) { return i == j ? 0.0 : 1.0; }));
}

/// Identity broadcast to [..., n, n] for the batch of `like`.
Tensor batched_eye(const Shape& batch, I64 n, DType dtype) { return broadcast_to(eye(n, dtype), with_matrix(batch, n, n)); }

// ---- diagonal primitives ---------------------------------------------------------------------

Tensor diag_part_impl(const Tensor& a);

/// [..., k] -> [..., m, n] with the values on the main diagonal (k = min(m, n)).
Tensor diag_embed(const Tensor& d, I64 m, I64 n) {
  const Tensor dc = as_float(d);
  const I64    k  = dc.size(-1);
  if (k != std::min(m, n)) throw std::invalid_argument("matrix_diag: diagonal length does not fit the matrix");
  Shape  batch(dc.shape().begin(), dc.shape().end() - 1);
  Tensor out;
  {
    NoGradGuard guard;
    out = zeros(with_matrix(batch, m, n), dc.dtype());
    detail::dispatch_float(dc.dtype(), "matrix_diag", [&](auto tag) {
      using T            = typename decltype(tag)::type;
      const Tensor src   = nograd(dc).contiguous();
      const T*     s     = src.data_ptr<T>();
      T*           o     = out.data_ptr<T>();
      const I64    nb    = shape_numel(batch);
      for (I64 p = 0; p < nb; ++p)
        for (I64 i = 0; i < k; ++i) o[p * m * n + i * n + i] = s[p * k + i];
    });
  }
  record("MatrixDiag", {dc}, {out}, [](const Grads& g, const Grads&) { return Grads{diag_part_impl(g[0])}; });
  return out;
}

Tensor diag_part_impl(const Tensor& a) {
  require_matrix(a, "matrix_diag_part");
  const Tensor ac = as_float(a);
  const I64    m = ac.size(-2), n = ac.size(-1), k = std::min(m, n);
  const Shape  batch = batch_shape(ac.shape());
  Shape        so    = batch;
  so.push_back(k);
  Tensor out;
  {
    NoGradGuard guard;
    out = empty(so, ac.dtype());
    detail::dispatch_float(ac.dtype(), "matrix_diag_part", [&](auto tag) {
      using T          = typename decltype(tag)::type;
      const Tensor src = nograd(ac).contiguous();
      const T*     s   = src.data_ptr<T>();
      T*           o   = out.data_ptr<T>();
      const I64    nb  = shape_numel(batch);
      for (I64 p = 0; p < nb; ++p)
        for (I64 i = 0; i < k; ++i) o[p * k + i] = s[p * m * n + i * n + i];
    });
  }
  record("MatrixDiagPart", {ac}, {out}, [m, n](const Grads& g, const Grads&) { return Grads{diag_embed(g[0], m, n)}; });
  return out;
}

// ---- kernels (float64, one packed matrix) ---------------------------------------------------

/// Select the existing dot kernel once when each solve fits within one reduction chunk.
datamunge_nn_DotF64 solve_dot(I64 order) {
  return order - 1 <= detail::kDotChunk ? detail::blas_kernels().ddot
                                       : static_cast<datamunge_nn_DotF64>(blas::dot);
}

/// Use the existing dispatched GEMM for a native matrix update.
datamunge_status subtract_product(bool ta, bool tb, I64 m, I64 n, I64 k, const double* a, I64 lda,
                                  const double* b, I64 ldb, double* c, I64 ldc) {
  return base::guard([&] { detail::gemm(ta, tb, m, n, k, -1.0, a, lda, b, ldb, 1.0, c, ldc); });
}

/// Return the native status before using the runtime-selected Cholesky leaf.
datamunge_status cholesky_leaf(const double* a, I64 lda, double* l, I64 ldl, I64 n, bool* positive) {
  return base::guard([&] {
    static thread_local std::vector<double> work;
    work.resize(static_cast<std::size_t>(n * (n + 8) + 8));
    const auto& kernels = detail::blas_kernels();
    if (std::string_view(kernels.name) == "generic") {
      base::check(datamunge_nn_cholesky_lower_work_f64(
          a, static_cast<std::size_t>(lda), l, static_cast<std::size_t>(ldl),
          static_cast<std::size_t>(n), work.data(), positive));
    } else {
      *positive = kernels.dpotrf_small(n, a, lda, l, ldl, work.data());
    }
  });
}

datamunge_status run_cholesky_leaf(double* a, I64 stride, I64 n, bool* positive) {
  return cholesky_leaf(a, stride, a, stride, n, positive);
}

/// Transpose an LU panel with the shared tiled transpose kernel.
datamunge_status transpose_panel(const double* src, I64 lds, double* dst, I64 ldd, I64 rows, I64 cols) {
  return base::guard([&] { detail::transpose_into(src, lds, dst, ldd, rows, cols); });
}

/// Translate each task's status on its own worker to preserve pending C++ exceptions.
datamunge_status run_block_tasks(I64 count, datamunge_nn_BlockTask task, void* data) {
  return base::guard([&] {
    parallel_for(0, count, 1, [&](I64 first, I64 last) { base::check(task(first, last, data)); });
  });
}

/// Bind the current C++ execution kernels for a blocked factorization or solve.
datamunge_nn_BlockOpsF64 blocked_ops() {
  const auto& kernels = detail::blas_kernels();
  return {subtract_product, kernels.dtrsm_rows, run_cholesky_leaf,
          transpose_panel, run_block_tasks, datamunge_nn_get_num_threads, kernels.daxpy};
}

constexpr datamunge_nn_LinalgOps linalg_ops{
    blocked_ops, solve_dot, cholesky_leaf,
    [](const double* a, double* q, double* r, I64 m, I64 n, bool full) {
      return base::guard([&] { detail::qr_householder(a, q, r, m, n, full); });
    },
    [](const double* a, double* e, double* v, I64 n) {
      return base::guard([&] { detail::eigh_householder(a, e, v, n); });
    },
    [](const double* a, double* s, double* u, double* v, I64 m, I64 n, bool full) {
      return base::guard([&] { detail::svd_householder(a, s, u, v, m, n, full); });
    }};

// ---- forward drivers -------------------------------------------------------------------------

struct Broadcast2 {
  Tensor a, b;  // packed float64, broadcast to a common batch
  Shape  batch;
};

Broadcast2 broadcast_pair(const Tensor& a, const Tensor& b) {
  Broadcast2 r;
  r.batch = broadcast_shapes(batch_shape(a.shape()), batch_shape(b.shape()));
  NoGradGuard guard;
  // Equal batch shapes already have the right layout. The guarded packing
  // path only reads its inputs, so no detached TensorImpl copies are needed.
  r.a = packed_f64(batch_shape(a.shape()) == r.batch ? a : broadcast_to(a, with_matrix(r.batch, a.size(-2), a.size(-1))));
  r.b = packed_f64(batch_shape(b.shape()) == r.batch ? b : broadcast_to(b, with_matrix(r.batch, b.size(-2), b.size(-1))));
  return r;
}

Tensor triangular_solve_raw(const Tensor& a, const Tensor& b, bool lower, bool adjoint, DType dt) {
  Broadcast2 bc = broadcast_pair(a, b);
  const I64  n = a.size(-1), k = b.size(-1), nb = shape_numel(bc.batch);
  Tensor     out = empty(with_matrix(bc.batch, n, k), DType::Float64);
  const double* pa = bc.a.data_ptr<double>();
  const double* pb = bc.b.data_ptr<double>();
  double*       po = out.data_ptr<double>();
  for_batch(nb, n * n * k, [&](I64 p) {
    base::check(datamunge_nn_triangular_solve_dispatch(
        pa + p * n * n, pb + p * n * k, po + p * n * k, n, k, lower, adjoint, &linalg_ops));
  });
  return from_f64(out, dt);
}

Tensor solve_raw(const Tensor& a, const Tensor& b, bool adjoint, DType dt) {
  const Shape batch = broadcast_shapes(batch_shape(a.shape()), batch_shape(b.shape()));
  const I64 count = shape_numel(batch);
  if (count > 1 && shape_numel(batch_shape(a.shape())) == 1) {
    // All RHS batches use the same coefficient matrix. Keep its packed storage
    // once and reuse its factors; each worker owns its RHS conversion scratch.
    NoGradGuard guard;
    const I64 n = a.size(-1), k = b.size(-1);
    const Tensor pa = packed_f64(a);
    const Tensor pb = packed_f64(batch_shape(b.shape()) == batch ? b : broadcast_to(b, with_matrix(batch, n, k)));
    Tensor out = empty(with_matrix(batch, n, k), DType::Float64);
    datamunge_nn_SharedLu* raw;
    base::check(datamunge_nn_shared_lu(pa.data_ptr<double>(), n, adjoint, &raw, &linalg_ops));
    const base::Handle<datamunge_nn_SharedLu, datamunge_nn_shared_lu_free> factors(raw);
    if (!factors) throw std::invalid_argument("solve: input matrix is not invertible");
    const double* rhs = pb.data_ptr<double>();
    double* dst = out.data_ptr<double>();
    const I64 grain = std::max<I64>(1, I64{1 << 16} / std::max<I64>(n * n * (n + k), 1));
    parallel_for(0, count, grain, [&](I64 lo, I64 hi) {
      std::vector<double> scratch(datamunge_nn_shared_lu_scratch(factors.get(), k));
      for (I64 p = lo; p < hi; ++p) {
        bool solved;
        base::check(datamunge_nn_shared_lu_apply(
            factors.get(), rhs + p * n * k, dst + p * n * k, scratch.data(), k, &solved, &linalg_ops));
        if (!solved)
          throw std::invalid_argument("solve: input matrix is not invertible");
      }
    });
    return from_f64(out, dt);
  }
  Broadcast2 bc = broadcast_pair(a, b);
  const I64  n = a.size(-1), k = b.size(-1), nb = shape_numel(bc.batch);
  Tensor     out = empty(with_matrix(bc.batch, n, k), DType::Float64);
  const double* pa = bc.a.data_ptr<double>();
  const double* pb = bc.b.data_ptr<double>();
  double*       po = out.data_ptr<double>();
  for_batch(nb, n * n * (n + k), [&](I64 p) {
    bool solved;
    base::check(datamunge_nn_lu_solve_dispatch(
        pa + p * n * n, pb + p * n * k, po + p * n * k, n, k, adjoint, &solved, &linalg_ops));
    if (!solved)
      throw std::invalid_argument("solve: input matrix is not invertible");
  });
  return from_f64(out, dt);
}

/// sign and log|det| (and det) of each matrix, as float64 [batch].
void lu_det_raw(const Tensor& a, Tensor* sign, Tensor* logabs, Tensor* det_out) {
  const Tensor  pa = packed_f64(a);
  const I64     n = a.size(-1);
  const Shape   batch = batch_shape(a.shape());
  const I64     nb    = shape_numel(batch);
  Tensor        ts = empty(batch, DType::Float64), tl = empty(batch, DType::Float64), td = empty(batch, DType::Float64);
  const double* src = pa.data_ptr<double>();
  double *      ps = ts.data_ptr<double>(), *pl = tl.data_ptr<double>(), *pd = td.data_ptr<double>();
  for_batch(nb, n * n * n, [&](I64 p) {
    base::check(datamunge_nn_lu_det_dispatch(src + p * n * n, n, ps + p, pl + p, pd + p, &linalg_ops));
  });
  if (sign) *sign = ts;
  if (logabs) *logabs = tl;
  if (det_out) *det_out = td;
}

// ---- complex helpers for the eig gradient (differentiable nn ops) ------------------------------

ComplexTensor cmatmul(const ComplexTensor& a, const ComplexTensor& b) {
  return {sub(matmul(a.real, b.real), matmul(a.imag, b.imag)), add(matmul(a.real, b.imag), matmul(a.imag, b.real))};
}

ComplexTensor cadjoint(const ComplexTensor& a) { return {mT(a.real), neg(mT(a.imag))}; }

ComplexTensor cdiag(const ComplexTensor& d) { return {matrix_diag(d.real), matrix_diag(d.imag)}; }

/// Solves A X = B for complex A via the real embedding [[Re, -Im], [Im, Re]].
ComplexTensor csolve(const ComplexTensor& a, const ComplexTensor& b) {
  const I64    n   = a.size(-1);
  const Tensor m   = concat({concat({a.real, neg(a.imag)}, -1), concat({a.imag, a.real}, -1)}, -2);
  const Tensor x   = solve(m, concat({b.real, b.imag}, -2));
  return {slice_axis(x, -2, 0, n), slice_axis(x, -2, n, 2 * n)};
}

}  // namespace

// ---- structure -------------------------------------------------------------------------------

Tensor matrix_diag(const Tensor& diagonal) {
  if (diagonal.dim() < 1) throw std::invalid_argument("matrix_diag: expected rank >= 1");
  const I64 n = diagonal.size(-1);
  return diag_embed(diagonal, n, n);
}

Tensor matrix_diag_part(const Tensor& a) { return diag_part_impl(a); }

Tensor set_diag(const Tensor& a, const Tensor& diagonal) {
  require_matrix(a, "set_diag");
  const Tensor ac = as_float(a);
  const I64    m = ac.size(-2), n = ac.size(-1);
  const Tensor d = detail::as_dtype(diagonal, ac.dtype());
  const Tensor emb  = diag_embed(d, m, n);
  const Tensor mask = detail::cast_raw(eye_mask(m, n, DType::Float64), DType::Bool);
  return where(mask, emb, ac);
}

Tensor band_part(const Tensor& a, std::int64_t num_lower, std::int64_t num_upper) {
  require_matrix(a, "band_part");
  const I64 m = a.size(-2), n = a.size(-1);
  const Tensor mask = matrix_mask(m, n, DType::Float64, [&](I64 i, I64 j) {
    return ((num_lower < 0 || i - j <= num_lower) && (num_upper < 0 || j - i <= num_upper)) ? 1.0 : 0.0;
  });
  return where(detail::cast_raw(mask, DType::Bool), a, scalar_like(0.0, a));
}

Tensor trace(const Tensor& a) { return sum(matrix_diag_part(a), {-1}); }

Tensor matrix_transpose(const Tensor& a) {
  require_matrix(a, "matrix_transpose");
  return mT(a);
}

// ---- decompositions ----------------------------------------------------------------------------

Tensor cholesky(const Tensor& a) {
  require_square(a, "cholesky");
  const Tensor ac = as_float(a);
  const DType  dt = ac.dtype();
  const I64    n  = ac.size(-1);
  Tensor       out;
  {
    NoGradGuard   guard;
    const Tensor  pa  = packed_f64(ac);
    Tensor        l   = empty(ac.shape(), DType::Float64);
    const double* src = pa.data_ptr<double>();
    double*       dst = l.data_ptr<double>();
    for_batch(shape_numel(batch_shape(ac.shape())), n * n * n, [&](I64 p) {
      bool positive;
      base::check(datamunge_nn_cholesky_dispatch(src + p * n * n, dst + p * n * n, n, &positive, &linalg_ops));
      if (!positive)
        throw std::invalid_argument("cholesky: matrix is not positive definite (Cholesky decomposition was not successful)");
    });
    out = from_f64(l, dt);
  }
  record(
      "Cholesky", {ac}, {out},
      [n, dt](const Grads& g, const Grads& o) {
        const Tensor& L     = o[0];
        const Tensor  linv  = triangular_solve(L, batched_eye(batch_shape(L.shape()), n, dt), true, false);
        // phi(L^T G): lower triangle with a halved diagonal.
        const Tensor  phi   = matrix_mask(n, n, dt, [](I64 i, I64 j) { return i > j ? 1.0 : i == j ? 0.5 : 0.0; });
        const Tensor  mid   = mul(matmul(L, g[0], true, false), phi);
        const Tensor  grad  = matmul(matmul(linv, mid, true, false), linv);
        return Grads{mul(add(grad, mT(grad)), 0.5)};
      },
      true);
  return out;
}

QrResult qr(const Tensor& a, bool full_matrices) {
  require_matrix(a, "qr");
  const Tensor ac = as_float(a);
  const DType  dt = ac.dtype();
  const I64    m = ac.size(-2), n = ac.size(-1), k = std::min(m, n);
  const I64    qc = full_matrices ? m : k, rr = full_matrices ? m : k;
  const Shape  batch = batch_shape(ac.shape());
  QrResult     res;
  {
    NoGradGuard   guard;
    const Tensor  pa = packed_f64(ac);
    Tensor        q = empty(with_matrix(batch, m, qc), DType::Float64), r = empty(with_matrix(batch, rr, n), DType::Float64);
    const double* src = pa.data_ptr<double>();
    double *      pq = q.data_ptr<double>(), *pr = r.data_ptr<double>();
    for_batch(shape_numel(batch), m * n * k, [&](I64 p) {
      base::check(datamunge_nn_qr_dispatch(
          src + p * m * n, pq + p * m * qc, pr + p * rr * n, m, n, full_matrices, &linalg_ops));
    });
    res.q = from_f64(q, dt);
    res.r = from_f64(r, dt);
  }
  SavedTensor sa(ac);
  record(
      "Qr", {ac}, {res.q, res.r},
      [sa, m, n, full_matrices](const Grads& g, const Grads& o) {
        if (full_matrices && m != n)
          throw std::invalid_argument("qr: gradient not implemented for full_matrices with non-square input (as TF)");
        // TF _QrGradSquareAndDeepMatrices
        const auto deep = [](const Tensor& q, const Tensor& r, const Tensor& dq, const Tensor& dr) {
          const auto tri_solve = [](const Tensor& x, const Tensor& rr) {  // x R^{-T}
            return mT(triangular_solve(rr, mT(x), false, false));
          };
          const Tensor qdq  = matmul(q, dq, true, false);
          const Tensor qdq_ = sub(qdq, mT(qdq));
          const Tensor rdr  = matmul(r, dr, false, true);
          const Tensor rdr_ = sub(rdr, mT(rdr));
          const Tensor tril = band_part(add(qdq_, rdr_), -1, 0);
          const Tensor ga   = matmul(q, add(dr, tri_solve(tril, r)));
          const Tensor gb   = tri_solve(sub(dq, matmul(q, qdq)), r);
          return add(ga, gb);
        };
        const Tensor &q = o[0], &r = o[1];
        if (m >= n) return Grads{deep(q, r, g[0], g[1])};
        // Wide: A = [X | Y], R = [U | V]; reduce to the square case.
        const Tensor& A  = sa.get();
        const Tensor  y  = slice_axis(A, -1, m, n);
        const Tensor  u  = slice_axis(r, -1, 0, m);
        const Tensor  dv = slice_axis(g[1], -1, m, n);
        const Tensor  du = slice_axis(g[1], -1, 0, m);
        const Tensor  dq = add(g[0], matmul(y, dv, false, true));
        const Tensor  dx = deep(q, u, dq, du);
        const Tensor  dy = matmul(q, dv);
        return Grads{concat({dx, dy}, -1)};
      },
      true);
  return res;
}

SvdResult svd(const Tensor& a, bool compute_uv, bool full_matrices) {
  require_matrix(a, "svd");
  const Tensor ac = as_float(a);
  const DType  dt = ac.dtype();
  const I64    m = ac.size(-2), n = ac.size(-1), k = std::min(m, n);
  const I64    uc = full_matrices ? m : k, vc = full_matrices ? n : k;
  const Shape  batch = batch_shape(ac.shape());
  SvdResult    res;
  {
    NoGradGuard  guard;
    const Tensor pa = packed_f64(ac);
    Shape        ss = batch;
    ss.push_back(k);
    Tensor s = empty(ss, DType::Float64), u, v;
    if (compute_uv) u = empty(with_matrix(batch, m, uc), DType::Float64), v = empty(with_matrix(batch, n, vc), DType::Float64);
    const double* src = pa.data_ptr<double>();
    double*       ps  = s.data_ptr<double>();
    double*       pu  = compute_uv ? u.data_ptr<double>() : nullptr;
    double*       pv  = compute_uv ? v.data_ptr<double>() : nullptr;
    for_batch(shape_numel(batch), 10 * m * n * k, [&](I64 p) {
      base::check(datamunge_nn_svd_dispatch(
          src + p * m * n, ps + p * k, pu ? pu + p * m * uc : nullptr, pv ? pv + p * n * vc : nullptr,
          m, n, full_matrices, &linalg_ops));
    });
    res.s = from_f64(s, dt);
    if (compute_uv) res.u = from_f64(u, dt), res.v = from_f64(v, dt);
  }
  SavedTensor sa(ac);
  if (!compute_uv) {
    record("Svd", {ac}, {res.s}, [sa](const Grads& g, const Grads&) {
      const SvdResult full = svd(sa.get(), true, false);
      return Grads{matmul(full.u, matmul(matrix_diag(g[0]), full.v, false, true))};
    });
    return res;
  }
  record(
      "Svd", {ac}, {res.s, res.u, res.v},
      [m0 = m, n0 = n, full_matrices](const Grads& g, const Grads& o) {
        I64    m = m0, n = n0;
        Tensor s = o[0], u = o[1], v = o[2], gs = g[0], gu = g[1], gv = g[2];
        const bool use_adjoint = m > n;
        if (use_adjoint) {
          std::swap(m, n);
          std::swap(u, v);
          std::swap(gu, gv);
        }
        if (full_matrices && std::abs(m - n) > 1)
          throw std::invalid_argument("svd: gradient not implemented for full_matrices with |m - n| > 1 (as TF)");
        const Tensor s_mat     = matrix_diag(s);
        const Tensor f         = pairwise_reciprocal(square(s));
        const Tensor s_inv_mat = matrix_diag(safe_reciprocal(s));
        const Tensor v1        = slice_axis(v, -1, 0, m);
        const Tensor gv1       = slice_axis(gv, -1, 0, m);
        const Tensor u_gu      = matmul(u, gu, true, false);
        const Tensor v_gv      = matmul(v1, gv1, true, false);
        const Tensor f_u       = mul(f, u_gu);
        const Tensor f_v       = mul(f, v_gv);
        const Tensor term1_nouv =
            add(add(matrix_diag(gs), matmul(add(f_u, mT(f_u)), s_mat)), matmul(s_mat, add(f_v, mT(f_v))));
        Tensor grad = matmul(u, matmul(term1_nouv, v1, false, true));
        if (m != n) {
          const Tensor gv1t       = mT(gv1);
          const Tensor gv1t_v1    = matmul(gv1t, v1);
          Tensor       term2_nous = sub(gv1t, matmul(gv1t_v1, v1, false, true));
          if (full_matrices) {
            const Tensor v2     = slice_axis(v, -1, m, n);
            const Tensor gv2    = slice_axis(gv, -1, m, n);
            const Tensor v1t_gv2 = matmul(v1, gv2, true, false);
            term2_nous          = sub(term2_nous, matmul(v1t_gv2, v2, false, true));
          }
          grad = add(grad, matmul(matmul(u, s_inv_mat), term2_nous));
        }
        return Grads{use_adjoint ? mT(grad) : grad};
      },
      true);
  return res;
}

EighResult eigh(const Tensor& a, bool compute_v) {
  require_square(a, "eigh");
  const Tensor ac = as_float(a);
  const DType  dt = ac.dtype();
  const I64    n  = ac.size(-1);
  const Shape  batch = batch_shape(ac.shape());
  EighResult   res;
  {
    NoGradGuard  guard;
    const Tensor pa = packed_f64(ac);
    Shape        es = batch;
    es.push_back(n);
    Tensor        e = empty(es, DType::Float64), v;
    if (compute_v) v = empty(ac.shape(), DType::Float64);
    const double* src = pa.data_ptr<double>();
    double *      pe = e.data_ptr<double>(), *pv = compute_v ? v.data_ptr<double>() : nullptr;
    for_batch(shape_numel(batch), 10 * n * n * n, [&](I64 p) {
      base::check(datamunge_nn_eigh_dispatch(
          src + p * n * n, pe + p * n, pv ? pv + p * n * n : nullptr, n, &linalg_ops));
    });
    res.e = from_f64(e, dt);
    if (compute_v) res.v = from_f64(v, dt);
  }
  // The forward reads only the lower triangle: symmetrise the gradient and keep its lower part.
  const auto finish = [](const Tensor& grad) {
    const Tensor sym = band_part(add(grad, mT(grad)), -1, 0);
    return set_diag(sym, mul(matrix_diag_part(sym), 0.5));
  };
  if (!compute_v) {
    SavedTensor sa(ac);
    record("SelfAdjointEigV2", {ac}, {res.e}, [sa, finish](const Grads& g, const Grads&) {
      const Tensor v = eigh(sa.get(), true).v;
      return Grads{finish(matmul(v, matmul(matrix_diag(g[0]), v, false, true)))};
    });
    return res;
  }
  record(
      "SelfAdjointEigV2", {ac}, {res.e, res.v},
      [finish](const Grads& g, const Grads& o) {
        const Tensor &e = o[0], &v = o[1];
        const Tensor  f = pairwise_reciprocal(e);
        const Tensor  inner = add(matrix_diag(g[0]), mul(f, matmul(v, g[1], true, false)));
        return Grads{finish(matmul(v, matmul(inner, v, false, true)))};
      },
      true);
  return res;
}

EighResult self_adjoint_eig(const Tensor& a, bool compute_v) { return eigh(a, compute_v); }

Tensor eigvalsh(const Tensor& a) { return eigh(a, false).e; }

// ---- solves and determinants ---------------------------------------------------------------------

Tensor triangular_solve(const Tensor& a, const Tensor& b, bool lower, bool adjoint) {
  require_square(a, "triangular_solve");
  require_matrix(b, "triangular_solve");
  const DType dt = promote_types(float_dtype(a), float_dtype(b));
  const Tensor ac = detail::as_dtype(a, dt), bc = detail::as_dtype(b, dt);
  if (bc.size(-2) != ac.size(-1))
    throw std::invalid_argument("triangular_solve: shapes " + shape_str(ac.shape()) + " and " + shape_str(bc.shape()) +
                                " do not fit");
  Tensor out;
  {
    NoGradGuard guard;
    out = triangular_solve_raw(ac, bc, lower, adjoint, dt);
  }
  SavedTensor sa(ac);
  const Shape as = ac.shape(), bs = bc.shape();
  record(
      "MatrixTriangularSolve", {ac, bc}, {out},
      [sa, as, bs, lower, adjoint](const Grads& g, const Grads& o) {
        const Tensor& A  = sa.get();
        const Tensor& c  = o[0];
        const Tensor  gb = triangular_solve(A, g[0], lower, !adjoint);
        Tensor        ga = adjoint ? neg(matmul(c, gb, false, true)) : neg(matmul(gb, c, false, true));
        ga               = lower ? band_part(ga, -1, 0) : band_part(ga, 0, -1);
        return Grads{sum_to(ga, as), sum_to(gb, bs)};
      },
      true);
  return out;
}

Tensor solve(const Tensor& a, const Tensor& b, bool adjoint) {
  require_square(a, "solve");
  require_matrix(b, "solve");
  const DType  dt = promote_types(float_dtype(a), float_dtype(b));
  const Tensor ac = detail::as_dtype(a, dt), bc = detail::as_dtype(b, dt);
  if (bc.size(-2) != ac.size(-1))
    throw std::invalid_argument("solve: shapes " + shape_str(ac.shape()) + " and " + shape_str(bc.shape()) + " do not fit");
  Tensor out;
  {
    NoGradGuard guard;
    out = solve_raw(ac, bc, adjoint, dt);
  }
  SavedTensor sa(ac);
  const Shape as = ac.shape(), bs = bc.shape();
  record(
      "MatrixSolve", {ac, bc}, {out},
      [sa, as, bs, adjoint](const Grads& g, const Grads& o) {
        const Tensor& A  = sa.get();
        const Tensor& c  = o[0];
        const Tensor  gb = solve(A, g[0], !adjoint);
        const Tensor  ga = adjoint ? neg(matmul(c, gb, false, true)) : neg(matmul(gb, c, false, true));
        return Grads{sum_to(ga, as), sum_to(gb, bs)};
      },
      true);
  return out;
}

Tensor cholesky_solve(const Tensor& chol, const Tensor& b) {
  return triangular_solve(chol, triangular_solve(chol, b, true, false), true, true);
}

Tensor inverse(const Tensor& a, bool adjoint) {
  require_square(a, "inverse");
  const Tensor ac = as_float(a);
  return solve(ac, batched_eye(batch_shape(ac.shape()), ac.size(-1), ac.dtype()), adjoint);
}

Tensor det(const Tensor& a) {
  require_square(a, "det");
  const Tensor ac = as_float(a);
  Tensor       out;
  {
    NoGradGuard guard;
    Tensor      d;
    lu_det_raw(ac, nullptr, nullptr, &d);
    out = from_f64(d, ac.dtype());
  }
  SavedTensor sa(ac);
  record(
      "MatrixDeterminant", {ac}, {out},
      [sa](const Grads& g, const Grads& o) {
        const Tensor scale = expand_dims(expand_dims(mul(g[0], o[0]), -1), -1);
        return Grads{mul(scale, inverse(sa.get(), true))};
      },
      true);
  return out;
}

SlogdetResult slogdet(const Tensor& a) {
  require_square(a, "slogdet");
  const Tensor  ac = as_float(a);
  SlogdetResult res;
  {
    NoGradGuard guard;
    Tensor      s, l;
    lu_det_raw(ac, &s, &l, nullptr);
    res.sign        = from_f64(s, ac.dtype());
    res.log_abs_det = from_f64(l, ac.dtype());
  }
  SavedTensor sa(ac);
  record("LogMatrixDeterminant", {ac}, {res.sign, res.log_abs_det}, [sa](const Grads& g, const Grads&) {
    return Grads{mul(expand_dims(expand_dims(g[1], -1), -1), inverse(sa.get(), true))};
  });
  return res;
}

Tensor logdet(const Tensor& a) { return mul(sum(log(matrix_diag_part(cholesky(a))), {-1}), 2.0); }

// ---- least squares, pseudo-inverse, general eigen -------------------------------------------------

Tensor lstsq(const Tensor& a, const Tensor& b, double l2_regularizer, bool fast) {
  require_matrix(a, "lstsq");
  require_matrix(b, "lstsq");
  const DType  dt = promote_types(float_dtype(a), float_dtype(b));
  const Tensor ac = detail::as_dtype(a, dt), bc = detail::as_dtype(b, dt);
  if (bc.size(-2) != ac.size(-2))
    throw std::invalid_argument("lstsq: shapes " + shape_str(ac.shape()) + " and " + shape_str(bc.shape()) + " do not fit");
  if (!fast) return matmul(pinv(ac), bc);
  const I64 m = ac.size(-2), n = ac.size(-1);
  // TF's composite: Cholesky of the regularised Gramian of the smaller side.
  const auto gram_chol = [&](bool first_kind) {
    Tensor gram = first_kind ? matmul(ac, ac, true, false) : matmul(ac, ac, false, true);
    if (l2_regularizer != 0.0) gram = add(gram, mul(eye(first_kind ? n : m, dt), l2_regularizer));
    return cholesky(gram);
  };
  if (m >= n) return cholesky_solve(gram_chol(true), matmul(ac, bc, true, false));
  return matmul(ac, cholesky_solve(gram_chol(false), bc), true, false);
}

Tensor matrix_solve_ls(const Tensor& a, const Tensor& b, double l2_regularizer, bool fast) {
  return lstsq(a, b, l2_regularizer, fast);
}

Tensor pinv(const Tensor& a, double rcond) {
  require_matrix(a, "pinv");
  const Tensor ac = as_float(a);
  const I64    m = ac.size(-2), n = ac.size(-1);
  if (std::min(m, n) == 0) return zeros(with_matrix(batch_shape(ac.shape()), n, m), ac.dtype());
  if (rcond < 0) {
    const double eps = ac.dtype() == DType::Float64 ? std::numeric_limits<double>::epsilon()
                                                    : static_cast<double>(std::numeric_limits<float>::epsilon());
    rcond = 10.0 * static_cast<double>(std::max(m, n)) * eps;
  }
  const SvdResult r      = svd(ac, true, false);
  const Tensor    cutoff = mul(max(r.s, {-1}, true), rcond);
  const Tensor    s      = where(greater(r.s, cutoff), r.s, std::numeric_limits<double>::infinity());
  return matmul(div(r.v, expand_dims(s, -2)), r.u, false, true);
}

EigResult eig(const Tensor& a, bool compute_v) {
  require_square(a, "eig");
  const Tensor ac = as_float(a);
  const DType  dt = ac.dtype();
  const I64    n  = ac.size(-1);
  const Shape  batch = batch_shape(ac.shape());
  Tensor       er, ei, vr, vi;
  {
    NoGradGuard  guard;
    const Tensor pa = packed_f64(ac);
    Shape        es = batch;
    es.push_back(n);
    Tensor ter = empty(es, DType::Float64), tei = empty(es, DType::Float64), tvr, tvi;
    if (compute_v) tvr = empty(ac.shape(), DType::Float64), tvi = empty(ac.shape(), DType::Float64);
    const double* src = pa.data_ptr<double>();
    double *      per = ter.data_ptr<double>(), *pei = tei.data_ptr<double>();
    double *      pvr = compute_v ? tvr.data_ptr<double>() : nullptr, *pvi = compute_v ? tvi.data_ptr<double>() : nullptr;
    for_batch(shape_numel(batch), 30 * n * n * n, [&](I64 p) {
      base::check(datamunge_nn_eig_dispatch(
          src + p * n * n, per + p * n, pei + p * n, pvr ? pvr + p * n * n : nullptr,
          pvi ? pvi + p * n * n : nullptr, n));
    });
    er = from_f64(ter, dt);
    ei = from_f64(tei, dt);
    if (compute_v) vr = from_f64(tvr, dt), vi = from_f64(tvi, dt);
  }
  if (compute_v) {
    // TF's _EigGrad.
    record(
        "Eig", {ac}, {er, ei, vr, vi},
        [n, dt](const Grads& g, const Grads& o) {
          const ComplexTensor e{o[0], o[1]}, v{o[2], o[3]}, ge{g[0], g[1]}, gv{g[2], g[3]};
          const ComplexTensor vt = cadjoint(v);
          // f[i, j] = conj(1 / (e_j - e_i)) off the diagonal, 0 on it.
          const Tensor dr   = sub(expand_dims(e.real, -2), expand_dims(e.real, -1));
          const Tensor di   = sub(expand_dims(e.imag, -2), expand_dims(e.imag, -1));
          const Tensor off  = matrix_mask(n, n, dt, [](I64 i, I64 j) { return i == j ? 0.0 : 1.0; });
          const Tensor inv  = mul(reciprocal(add(add(square(dr), square(di)), 1e-20)), off);
          const ComplexTensor f{mul(dr, inv), mul(di, inv)};
          const ComplexTensor vgv = cmatmul(vt, gv);
          const Tensor        dgp = matrix_diag(matrix_diag_part(vgv.real));
          const ComplexTensor vtv = cmatmul(vt, v);
          const ComplexTensor t{matmul(vtv.real, dgp), matmul(vtv.imag, dgp)};
          const ComplexTensor mid = complex_add(cdiag(ge), complex_mul(f, complex_sub(vgv, t)));
          return Grads{csolve(vt, cmatmul(mid, vt)).real};
        },
        true);
  } else {
    SavedTensor sa(ac);
    record("Eig", {ac}, {er, ei}, [sa](const Grads& g, const Grads&) {
      const ComplexTensor vt = cadjoint(eig(sa.get(), true).v);
      return Grads{csolve(vt, cmatmul(cdiag(ComplexTensor{g[0], g[1]}), vt)).real};
    });
  }
  EigResult res;
  res.e = ComplexTensor{er, ei};
  if (compute_v) res.v = ComplexTensor{vr, vi};
  return res;
}

ComplexTensor eigvals(const Tensor& a) { return eig(a, false).e; }

static_assert(static_cast<int>(LinalgBackend::Auto) == DATAMUNGE_NN_LINALG_AUTO);
static_assert(static_cast<int>(LinalgBackend::Builtin) == DATAMUNGE_NN_LINALG_BUILTIN);
static_assert(static_cast<int>(LinalgBackend::Lapack) == DATAMUNGE_NN_LINALG_LAPACK);

void set_linalg_backend(LinalgBackend backend) { datamunge_nn_linalg_backend_set(static_cast<int>(backend)); }

LinalgBackend linalg_backend() { return static_cast<LinalgBackend>(datamunge_nn_linalg_backend_get()); }

bool linalg_has_lapack() { return datamunge_nn_lapack_available(); }

}  // namespace datamunge::nn
