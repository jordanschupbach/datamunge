// Tensor adapters and differentiable compositions for the native FFT kernels.

#include "datamunge/nn/fft.hpp"

#include <limits>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/fft.h"

#include "detail.hpp"

namespace datamunge::nn {

using base::check;
using detail::dispatch_float;
using detail::nograd;
using Grads = std::vector<Tensor>;
using I64   = std::int64_t;

namespace {

DType float_dtype(const Tensor& t) { return is_floating(t.dtype()) ? t.dtype() : DType::Float32; }

Tensor as_float(const Tensor& t) { return is_floating(t.dtype()) ? t : cast(t, DType::Float32); }

void check_complex(const ComplexTensor& x, const char* what) {
  if (!x.real.defined() || !x.imag.defined())
    throw std::invalid_argument(std::string(what) + ": both parts of the complex tensor must be defined");
  if (x.real.shape() != x.imag.shape() || x.real.dtype() != x.imag.dtype())
    throw std::invalid_argument(std::string(what) + ": real and imaginary parts differ in shape or dtype (" +
                                shape_str(x.real.shape()) + " vs " + shape_str(x.imag.shape()) + ")");
  if (x.real.dim() < 1) throw std::invalid_argument(std::string(what) + ": needs rank >= 1");
}

/// Crops or zero-pads `t` along `axis` to `length`.
Tensor fit_axis(const Tensor& t, I64 axis, I64 length) {
  const I64 a   = detail::normalize_axis(axis, t.dim(), "fft");
  const I64 cur = t.size(a);
  if (cur == length) return t;
  if (cur > length) return slice_axis(t, a, 0, length);
  std::vector<std::pair<I64, I64>> p(static_cast<std::size_t>(t.dim()), {0, 0});
  p[static_cast<std::size_t>(a)] = {0, length - cur};
  return pad(t, p);
}

ComplexTensor fit_axis(const ComplexTensor& t, I64 axis, I64 length) {
  return {fit_axis(t.real, axis, length), fit_axis(t.imag, axis, length)};
}

/// Full linear convolution length for two positive axes.
I64 convolution_extent(I64 a, I64 b) {
  if (a > std::numeric_limits<I64>::max() - (b - 1))
    throw std::overflow_error("fft convolution: length overflow");
  return a + (b - 1);
}

}  // namespace

void fft_inplace(std::complex<double>* data, std::int64_t n, bool inverse) {
  if (n < 1) return;
  // std::complex<double> guarantees array-oriented access to both components.
  check(datamunge_nn_fft_inplace(reinterpret_cast<double*>(data), n, inverse));
}

// ---- complex helpers -------------------------------------------------------------------------

ComplexTensor make_complex(const Tensor& real, const Tensor& imag) {
  if (!real.defined()) throw std::invalid_argument("make_complex: undefined real part");
  if (!imag.defined()) {
    const Tensor re = as_float(real);
    return {re, zeros(re.shape(), re.dtype())};
  }
  const DType dt = (float_dtype(real) == DType::Float64 || float_dtype(imag) == DType::Float64) ? DType::Float64
                                                                                                 : DType::Float32;
  Tensor re = detail::as_dtype(real, dt), im = detail::as_dtype(imag, dt);
  if (re.shape() != im.shape()) {
    const Shape s = broadcast_shapes(re.shape(), im.shape());
    re            = broadcast_to(re, s);
    im            = broadcast_to(im, s);
  }
  return {re, im};
}

ComplexTensor complex_add(const ComplexTensor& a, const ComplexTensor& b) { return {a.real + b.real, a.imag + b.imag}; }
ComplexTensor complex_sub(const ComplexTensor& a, const ComplexTensor& b) { return {a.real - b.real, a.imag - b.imag}; }

ComplexTensor complex_mul(const ComplexTensor& a, const ComplexTensor& b) {
  return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

ComplexTensor complex_div(const ComplexTensor& a, const ComplexTensor& b) {
  const Tensor den = complex_abs_squared(b);
  return {(a.real * b.real + a.imag * b.imag) / den, (a.imag * b.real - a.real * b.imag) / den};
}

ComplexTensor complex_scale(const ComplexTensor& a, const Tensor& factor) { return {a.real * factor, a.imag * factor}; }
ComplexTensor complex_scale(const ComplexTensor& a, double factor) { return {a.real * factor, a.imag * factor}; }
ComplexTensor complex_conj(const ComplexTensor& a) { return {a.real, neg(a.imag)}; }
ComplexTensor complex_neg(const ComplexTensor& a) { return {neg(a.real), neg(a.imag)}; }

Tensor complex_abs_squared(const ComplexTensor& a) { return square(a.real) + square(a.imag); }

Tensor complex_abs(const ComplexTensor& a) {
  const Tensor s    = complex_abs_squared(a);
  const Tensor pos  = greater(s, 0.0);
  const Tensor safe = where(pos, s, 1.0);  // keeps sqrt's gradient finite at 0
  return where(pos, sqrt(safe), 0.0);
}

Tensor complex_angle(const ComplexTensor& a) {
  const Tensor pos = greater(complex_abs_squared(a), 0.0);
  return atan2(where(pos, a.imag, 0.0), where(pos, a.real, 1.0));
}

ComplexTensor complex_from_polar(const Tensor& magnitude, const Tensor& phase) {
  return make_complex(magnitude * cos(phase), magnitude * sin(phase));
}

ComplexTensor complex_exp(const ComplexTensor& a) { return complex_from_polar(exp(a.real), a.imag); }

ComplexTensor complex_sum(const ComplexTensor& a, const std::vector<std::int64_t>& axes, bool keepdims) {
  return {sum(a.real, axes, keepdims), sum(a.imag, axes, keepdims)};
}

ComplexTensor complex_slice_axis(const ComplexTensor& a, std::int64_t axis, std::int64_t start, std::int64_t stop,
                                 std::int64_t step) {
  return {slice_axis(a.real, axis, start, stop, step), slice_axis(a.imag, axis, start, stop, step)};
}

ComplexTensor complex_reshape(const ComplexTensor& a, const Shape& shape) {
  return {reshape(a.real, shape), reshape(a.imag, shape)};
}

ComplexTensor complex_swapaxes(const ComplexTensor& a, std::int64_t axis0, std::int64_t axis1) {
  return {swapaxes(a.real, axis0, axis1), swapaxes(a.imag, axis0, axis1)};
}

ComplexTensor complex_cast(const ComplexTensor& a, DType dtype) { return {cast(a.real, dtype), cast(a.imag, dtype)}; }

// ---- primitives --------------------------------------------------------------------------------

ComplexTensor dft(const ComplexTensor& x_in, bool inverse) {
  const ComplexTensor x = x_in.imag.defined() ? x_in : make_complex(x_in.real);
  check_complex(x, "dft");
  const DType dt   = x.real.dtype();
  const I64   n    = x.real.size(-1);
  const I64   rows = n == 0 ? 0 : x.real.numel() / n;
  Tensor      ore = empty(x.real.shape(), dt), oim = empty(x.real.shape(), dt);
  {
    NoGradGuard  guard;
    const Tensor rk = nograd(x.real).contiguous(), ik = nograd(x.imag).contiguous();
    dispatch_float(dt, "fft", [&](auto tag) {
      using T = typename decltype(tag)::type;
      check(datamunge_nn_dft_rows(
          static_cast<datamunge_nn_DType>(dt), rk.data_ptr<T>(), ik.data_ptr<T>(),
          ore.data_ptr<T>(), oim.data_ptr<T>(), rows, n, inverse));
    });
  }
  record(inverse ? "IDFT" : "DFT", {x.real, x.imag}, {ore, oim}, [inverse](const Grads& gr, const Grads&) {
    const ComplexTensor g = dft({gr[0], gr[1]}, !inverse);
    return Grads{g.real, g.imag};
  });
  return {ore, oim};
}

ComplexTensor rdft(const Tensor& x_in) {
  const Tensor x = as_float(x_in);
  if (x.dim() < 1) throw std::invalid_argument("rfft: needs rank >= 1");
  const DType dt   = x.dtype();
  const I64   n    = x.size(-1);
  if (n < 1) throw std::invalid_argument("rfft: length must be >= 1");
  const I64   m    = n / 2 + 1;
  const I64   rows = x.numel() / n;
  Shape       shape = x.shape();
  shape.back()      = m;
  Tensor ore = empty(shape, dt), oim = empty(shape, dt);
  {
    NoGradGuard  guard;
    const Tensor xk = nograd(x).contiguous();
    dispatch_float(dt, "rfft", [&](auto tag) {
      using T = typename decltype(tag)::type;
      check(datamunge_nn_rdft_rows(
          static_cast<datamunge_nn_DType>(dt), xk.data_ptr<T>(), ore.data_ptr<T>(), oim.data_ptr<T>(), rows, n));
    });
  }
  record("RDFT", {x}, {ore, oim}, [n](const Grads& gr, const Grads&) {
    return Grads{rdft_adjoint({gr[0], gr[1]}, n)};
  });
  return {ore, oim};
}

Tensor rdft_adjoint(const ComplexTensor& x_in, std::int64_t n) {
  const ComplexTensor x = x_in.imag.defined() ? x_in : make_complex(x_in.real);
  check_complex(x, "rdft_adjoint");
  if (n < 1) throw std::invalid_argument("rdft_adjoint: length must be >= 1");
  const I64 m = n / 2 + 1;
  if (x.real.size(-1) != m)
    throw std::invalid_argument("rdft_adjoint: expected " + std::to_string(m) + " bins for length " +
                                std::to_string(n) + ", got " + std::to_string(x.real.size(-1)));
  const DType dt    = x.real.dtype();
  const I64   rows  = x.real.numel() / m;
  Shape       shape = x.real.shape();
  shape.back()      = n;
  Tensor y          = empty(shape, dt);
  {
    NoGradGuard  guard;
    const Tensor rk = nograd(x.real).contiguous(), ik = nograd(x.imag).contiguous();
    dispatch_float(dt, "irfft", [&](auto tag) {
      using T = typename decltype(tag)::type;
      check(datamunge_nn_rdft_adjoint_rows(
          static_cast<datamunge_nn_DType>(dt), rk.data_ptr<T>(), ik.data_ptr<T>(), y.data_ptr<T>(), rows, n));
    });
  }
  record("RDFTAdjoint", {x.real, x.imag}, {y}, [](const Grads& gr, const Grads&) {
    const ComplexTensor g = rdft(gr[0]);
    return Grads{g.real, g.imag};
  });
  return y;
}

// ---- transforms --------------------------------------------------------------------------------

ComplexTensor fft(const ComplexTensor& x) { return dft(x, false); }

ComplexTensor ifft(const ComplexTensor& x) {
  const ComplexTensor y = dft(x, true);
  const I64           n = y.size(-1);
  return n == 0 ? y : complex_scale(y, 1.0 / double(n));
}

ComplexTensor fft2d(const ComplexTensor& x) {
  if (x.dim() < 2) throw std::invalid_argument("fft2d: needs rank >= 2");
  return complex_swapaxes(fft(complex_swapaxes(fft(x), -1, -2)), -1, -2);
}

ComplexTensor ifft2d(const ComplexTensor& x) {
  if (x.dim() < 2) throw std::invalid_argument("ifft2d: needs rank >= 2");
  return complex_swapaxes(ifft(complex_swapaxes(ifft(x), -1, -2)), -1, -2);
}

ComplexTensor rfft(const Tensor& x, std::int64_t fft_length) {
  if (x.dim() < 1) throw std::invalid_argument("rfft: needs rank >= 1");
  const I64 n = fft_length < 0 ? x.size(-1) : fft_length;
  if (n < 1) throw std::invalid_argument("rfft: fft_length must be >= 1");
  return rdft(fit_axis(as_float(x), -1, n));
}

Tensor irfft(const ComplexTensor& x_in, std::int64_t fft_length) {
  const ComplexTensor x = x_in.imag.defined() ? x_in : make_complex(x_in.real);
  check_complex(x, "irfft");
  const I64 bins = x.size(-1);
  if (fft_length < 0 && bins - 1 > std::numeric_limits<I64>::max() / 2)
    throw std::overflow_error("irfft: inferred length overflow");
  const I64 n    = fft_length < 0 ? 2 * (bins - 1) : fft_length;
  if (n < 1) throw std::invalid_argument("irfft: fft_length must be >= 1");
  const I64 m = n / 2 + 1;
  // irfft(X) = rdft_adjoint(w * X) with w = 1/n at DC and Nyquist, 2/n elsewhere.
  std::vector<double> w(static_cast<std::size_t>(m));
  check(datamunge_nn_irfft_weights(n, w.data()));
  const Tensor weights = from_vector(w).to(x.dtype());
  return rdft_adjoint(complex_scale(fit_axis(x, -1, m), weights), n);
}

ComplexTensor rfft2d(const Tensor& x, std::array<std::int64_t, 2> fft_length) {
  if (x.dim() < 2) throw std::invalid_argument("rfft2d: needs rank >= 2");
  const I64 rows = fft_length[0] < 0 ? x.size(-2) : fft_length[0];
  if (rows < 1) throw std::invalid_argument("rfft2d: fft_length must be >= 1");
  const ComplexTensor inner = rfft(fit_axis(as_float(x), -2, rows), fft_length[1]);
  return complex_swapaxes(fft(complex_swapaxes(inner, -1, -2)), -1, -2);
}

Tensor irfft2d(const ComplexTensor& x, std::array<std::int64_t, 2> fft_length) {
  if (x.dim() < 2) throw std::invalid_argument("irfft2d: needs rank >= 2");
  const I64 rows = fft_length[0] < 0 ? x.size(-2) : fft_length[0];
  if (rows < 1) throw std::invalid_argument("irfft2d: fft_length must be >= 1");
  const ComplexTensor cols = complex_swapaxes(ifft(complex_swapaxes(fit_axis(x, -2, rows), -1, -2)), -1, -2);
  return irfft(cols, fft_length[1]);
}

Tensor fftshift(const Tensor& x) {
  if (x.dim() < 1) throw std::invalid_argument("fftshift: needs rank >= 1");
  const I64 n = x.size(-1), s = n / 2;
  if (s == 0) return x;
  return concat({slice_axis(x, -1, n - s, n), slice_axis(x, -1, 0, n - s)}, -1);
}

Tensor fftfreq(std::int64_t n, double d, DType dtype) {
  if (n < 1 || d == 0) throw std::invalid_argument("fftfreq: need n >= 1 and d != 0");
  std::vector<double> f(static_cast<std::size_t>(n));
  check(datamunge_nn_fft_frequencies(n, d, false, f.data()));
  return from_vector(f).to(dtype);
}

Tensor rfftfreq(std::int64_t n, double d, DType dtype) {
  if (n < 1 || d == 0) throw std::invalid_argument("rfftfreq: need n >= 1 and d != 0");
  std::vector<double> f(static_cast<std::size_t>(n / 2 + 1));
  check(datamunge_nn_fft_frequencies(n, d, true, f.data()));
  return from_vector(f).to(dtype);
}

// ---- convolution -------------------------------------------------------------------------------

std::int64_t next_power_of_two(std::int64_t n) {
  I64 p;
  check(datamunge_nn_next_power_of_two(n, &p));
  return p;
}

Tensor fft_convolve(const Tensor& a, const Tensor& b) {
  if (a.dim() < 1 || b.dim() < 1) throw std::invalid_argument("fft_convolve: needs rank >= 1 inputs");
  const I64 la = a.size(-1), lb = b.size(-1);
  if (la < 1 || lb < 1) throw std::invalid_argument("fft_convolve: empty input");
  const I64 out = convolution_extent(la, lb), n = next_power_of_two(out);
  const Tensor y = irfft(complex_mul(rfft(a, n), rfft(b, n)), n);
  return slice_axis(y, -1, 0, out);
}

Tensor fft_causal_conv(const Tensor& u, const Tensor& kernel) {
  if (u.dim() < 1 || kernel.dim() < 1) throw std::invalid_argument("fft_causal_conv: needs rank >= 1 inputs");
  const I64 l = u.size(-1);
  if (l < 1 || kernel.size(-1) < 1) throw std::invalid_argument("fft_causal_conv: empty input");
  const Tensor k  = kernel.size(-1) > l ? slice_axis(kernel, -1, 0, l) : kernel;
  const I64    n  = next_power_of_two(convolution_extent(l, k.size(-1)));
  const Tensor y  = irfft(complex_mul(rfft(u, n), rfft(k, n)), n);
  return slice_axis(y, -1, 0, l);
}

Tensor fft_circular_convolve(const Tensor& a, const Tensor& b) {
  if (a.dim() < 1 || b.dim() < 1 || a.size(-1) != b.size(-1))
    throw std::invalid_argument("fft_circular_convolve: inputs need the same last-axis length");
  const I64 n = a.size(-1);
  return irfft(complex_mul(rfft(a), rfft(b)), n);
}

}  // namespace datamunge::nn
