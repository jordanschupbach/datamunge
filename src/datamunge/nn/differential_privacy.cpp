/// @file differential_privacy.cpp
/// @brief Tensor and status adapters for the native differential privacy kernels.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/differential_privacy.hpp>
#include <datamunge/nn/ops.hpp>

namespace datamunge::nn {
/// @brief Tensor adapters for packed host kernels and existing device dispatch.
namespace {

/// @brief Borrow the first logical byte, including the offset of a packed slice.
const std::uint8_t* host_values(const Tensor& packed) {
  const auto* bytes = packed.impl()->storage->bytes.host_data();
  return packed.offset() ? bytes + std::size_t(packed.offset()) * dtype_size(packed.dtype())
                         : bytes;
}

/// @brief Preserve device dispatch and diagnostics through the original tensor operations.
Tensor device_norms(
    const Tensor&                         x,
    const Tensor&                         dy,
    const datamunge_nn_DenseGradNormPlan& plan,
    bool                                  bias) {
  const Tensor X = reshape(x, {plan.batch, plan.positions, plan.inputs});
  const Tensor D = reshape(dy, {plan.batch, plan.positions, plan.outputs});
  Tensor       sq;
  switch (plan.route) {
    case DATAMUNGE_NN_DENSE_GRAD_OUTER:
      sq = sum(square(X), {1, 2}) * sum(square(D), {1, 2});
      break;
    case DATAMUNGE_NN_DENSE_GRAD_GRAM:
      sq = sum(matmul(X, X, false, true) * matmul(D, D, false, true), {1, 2});
      break;
    case DATAMUNGE_NN_DENSE_GRAD_DIRECT:
      sq = sum(square(matmul(X, D, true, false)), {1, 2});
      break;
  }
  if (bias)
    sq = sq + sum(square(sum(D, {1})), {1});
  return sqrt(sq);
}
} // namespace

Tensor dense_per_example_grad_norms(const Tensor& x, const Tensor& dy, bool bias) {
  const auto&                    xs = x.shape();
  const auto*                    ds = xs.size() < 2 ? nullptr : &dy.shape();
  datamunge_nn_DenseGradNormPlan plan;
  base::check(datamunge_nn_dense_grad_norm_plan(
      xs.data(), xs.size(), ds ? ds->data() : nullptr, ds ? ds->size() : 0, &plan));
  const Tensor X = cast(x.detach(), DType::Float64);
  const Tensor D = cast(dy.detach(), DType::Float64);
  if (X.device().backend != compute::Backend::CPU || D.device().backend != compute::Backend::CPU)
    return device_norms(X, D, plan, bias);
  const Tensor px = X.contiguous(), pd = D.contiguous();
  Tensor       out = empty({plan.batch}, DType::Float64);
  base::check(datamunge_nn_dense_per_example_grad_norms(
      &plan,
      reinterpret_cast<const double*>(host_values(px)),
      reinterpret_cast<const double*>(host_values(pd)),
      bias,
      out.data_ptr<double>()));
  return out;
}

Tensor clip_factors(const Tensor& norms, double max_norm) {
  const auto status = datamunge_nn_clip_norm_validate(max_norm);
  if (status != DATAMUNGE_OK)
    base::check(status);
  if (norms.device().backend != compute::Backend::CPU)
    return max_norm / maximum(norms.detach(), full_like(norms.detach(), max_norm));
  const Tensor packed = norms.detach().contiguous();
  Tensor       out    = empty(norms.shape(), to_floating(norms.dtype()));
  base::check(datamunge_nn_clip_factors(
      host_values(packed),
      packed.numel(),
      int(packed.dtype()),
      max_norm,
      out.impl()->storage->bytes.host_data()));
  return out;
}

double rdp_subsampled_gaussian(double q, double noise_multiplier, std::int64_t order) {
  double out;
  base::check(datamunge_nn_rdp_subsampled_gaussian(q, noise_multiplier, order, &out));
  return out;
}

DpEpsilon dp_sgd_epsilon(
    double       q,
    double       noise_multiplier,
    std::int64_t steps,
    double       delta,
    std::int64_t max_order) {
  datamunge_nn_DpEpsilon out;
  base::check(datamunge_nn_dp_sgd_epsilon(q, noise_multiplier, steps, delta, max_order, &out));
  return {out.epsilon, out.order};
}

} // namespace datamunge::nn
