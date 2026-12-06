/// @file gradcheck.cpp
/// @brief Tensor, cotangent, and diagnostic adapters for native derivative checks.
#include "datamunge/nn/gradcheck.hpp"

#include <optional>
#include <span>
#include <sstream>
#include <utility>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/autograd.hpp"
#include "datamunge/nn/ops.hpp"
#include "datamunge/nn/random.hpp"

namespace datamunge::nn {

/// @brief Helpers private to the tensor adapter.
namespace {

/// @brief Copy each defined tensor to a fresh leaf with its original gradient flag.
std::vector<Tensor> fresh_leaves(const std::vector<Tensor>& inputs) {
  std::vector<Tensor> out;
  out.reserve(inputs.size());
  for (const auto& t : inputs) {
    if (!t.defined()) {
      out.push_back(t);
      continue;
    }
    auto leaf = t.detach().clone();
    if (t.requires_grad())
      leaf.requires_grad_(true);
    out.push_back(std::move(leaf));
  }
  return out;
}

/// @brief Copy logical tensor values to flat double storage.
std::vector<double> flat(const Tensor& t) {
  return cast(t.detach(), DType::Float64).to_vector<double>();
}

/// @brief One evaluation of concatenated first-order derivatives against a fixed cotangent.
struct Projection {
  const TensorFunction&        f;      ///< Function copied when establishing the projected map.
  const std::vector<Tensor>&   inputs; ///< Current input tensors, including a numeric perturbation.
  const Tensor&                cotangent; ///< Fixed seed in the original output's shape and dtype.
  std::span<const std::size_t> indices;   ///< Selected input indices in caller order.
  Tensor                       output;    ///< Original function output.
  std::vector<Tensor>          wrt;       ///< Selected tensors from inputs.
  std::vector<Tensor>          gradients; ///< Gradients of the fixed projection.
  std::vector<Tensor>          parts;     ///< Flattened gradients to concatenate.
  Tensor                       result;    ///< Concatenated projection result.

  /// @brief Evaluate the original function, retaining each requested input handle.
  bool evaluate() {
    output = f(inputs);
    wrt.reserve(indices.size());
    parts.reserve(indices.size());
    for (const auto index : indices)
      wrt.push_back(inputs[index]);
    return output.requires_grad();
  }

  /// @brief Build native primitives for one projected-function evaluation.
  datamunge_nn_GradcheckProjection backend() {
    return {
        .user = this,
        .output =
            [](void* user, bool* tracked) {
              return base::guard([&] { *tracked = static_cast<Projection*>(user)->evaluate(); });
            },
        .differentiate =
            [](void* user) {
              return base::guard([&] {
                auto&             p = *static_cast<Projection*>(user);
                const GradOptions options{.create_graph = true, .allow_unused = true};
                p.gradients = grad({p.output}, p.wrt, {p.cotangent}, options);
              });
            },
        .defined =
            [](void* user, std::size_t index) {
              return static_cast<const Projection*>(user)->gradients[index].defined();
            },
        .append =
            [](void* user, std::size_t index, datamunge_nn_GradcheckPart kind) {
              return base::guard([&] {
                auto&       p = *static_cast<Projection*>(user);
                const auto& w = p.wrt[index];
                switch (kind) {
                  case DATAMUNGE_NN_GRADCHECK_ZERO:
                    p.parts.push_back(zeros({w.numel()}, w.dtype()));
                    break;
                  case DATAMUNGE_NN_GRADCHECK_MISSING:
                    p.parts.push_back(reshape(zeros_like(w), {-1}));
                    break;
                  case DATAMUNGE_NN_GRADCHECK_GRADIENT:
                    p.parts.push_back(reshape(p.gradients[index], {-1}));
                    break;
                }
              });
            },
        .join =
            [](void* user) {
              return base::guard([&] {
                auto& p  = *static_cast<Projection*>(user);
                p.result = concat(p.parts, 0);
              });
            }};
  }
};

/// @brief Workspace borrowed by the C check and one Jacobian at a time.
struct Check {
  const TensorFunction&      f;           ///< Original function.
  const std::vector<Tensor>& inputs;      ///< Original caller input handles.
  TensorFunction             projected{}; ///< Copy of f for repeated first-derivative evaluations.
  Tensor                     cotangent{}; ///< Fixed seed for second-order checks.
  std::span<const std::size_t>   indices{}; ///< Selected original inputs, owned by the C scheduler.
  std::optional<EnableGradGuard> recording{}; ///< The active Jacobian's recording scope.
  std::vector<Tensor>            leaves{};    ///< Fresh leaves for the active problem.
  std::vector<double>            values{};    ///< Numeric input workspace, displaced by C.
  std::vector<double> sample{}; ///< Storage for current borrowed flat output or gradient.
  std::size_t         index{};  ///< Selected input for the current Jacobian.
  Tensor              output{}; ///< Analytical output retained for its backward calls.

  /// @brief Evaluate either the original user function or its fixed first-order map.
  Tensor evaluate(const std::vector<Tensor>& ins) const {
    if (!projected)
      return f(ins);
    Projection state{projected, ins, cotangent, indices, {}, {}, {}, {}, {}};
    const auto p = state.backend();
    base::check(datamunge_nn_gradcheck_project(&p, indices.size()));
    return std::move(state.result);
  }

  /// @brief Enable recording and prepare the initial point of one Jacobian.
  datamunge_nn_GradcheckProblem begin(datamunge_nn_JacobianKind kind, std::size_t selected) {
    recording.emplace();
    leaves  = fresh_leaves(inputs);
    index   = selected;
    auto& x = leaves.at(index);
    if (kind == DATAMUNGE_NN_JACOBIAN_NUMERICAL) {
      values          = x.to_vector<double>();
      const auto rows = flat(evaluate(leaves)).size();
      return {.rows = rows, .cols = values.size(), .input = values.data(), .tracked = false};
    }
    if (!x.requires_grad())
      x.requires_grad_(true);
    output = evaluate(leaves);
    return {
        .rows    = std::size_t(output.numel()),
        .cols    = std::size_t(x.numel()),
        .input   = nullptr,
        .tracked = output.requires_grad()};
  }

  /// @brief Evaluate a numeric displacement using the existing tensor constructor and dtype cast.
  datamunge_nn_GradcheckValues numeric_sample() {
    const auto& x         = leaves[index];
    auto        ins       = leaves;
    auto        perturbed = cast(
        from_vector(values, x.shape().empty() ? Shape{1} : x.shape()).reshape(x.shape()),
        x.dtype());
    if (x.requires_grad())
      perturbed.requires_grad_(true);
    ins[index] = std::move(perturbed);
    sample     = flat(evaluate(ins));
    return {sample.data(), sample.size()};
  }

  /// @brief Seed one coordinate and extract the flattened derivative for the requested input.
  datamunge_nn_GradcheckValues gradient_row(std::size_t row) {
    auto onehot = one_hot(
                      scalar(static_cast<double>(row), DType::Int64),
                      output.numel(),
                      1.0,
                      0.0,
                      output.dtype())
                      .reshape(output.shape());
    const GradOptions opts{.retain_graph = true, .allow_unused = true};
    const auto        g = grad({output}, {leaves[index]}, {onehot}, opts);
    if (!g[0].defined())
      return {};
    sample = flat(g[0]);
    return {sample.data(), sample.size()};
  }

  /// @brief Supply callback entry points for the native Jacobian scheduler.
  datamunge_nn_GradcheckBackend backend() {
    return {
        .user = this,
        .tracked =
            [](void* user, std::size_t input, bool* out) {
              return base::guard([&] {
                const auto& t = static_cast<const Check*>(user)->inputs[input];
                *out          = t.defined() && t.requires_grad();
              });
            },
        .begin =
            [](void*                          user,
               datamunge_nn_JacobianKind      kind,
               std::size_t                    input,
               datamunge_nn_GradcheckProblem* out) {
              return base::guard([&] { *out = static_cast<Check*>(user)->begin(kind, input); });
            },
        .sample =
            [](void* user, datamunge_nn_GradcheckValues* out) {
              return base::guard([&] { *out = static_cast<Check*>(user)->numeric_sample(); });
            },
        .row =
            [](void* user, std::size_t row, datamunge_nn_GradcheckValues* out) {
              return base::guard([&] { *out = static_cast<Check*>(user)->gradient_row(row); });
            },
        .end =
            [](void* user) {
              auto& c  = *static_cast<Check*>(user);
              c.output = {};
              c.leaves.clear();
              c.recording.reset();
            }};
  }

  /// @brief Prepare the deterministic second-order projection without recording the probe.
  void probe(std::uint64_t seed) {
    const Tensor detached = [&] {
      NoGradGuard guard;
      return f(fresh_leaves(inputs)).detach();
    }();
    Generator gen(seed);
    cotangent = cast(normal(detached.shape(), 0.0, 1.0, gen, DType::Float64), detached.dtype());
  }
};

/// @brief Copy the public C++ comparison tolerances into their native representation.
datamunge_nn_GradcheckOptions native(const GradcheckOptions& options) {
  return {options.eps, options.atol, options.rtol};
}

/// @brief Format the first discrepancy with the existing C++ stream locale and precision.
GradcheckResult format(datamunge_nn_GradcheckResult result) {
  GradcheckResult out{result.ok, result.max_abs_error, {}};
  if (!out.ok) {
    std::ostringstream os;
    os << "input " << result.input << ", jacobian entry " << result.entry << ": analytic "
       << result.analytical << " vs numeric " << result.numerical;
    out.message = os.str();
  }
  return out;
}

/// @brief Compute a Jacobian directly into the C++ tensor's packed storage.
Tensor jacobian(
    const TensorFunction&      f,
    const std::vector<Tensor>& inputs,
    std::size_t                input,
    datamunge_nn_JacobianKind  kind,
    double                     eps) {
  Check      state{f, inputs};
  const auto backend = state.backend();
  const auto reserve = [](void* user, std::size_t rows, std::size_t cols, double** out) {
    return base::guard([&] {
      auto& t = *static_cast<Tensor*>(user);
      t       = empty({std::int64_t(rows), std::int64_t(cols)}, DType::Float64);
      *out    = t.data_ptr<double>();
    });
  };
  Tensor out;
  base::check(datamunge_nn_gradcheck_jacobian(&backend, kind, input, eps, reserve, &out));
  return out;
}

} // namespace

Tensor numerical_jacobian(
    const TensorFunction&      f,
    const std::vector<Tensor>& inputs,
    std::size_t                input,
    double                     eps) {
  return jacobian(f, inputs, input, DATAMUNGE_NN_JACOBIAN_NUMERICAL, eps);
}

Tensor
analytical_jacobian(const TensorFunction& f, const std::vector<Tensor>& inputs, std::size_t input) {
  return jacobian(f, inputs, input, DATAMUNGE_NN_JACOBIAN_ANALYTICAL, 0);
}

GradcheckResult gradcheck(
    const TensorFunction&      f,
    const std::vector<Tensor>& inputs,
    const GradcheckOptions&    options) {
  Check                        state{f, inputs};
  const auto                   backend = state.backend();
  datamunge_nn_GradcheckResult result;
  base::check(datamunge_nn_gradcheck(&backend, inputs.size(), native(options), &result));
  return format(result);
}

GradcheckResult gradgradcheck(
    const TensorFunction&      f,
    const std::vector<Tensor>& inputs,
    const GradcheckOptions&    options) {
  Check                                   state{f, inputs};
  const auto                              jacobians = state.backend();
  const datamunge_nn_GradgradcheckBackend backend   = {
        .jacobians = &jacobians,
        .probe =
          [](void* user, std::uint64_t seed) {
            return base::guard([&] { static_cast<Check*>(user)->probe(seed); });
          },
        .select =
          [](void* user, const std::size_t* indices, std::size_t count) {
            return base::guard([&] {
              auto& c     = *static_cast<Check*>(user);
              c.projected = c.f;
              c.indices   = {indices, count};
            });
          },
        .clear =
          [](void* user) {
            auto& c     = *static_cast<Check*>(user);
            c.projected = {};
            c.cotangent = {};
            c.indices   = {};
          }};
  datamunge_nn_GradcheckResult result;
  base::check(datamunge_nn_gradgradcheck(&backend, inputs.size(), native(options), &result));
  return format(result);
}

} // namespace datamunge::nn
