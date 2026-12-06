/// @file positional_variants.cpp
/// @brief Tensor adapters to native rotary, sinusoidal and Fourier encodings.

#include "datamunge/nn/positional_variants.hpp"

#include <array>
#include <stdexcept>
#include <utility>

#include "positional_variants_impl.h"

namespace datamunge::nn {

/// @brief Tensor storage and recorded primitive callbacks for native positional formulas.
namespace {

/// @brief Borrow dimensions for one synchronous native positional call.
datamunge_nn_ShapeSpan positional_shape(const Tensor& input) {
  const Shape& shape = input.shape();
  return {shape.data(), shape.size()};
}

/// @brief Tensor operands and temporaries in the native positional formula's order.
struct PositionalWorkspace {
  std::array<Tensor, POS_SLOTS> slots{}; ///< Operands, results and intermediate tensors.

  /// @brief Evaluate one operation through the existing Tensor API.
  static Tensor evaluate(PositionalOp op, const Tensor& a, const Tensor& b, double scalar) {
    switch (op) {
      case POS_MUL:
        return mul(a, b);
      case POS_PLUS:
        return add(a, b);
      case POS_MINUS:
        return sub(a, b);
      case POS_STACK:
        return stack({a, b}, -1);
      case POS_MATMUL: {
        const auto dtype = to_floating(a.dtype());
        return matmul(cast(a, dtype), cast(b, dtype));
      }
      case POS_SCALE:
        return mul(a, scalar);
      case POS_SIN:
        return sin(a);
      case POS_COS:
        return cos(a);
      case POS_CONCAT:
        return concat({a, b}, 1);
      case POS_COPY:
        break;
    }
    throw std::logic_error("positional encoding: unexpected Tensor primitive");
  }

  /// @brief Evaluate the selected primitive without propagating exceptions through C.
  static datamunge_status apply(
      void*        user,
      std::size_t  dest,
      PositionalOp op,
      std::size_t  a,
      std::size_t  b,
      double       scalar) {
    return base::guard([&] {
      auto& workspace       = *static_cast<PositionalWorkspace*>(user);
      workspace.slots[dest] = evaluate(op, workspace.slots[a], workspace.slots[b], scalar);
    });
  }
};

/// @brief Original coordinates and collected Tensor outputs of a native Fourier visit.
struct FourierWorkspace {
  const Tensor&       input;      ///< Input coordinates, borrowed for the duration of the visit.
  Tensor              floating{}; ///< Single conversion of the coordinates to a floating dtype.
  Tensor              angle{};    ///< Current octave's angles.
  std::vector<Tensor> parts{};    ///< Output feature blocks in octave order.

  /// @brief Record a scale or append a block selected by the native Fourier schedule.
  static datamunge_status append(void* user, PositionalOp op, double scale) {
    return base::guard([&] {
      auto& work = *static_cast<FourierWorkspace*>(user);
      if (!work.floating.defined())
        work.floating = cast(work.input, to_floating(work.input.dtype()));
      if (op == POS_COPY)
        work.parts.push_back(work.floating);
      else if (op == POS_SCALE)
        work.angle = mul(work.floating, scale);
      else
        work.parts.push_back(PositionalWorkspace::evaluate(op, work.angle, {}, 0));
    });
  }
};

} // namespace

std::vector<double>
rope_inverse_frequencies(std::int64_t d, double base, RopeScaling scaling, double factor) {
  static_assert(static_cast<int>(RopeScaling::None) == DATAMUNGE_NN_ROPE_NONE);
  static_assert(
      static_cast<int>(RopeScaling::PositionInterpolation) ==
      DATAMUNGE_NN_ROPE_POSITION_INTERPOLATION);
  static_assert(static_cast<int>(RopeScaling::Ntk) == DATAMUNGE_NN_ROPE_NTK);
  datamunge_nn_RopePlan plan{};
  base::check(datamunge_nn_rope_plan_inline(d, base, static_cast<int>(scaling), factor, &plan));
  std::vector<double> out(static_cast<std::size_t>(plan.count));
  datamunge_nn_rope_frequencies_inline(&plan, out.data());
  return out;
}

Tensor apply_rotary_at(
    const Tensor&              x,
    const std::vector<double>& positions,
    const std::vector<double>& inv_freq) {
  datamunge_nn_RotaryPlan plan{};
  base::check(
      datamunge_nn_rotary_at_plan(positional_shape(x), positions.size(), inv_freq.size(), &plan));
  const Shape table_shape{plan.rows, plan.pairs};
  Tensor cosine = empty(table_shape, DType::Float64), sine = empty(table_shape, DType::Float64);
  base::check(datamunge_nn_rotary_at_tables(
      &plan,
      positions.data(),
      inv_freq.data(),
      cosine.data_ptr<double>(),
      sine.data_ptr<double>()));
  const auto   dtype = to_floating(x.dtype());
  const Tensor c = cast(cosine, dtype), s = cast(sine, dtype);
  Shape        pairs = x.shape();
  pairs.back()       = plan.pairs;
  pairs.push_back(2);
  const Tensor        xp   = reshape(cast(x, dtype), pairs);
  const auto          axis = xp.dim() - 1;
  PositionalWorkspace workspace{{select(xp, axis, 0), select(xp, axis, 1), c, s}};
  base::check(datamunge_nn_rotary_formula(PositionalWorkspace::apply, &workspace));
  return reshape(workspace.slots[POS_RESULT], x.shape());
}

Tensor sinusoidal_encoding_2d(
    std::int64_t height,
    std::int64_t width,
    std::int64_t d,
    double       base,
    DType        dtype) {
  std::int64_t rows = 0;
  base::check(datamunge_nn_sinusoidal_grid_rows(height, width, d, base, &rows));
  Tensor table = empty({rows, d}, DType::Float64);
  base::check(datamunge_nn_sinusoidal_grid(height, width, d, base, table.data_ptr<double>()));
  // Preserve the final addition of zero after the dtype conversion, including signed zeros.
  return add(cast(table, dtype), zeros({}, dtype));
}

Tensor fourier_features(const Tensor& x, std::int64_t num_frequencies, bool include_input) {
  base::check(datamunge_nn_fourier_check_octaves(num_frequencies));
  FourierWorkspace workspace{x};
  base::check(datamunge_nn_fourier_visit(
      positional_shape(x), num_frequencies, include_input, FourierWorkspace::append, &workspace));
  return concat(workspace.parts, -1);
}

Tensor gaussian_fourier_features(const Tensor& x, const Tensor& B) {
  const auto          input = positional_shape(x);
  const auto          basis = input.rank == 2 ? positional_shape(B) : datamunge_nn_ShapeSpan{};
  PositionalWorkspace workspace{{x, B}};
  base::check(
      datamunge_nn_gaussian_fourier_formula(input, basis, PositionalWorkspace::apply, &workspace));
  return std::move(workspace.slots[POS_RESULT]);
}

} // namespace datamunge::nn
