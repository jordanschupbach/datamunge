/// @file survival_losses.cpp
/// @brief Record the native survival objective formulas with Tensor operators.

#include "datamunge/nn/survival_losses.hpp"

#include <datamunge/nn/survival_losses.h>

#include <array>
#include <datamunge/base/bridge.hpp>

namespace datamunge::nn {

/// @brief Private Tensor adapter for the survival loss formulas.
namespace {

/// @brief Hold synchronous graph operands and the two ordered lists of masks.
struct SurvivalWorkspace {
  std::array<Tensor, DATAMUNGE_NN_SURVIVAL_SLOTS> slots; ///< Borrowed inputs and owned temporaries.
  std::vector<Tensor> likelihood; ///< Per-cause likelihood columns and the tail column.
  std::vector<Tensor> prefix;     ///< Per-cause ranking prefixes and the tail column.

  /// @brief Borrow the workspace and its synchronous callbacks.
  datamunge_nn_SurvivalBackend backend() { return {this, layout, apply, all_true}; }

  /// @brief Borrow defined shape and dtype or indicate that an input is undefined.
  static datamunge_status layout(void* user, std::size_t slot, datamunge_nn_FormulaLayout* out) {
    return base::guard([&] {
      const auto& input = static_cast<SurvivalWorkspace*>(user)->slots[slot];
      *out              = {{nullptr, 0}, -1};
      if (input.defined())
        *out = {{input.shape().data(), input.shape().size()}, static_cast<int>(input.dtype())};
    });
  }

  /// @brief Evaluate the all-true predicate that validates cause labels.
  static datamunge_status all_true(void* user, std::size_t slot, bool* result) {
    return base::guard(
        [&] { *result = all(static_cast<SurvivalWorkspace*>(user)->slots[slot]).item<bool>(); });
  }

  /// @brief Evaluate one primitive and preserve the underlying graph and exception type.
  static datamunge_status apply(void* user, const datamunge_nn_SurvivalStep* step) {
    return base::guard([&] { static_cast<SurvivalWorkspace*>(user)->execute(*step); });
  }

  /// @brief Dispatch primitive operations to the original Tensor API.
  void execute(const datamunge_nn_SurvivalStep& step) {
    auto&       out = slots[step.dest];
    const auto& a   = slots[step.a];
    const auto& b   = slots[step.b];
    const auto& c   = slots[step.c];
    switch (step.op) {
      case DATAMUNGE_NN_SURVIVAL_EXPAND:
        out = expand_dims(a, step.integer);
        break;
      case DATAMUNGE_NN_SURVIVAL_GE:
        out = greater_equal(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_GT:
        out = greater(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_LE:
        out = less_equal(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_EQUAL:
        out = equal(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_GE_NUMBER:
        out = greater_equal(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_LE_NUMBER:
        out = less_equal(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_GT_NUMBER:
        out = greater(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_EQUAL_NUMBER:
        out = equal(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_AND:
        out = logical_and(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_BROADCAST:
        out = broadcast_to(a, {step.integer, step.integer});
        break;
      case DATAMUNGE_NN_SURVIVAL_WHERE:
        out = where(a, b, c);
        break;
      case DATAMUNGE_NN_SURVIVAL_WHERE_NUMBER:
        out = where(a, b, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_CAST_LIKE:
        out = a.to(b.dtype());
        break;
      case DATAMUNGE_NN_SURVIVAL_CAST_INT64:
        out = a.to(DType::Int64);
        break;
      case DATAMUNGE_NN_SURVIVAL_SUM:
        out = sum(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS:
        out = sum(a, {1});
        break;
      case DATAMUNGE_NN_SURVIVAL_SUM_COLUMNS_KEEP:
        out = sum(a, {1}, true);
        break;
      case DATAMUNGE_NN_SURVIVAL_LOGSUMEXP:
        out = logsumexp(a, {1});
        break;
      case DATAMUNGE_NN_SURVIVAL_SUBTRACT:
        out = sub(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_MULTIPLY:
        out = mul(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_DIVIDE:
        out = div(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_DIVIDE_NUMBER:
        out = div(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_MAXIMUM:
        out = maximum(a, b);
        break;
      case DATAMUNGE_NN_SURVIVAL_ONES_LIKE:
        out = ones_like(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_ZEROS_LIKE:
        out = zeros_like(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_FULL_LIKE:
        out = full_like(a, step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_CLIP:
        out = clip(a, 0., step.number);
        break;
      case DATAMUNGE_NN_SURVIVAL_ARANGE:
        out = arange(0., static_cast<double>(step.integer), 1., DType::Int64);
        break;
      case DATAMUNGE_NN_SURVIVAL_APPEND_LIKELIHOOD:
        likelihood.push_back(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_APPEND_PREFIX:
        prefix.push_back(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_JOIN_LIKELIHOOD:
        out = concat(likelihood, 1);
        break;
      case DATAMUNGE_NN_SURVIVAL_JOIN_PREFIX:
        out = concat(prefix, 1);
        break;
      case DATAMUNGE_NN_SURVIVAL_LOG:
        out = log(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_EXP:
        out = exp(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_MEAN:
        out = mean(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_NEGATE:
        out = neg(a);
        break;
      case DATAMUNGE_NN_SURVIVAL_MATMUL_NT:
        out = matmul(a, b, false, true);
        break;
    }
  }
};

} // namespace

Tensor cox_partial_nll(const Tensor& risk, const Tensor& time, const Tensor& event) {
  SurvivalWorkspace work{{risk, time, event}, {}, {}};
  const auto        backend = work.backend();
  base::check(datamunge_nn_cox_partial_nll(&backend));
  return std::move(work.slots[DATAMUNGE_NN_SURVIVAL_NLL]);
}

DeepHitLoss
deep_hit_loss(const Tensor& mass, const Tensor& time, const Tensor& cause, int causes, int bins) {
  SurvivalWorkspace work{{mass, time, cause}, {}, {}};
  const auto        backend = work.backend();
  base::check(datamunge_nn_deep_hit_loss(&backend, causes, bins));
  return {
      std::move(work.slots[DATAMUNGE_NN_SURVIVAL_NLL]),
      std::move(work.slots[DATAMUNGE_NN_SURVIVAL_RANKING])};
}

} // namespace datamunge::nn
