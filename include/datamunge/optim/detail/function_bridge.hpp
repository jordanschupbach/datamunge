#pragma once
/// @file function_bridge.hpp
/// @brief Exposes the C++ objective interfaces of function_types.hpp (and the
///        MultiObjectiveFunction of multi_objective.hpp) as the C callback tables of
///        function_types.h, for the C++ optimizer wrappers.
///
/// A FunctionBridge lives for one optimizer call. Its trampolines run the virtual methods
/// under base::guard (exceptions are rethrown by base::check after the C call returns) and
/// keep each returned vector alive until the next call of the same method. A point equal to
/// the caller's coordinate buffer is passed as the caller's own vector; other points are
/// copied into a reused scratch vector.
#include <datamunge/optim/function_types.h>

#include <algorithm>
#include <cstddef>
#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/function_types.hpp>
#include <datamunge/optim/multi_objective.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::optim::detail {

/// @brief Per-call adapter from a C++ objective object to a C callback table.
class FunctionBridge {
 public:
  /// @brief A bridge whose points matching @p primary are passed as @p primary itself.
  /// @param primary Caller coordinates the C code works on in place, or null.
  explicit FunctionBridge(const std::vector<double>* primary = nullptr) noexcept
      : primary_(primary) {}
  FunctionBridge(const FunctionBridge&)            = delete;
  FunctionBridge& operator=(const FunctionBridge&) = delete;

  /// @brief Table over an ArbitraryFunction.
  /// @param f The borrowed objective (outlives the bridge's use).
  /// @return The C table.
  datamunge_optim_ArbitraryFunction arbitrary(ArbitraryFunction& f) noexcept {
    arbitrary_ = &f;
    return {this, &evaluate};
  }
  /// @brief Table over a DifferentiableFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_DifferentiableFunction differentiable(DifferentiableFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    return {this, &evaluate, &gradient};
  }
  /// @brief Table over a ProximalFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_ProximalFunction proximal(ProximalFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    proximal_       = &f;
    return {this, &evaluate, &gradient, &prox};
  }
  /// @brief Table over a HessianFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_HessianFunction hessian(HessianFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    hessian_        = &f;
    return {this, &evaluate, &gradient, &hess};
  }
  /// @brief Table over an EqualityConstrainedFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_EqualityConstrainedFunction equality(EqualityConstrainedFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    equality_       = &f;
    return {this, &evaluate, &gradient, &constraints, &constraint_jacobian};
  }
  /// @brief Table over an InequalityConstrainedFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_InequalityConstrainedFunction inequality(
      InequalityConstrainedFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    inequality_     = &f;
    return {this, &evaluate, &gradient, &inequalities, &inequality_jacobian};
  }
  /// @brief Table over a ResidualFunction.
  /// @param f The borrowed residual function.
  /// @return The C table.
  datamunge_optim_ResidualFunction residual(ResidualFunction& f) noexcept {
    residual_ = &f;
    return {this, &residuals, &residual_jacobian};
  }
  /// @brief Table over a SeparableFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_SeparableFunction separable(SeparableFunction& f) noexcept {
    arbitrary_ = &f;
    separable_ = &f;
    return {this, &evaluate, &separable_count, &separable_term};
  }
  /// @brief Table over a DifferentiableSeparableFunction.
  /// @param f The borrowed objective.
  /// @return The C table.
  datamunge_optim_DifferentiableSeparableFunction differentiable_separable(
      DifferentiableSeparableFunction& f) noexcept {
    arbitrary_      = &f;
    differentiable_ = &f;
    dseparable_     = &f;
    return {
        this, &evaluate, &gradient, &dseparable_count, &dseparable_term, &dseparable_gradient_term};
  }
  /// @brief Table over a MultiObjectiveFunction (MOEA/D, NSGA-II, SPEA2).
  /// @param f The borrowed multi-objective function.
  /// @return The C table.
  datamunge_optim_MultiObjectiveFunction multi_objective(MultiObjectiveFunction& f) noexcept {
    multi_ = &f;
    return {this, &objectives};
  }

 private:
  /// @brief The point as a vector: the caller's own vector when it is that buffer.
  const std::vector<double>& point(const double* x, std::size_t n) {
    if (primary_ && x == primary_->data() && n == primary_->size())
      return *primary_;
    scratch_.assign(x, x + n);
    return scratch_;
  }
  /// @brief Publishes @p v as callee-owned C output.
  static void
  publish(const std::vector<double>& v, const double** out, std::size_t* size) noexcept {
    *out  = v.data();
    *size = v.size();
  }
  /// @brief Flattens a dense matrix (rows padded to the longest) into @p flat.
  static void flatten(
      const std::vector<std::vector<double>>& m,
      std::size_t                             n,
      const char*                             what,
      std::vector<double>&                    flat,
      const double**                          out,
      std::size_t*                            rows,
      std::size_t*                            cols) {
    std::size_t width = 0;
    for (const auto& row : m) {
      if (row.size() < n)
        throw std::invalid_argument(std::string(what) + ": row shorter than coordinates");
      width = std::max(width, row.size());
    }
    flat.assign(m.size() * width, 0.0);
    for (std::size_t r = 0; r < m.size(); ++r)
      std::copy(m[r].begin(), m[r].end(), flat.begin() + r * width);
    *out  = flat.data();
    *rows = m.size();
    *cols = width;
  }
  static FunctionBridge& self(void* p) noexcept { return *static_cast<FunctionBridge*>(p); }

  static datamunge_status evaluate(void* p, const double* x, std::size_t n, double* value) {
    auto& b = self(p);
    return base::guard([&] { *value = b.arbitrary_->evaluate(b.point(x, n)); });
  }
  static datamunge_status
  gradient(void* p, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& b = self(p);
    return base::guard([&] {
      b.gradient_ = b.differentiable_->gradient(b.point(x, n));
      publish(b.gradient_, out, size);
    });
  }
  static datamunge_status prox(
      void*          p,
      const double*  x,
      std::size_t    n,
      double         step,
      const double** out,
      std::size_t*   size) {
    auto& b = self(p);
    return base::guard([&] {
      b.proximal_out_ = b.proximal_->proximal(b.point(x, n), step);
      publish(b.proximal_out_, out, size);
    });
  }
  static datamunge_status hess(
      void*          p,
      const double*  x,
      std::size_t    n,
      const double** out,
      std::size_t*   rows,
      std::size_t*   cols) {
    auto& b = self(p);
    return base::guard([&] {
      flatten(
          b.hessian_->hessian(b.point(x, n)),
          n,
          "HessianFunction::hessian",
          b.matrix_,
          out,
          rows,
          cols);
    });
  }
  static datamunge_status
  constraints(void* p, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& b = self(p);
    return base::guard([&] {
      b.constraints_ = b.equality_->constraints(b.point(x, n));
      publish(b.constraints_, out, size);
    });
  }
  static datamunge_status constraint_jacobian(
      void*          p,
      const double*  x,
      std::size_t    n,
      const double** out,
      std::size_t*   rows,
      std::size_t*   cols) {
    auto& b = self(p);
    return base::guard([&] {
      flatten(
          b.equality_->constraint_jacobian(b.point(x, n)),
          n,
          "EqualityConstrainedFunction::constraint_jacobian",
          b.matrix_,
          out,
          rows,
          cols);
    });
  }
  static datamunge_status
  inequalities(void* p, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& b = self(p);
    return base::guard([&] {
      b.constraints_ = b.inequality_->inequalities(b.point(x, n));
      publish(b.constraints_, out, size);
    });
  }
  static datamunge_status inequality_jacobian(
      void*          p,
      const double*  x,
      std::size_t    n,
      const double** out,
      std::size_t*   rows,
      std::size_t*   cols) {
    auto& b = self(p);
    return base::guard([&] {
      flatten(
          b.inequality_->inequality_jacobian(b.point(x, n)),
          n,
          "InequalityConstrainedFunction::inequality_jacobian",
          b.matrix_,
          out,
          rows,
          cols);
    });
  }
  static datamunge_status
  residuals(void* p, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& b = self(p);
    return base::guard([&] {
      b.gradient_ = b.residual_->residuals(b.point(x, n));
      publish(b.gradient_, out, size);
    });
  }
  static datamunge_status residual_jacobian(
      void*          p,
      const double*  x,
      std::size_t    n,
      const double** out,
      std::size_t*   rows,
      std::size_t*   cols) {
    auto& b = self(p);
    return base::guard([&] {
      flatten(
          b.residual_->jacobian(b.point(x, n)),
          n,
          "ResidualFunction::jacobian",
          b.matrix_,
          out,
          rows,
          cols);
    });
  }
  static datamunge_status
  objectives(void* p, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& b = self(p);
    return base::guard([&] {
      b.objectives_ = b.multi_->evaluate(b.point(x, n));
      publish(b.objectives_, out, size);
    });
  }
  static datamunge_status separable_count(void* p, std::size_t* count) {
    auto& b = self(p);
    return base::guard([&] { *count = b.separable_->num_functions(); });
  }
  static datamunge_status
  separable_term(void* p, const double* x, std::size_t n, std::size_t i, double* value) {
    auto& b = self(p);
    return base::guard([&] { *value = b.separable_->evaluate_term(b.point(x, n), i); });
  }
  static datamunge_status dseparable_count(void* p, std::size_t* count) {
    auto& b = self(p);
    return base::guard([&] { *count = b.dseparable_->num_functions(); });
  }
  static datamunge_status
  dseparable_term(void* p, const double* x, std::size_t n, std::size_t i, double* value) {
    auto& b = self(p);
    return base::guard([&] { *value = b.dseparable_->evaluate_term(b.point(x, n), i); });
  }
  static datamunge_status dseparable_gradient_term(
      void*          p,
      const double*  x,
      std::size_t    n,
      std::size_t    i,
      const double** out,
      std::size_t*   size) {
    auto& b = self(p);
    return base::guard([&] {
      b.term_gradient_ = b.dseparable_->gradient_term(b.point(x, n), i);
      publish(b.term_gradient_, out, size);
    });
  }

  const std::vector<double>*       primary_;                  ///< Caller coordinates, or null.
  std::vector<double>              scratch_;                  ///< Reused copy of other points.
  std::vector<double>              gradient_;                 ///< Last gradient (or residuals).
  std::vector<double>              proximal_out_;             ///< Last proximal result.
  std::vector<double>              constraints_;              ///< Last constraint values.
  std::vector<double>              term_gradient_;            ///< Last term gradient.
  std::vector<double>              matrix_;                   ///< Last flattened matrix.
  std::vector<double>              objectives_;               ///< Last objective vector.
  ArbitraryFunction*               arbitrary_      = nullptr; ///< Objective.
  DifferentiableFunction*          differentiable_ = nullptr; ///< Gradient source.
  ProximalFunction*                proximal_       = nullptr; ///< Proximal source.
  HessianFunction*                 hessian_        = nullptr; ///< Hessian source.
  EqualityConstrainedFunction*     equality_       = nullptr; ///< Equality constraints.
  InequalityConstrainedFunction*   inequality_     = nullptr; ///< Inequality constraints.
  ResidualFunction*                residual_       = nullptr; ///< Residuals.
  SeparableFunction*               separable_      = nullptr; ///< Separable terms.
  DifferentiableSeparableFunction* dseparable_     = nullptr; ///< Differentiable separable terms.
  MultiObjectiveFunction*          multi_          = nullptr; ///< Multi-objective function.
};

} // namespace datamunge::optim::detail
