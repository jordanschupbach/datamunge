#pragma once

// Convenience umbrella header for the forward- and reverse-mode types and drivers.

#include <datamunge/autodiff/autodiff.h>
#include <datamunge/autodiff/dual.hpp>
#include <datamunge/autodiff/hyperdual.hpp>
#include <datamunge/autodiff/tape.hpp>
#include <datamunge/linalg/dense.hpp>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::autodiff {
namespace detail {

/// @brief Invoke a C++ evaluator without allowing its exceptions to unwind through the C driver.
template <typename F, typename... Args>
datamunge_status evaluate(void* context, Args... args) noexcept {
    return base::guard([&] { (*static_cast<F*>(context))(args...); });
}

/// @brief Convert a seeded first-order input without changing any components.
inline Dual wrap(datamunge_autodiff_Dual x) { return Dual(x.value, x.derivative); }

/// @brief Convert a seeded second-order input without changing any components.
inline HyperDual wrap(datamunge_autodiff_HyperDual x) {
    return HyperDual(x.value, x.eps1, x.eps2, x.eps1eps2);
}

/// @brief Refresh the caller's vector from the C first-order seed rule.
inline void seed_inputs(std::vector<Dual>& values, const std::vector<double>& input, std::size_t seed) {
    for (std::size_t i = 0; i < input.size(); ++i)
        values[i] = wrap(datamunge_autodiff_seed_dual(input[i], i, seed));
}

/// @brief Refresh the caller's vector from the C mixed-partial seed rule.
inline void seed_inputs(std::vector<HyperDual>& values, const std::vector<double>& input,
                        std::size_t first, std::size_t second) {
    for (std::size_t i = 0; i < input.size(); ++i)
        values[i] = wrap(datamunge_autodiff_seed_hyperdual(input[i], i, first, second));
}

} // namespace detail

/// @brief Forward-mode derivative of a scalar function f: R -> R at @p x.
///        @p f must be callable as `Dual f(Dual)`.
template <typename F>
double derivative(F&& f, double x) {
    auto evaluate = [&](datamunge_autodiff_Dual input, datamunge_autodiff_Dual* out) {
        out->derivative = f(detail::wrap(input)).derivative();
    };
    double result = 0;
    base::check(datamunge_autodiff_derivative(detail::evaluate<decltype(evaluate)>, &evaluate, x, &result));
    return result;
}

/// @brief Forward-mode gradient of f: R^n -> R at @p x (one forward pass per input
///        dimension). @p f must be callable as `template<typename T> T f(const std::vector<T>&)`.
template <typename F>
std::vector<double> gradient_forward(F&& f, const std::vector<double>& x) {
    std::vector<double> grad(x.size());
    std::vector<Dual> seeded(x.size());
    auto evaluate = [&](std::size_t i, std::size_t) {
        detail::seed_inputs(seeded, x, i);
        grad[i] = f(seeded).derivative();
    };
    base::check(datamunge_autodiff_visit_forward(x.size(), detail::evaluate<decltype(evaluate)>, &evaluate));
    return grad;
}

/// @brief Reverse-mode value and gradient of f: R^n -> R at @p x, computed in a single
///        forward build of the tape plus one backward sweep. @p f must be callable as
///        `template<typename T> T f(const std::vector<T>&)`.
template <typename F>
std::pair<double, std::vector<double>> gradient_reverse(F&& f, const std::vector<double>& x) {
    Tape tape;
    std::vector<Var> leaves;
    leaves.reserve(x.size());
    std::vector<datamunge_autodiff_Var> inputs(x.size());
    if (!x.empty()) {
        base::check(datamunge_autodiff_reverse_seed(detail::TapeAccess::writable(tape), x.data(), x.size(),
                                                   inputs.data()));
        for (const auto& input : inputs) leaves.emplace_back(tape, input.index, input.value);
    }
    const Var y = f(leaves);
    if (leaves.size() < x.size()) throw std::length_error("autodiff: input variables were removed");
    for (std::size_t i = 0; i < x.size(); ++i) inputs[i].index = leaves[i].index();
    std::vector<double> grad(x.size());
    base::check(datamunge_autodiff_reverse_adjoint(detail::TapeAccess::native(tape), y.index(), inputs.data(),
                                                 inputs.size(), grad.data()));
    return {y.value(), std::move(grad)};
}

/// @brief Gradient of f: R^n -> R via reverse mode -- the efficient default for the
///        common case of a scalar output with many inputs (e.g. a loss function).
template <typename F>
std::vector<double> gradient(F&& f, const std::vector<double>& x) {
    return gradient_reverse(std::forward<F>(f), x).second;
}

/// @brief Forward-mode Jacobian of f: R^n -> R^m at @p x (one forward pass per input
///        dimension, yielding a full column of the Jacobian each time). @p f must be
///        callable as `template<typename T> std::vector<T> f(const std::vector<T>&)`.
template <typename F>
linalg::DenseMatrix<double> jacobian_forward(F&& f, const std::vector<double>& x) {
    std::vector<Dual> seeded(x.size());
    linalg::DenseMatrix<double> jac;
    std::size_t cursor = 0, col = 0;
    while (datamunge_autodiff_next_forward(x.size(), &cursor, &col)) {
        detail::seed_inputs(seeded, x, col);
        const std::vector<Dual> outputs = f(seeded);
        if (!col) {
            if (outputs.size() > std::vector<double>().max_size() / x.size())
                throw std::length_error("autodiff: matrix exceeds storage capacity");
            jac = linalg::DenseMatrix<double>(outputs.size(), x.size(), 0.0);
        }
        if (outputs.size() > jac.rows()) throw std::length_error("autodiff: Jacobian output count increased");
        for (std::size_t row = 0; row < outputs.size(); ++row) jac(row, col) = outputs[row].derivative();
    }
    return jac;
}

/// @brief Hessian of f: R^n -> R at @p x via second-order forward mode (HyperDual),
///        exact to machine precision -- one evaluation per unique (i, j) pair, exploiting
///        symmetry. @p f must be callable as `template<typename T> T f(const std::vector<T>&)`.
template <typename F>
linalg::DenseMatrix<double> hessian(F&& f, const std::vector<double>& x) {
    const auto count = x.size();
    if (count && count > std::vector<double>().max_size() / count)
        throw std::length_error("autodiff: matrix exceeds storage capacity");
    linalg::DenseMatrix<double> result(count, count, 0.0);
    std::vector<HyperDual> seeded(count);
    auto evaluate = [&](std::size_t i, std::size_t j) {
        detail::seed_inputs(seeded, x, i, j);
        const double value = f(seeded).eps1eps2();
        result(i, j) = result(j, i) = value;
    };
    base::check(datamunge_autodiff_visit_hessian(count, detail::evaluate<decltype(evaluate)>, &evaluate));
    return result;
}

} // namespace datamunge::autodiff
