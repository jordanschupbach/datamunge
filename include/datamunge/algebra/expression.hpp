#pragma once

#include <datamunge/algebra/expression.h>
#include <datamunge/algebra/tex.hpp>
#include <datamunge/base/bridge.hpp>

#include <array>
#include <cmath>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace datamunge::algebra {

namespace detail {

enum class ExprOp { Const, Var, Add, Sub, Mul, Div, Pow, Neg, Sin, Cos, Exp, Log };

struct ExprNode {
    ExprOp op = ExprOp::Const;
    double value = 0.0; // used when op == Const
    std::string name;   // used when op == Var
    std::shared_ptr<ExprNode> left;
    std::shared_ptr<ExprNode> right; // unused for unary ops (Neg, Sin, Cos, Exp, Log)
};
using ExprNodePtr = std::shared_ptr<ExprNode>;

static_assert(static_cast<int>(ExprOp::Const) == DATAMUNGE_ALGEBRA_EXPR_CONST &&
                  static_cast<int>(ExprOp::Pow) == DATAMUNGE_ALGEBRA_EXPR_POW &&
                  static_cast<int>(ExprOp::Log) == DATAMUNGE_ALGEBRA_EXPR_LOG,
              "detail::ExprOp must match datamunge_algebra_ExprOp");

} // namespace detail

/// @brief A symbolic expression tree over +, -, *, /, ^ (power) and sin/cos/exp/log, supporting
///        symbolic differentiation, basic algebraic simplification, and numeric evaluation.
///        Value type wrapping a shared, immutable node tree -- copies are cheap and structural
///        sharing across copies is always safe since nodes are never mutated after
///        construction.
class Expr {
 public:
    Expr() : node_(make_const(0.0)) {}

#ifndef SWIG
    /// @brief Construct a symbolic constant from a C++ numeric value, including implicit conversion.
    ///
    /// Numeric arguments convert to double, matching constant(); integers larger than double's
    /// exact integer range may round. Infinity and NaN are accepted. The new immutable node
    /// owns its value. Enables literals on either side of expression operators and assignment
    /// such as Expr f = 1. Does not add a conversion from Expr back to a number; use evaluate().
    /// @param value Numeric constant, stored as a double without evaluation or simplification.
    /// @throws std::bad_alloc If the constant node cannot be allocated.
    /// @par Example
    /// @code
    /// dm::algebra::Expr value = 2.5;
    /// std::print("{}\n", value.evaluate({}, {})); // 2.5
    /// @endcode
    /// @see constant(), evaluate()
    Expr(double value) : node_(make_const(value)) {}
#endif

    [[nodiscard]] static Expr constant(double value) { return Expr(make_const(value)); }
    [[nodiscard]] static Expr variable(const std::string& name) { return Expr(make_var(name)); }

    [[nodiscard]] Expr add(const Expr& other) const { return binary(detail::ExprOp::Add, other); }
    [[nodiscard]] Expr subtract(const Expr& other) const { return binary(detail::ExprOp::Sub, other); }
    [[nodiscard]] Expr multiply(const Expr& other) const { return binary(detail::ExprOp::Mul, other); }
    [[nodiscard]] Expr divide(const Expr& other) const { return binary(detail::ExprOp::Div, other); }
    [[nodiscard]] Expr power(const Expr& exponent) const { return binary(detail::ExprOp::Pow, exponent); }
    [[nodiscard]] Expr negate() const { return unary(detail::ExprOp::Neg); }
    [[nodiscard]] Expr sin() const { return unary(detail::ExprOp::Sin); }
    [[nodiscard]] Expr cos() const { return unary(detail::ExprOp::Cos); }
    [[nodiscard]] Expr exp() const { return unary(detail::ExprOp::Exp); }
    [[nodiscard]] Expr log() const { return unary(detail::ExprOp::Log); }

#ifndef SWIG
    /// @brief Construct a symbolic sum using C++ operator+.
    ///
    /// Both operands retain shared ownership of their immutable trees. Numeric operands on
    /// either side convert to double constants. Construction does not evaluate, simplify or
    /// mutate either operand. Existing expressions remain valid after operands are reassigned.
    /// @param left Left operand, sharing its immutable tree into the result.
    /// @param right Right operand, sharing its immutable tree into the result.
    /// @return Owned sum expression, equivalent to left.add(right).
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = x + 2;
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // 5
    /// @endcode
    /// @see add(), evaluate()
    [[nodiscard]] friend Expr operator+(const Expr& left, const Expr& right) {
        return left.add(right);
    }

    /// @brief Construct a symbolic difference using C++ operator-.
    ///
    /// Both operands retain shared ownership of their immutable trees. Numeric operands on
    /// either side convert to double constants. Construction does not evaluate, simplify or
    /// mutate either operand. Existing expressions remain valid after operands are reassigned.
    /// @param left Left operand, sharing its immutable tree into the result.
    /// @param right Right operand, sharing its immutable tree into the result.
    /// @return Owned difference expression, equivalent to left.subtract(right).
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = 2 - x;
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // -1
    /// @endcode
    /// @see subtract(), evaluate()
    [[nodiscard]] friend Expr operator-(const Expr& left, const Expr& right) {
        return left.subtract(right);
    }

    /// @brief Construct a symbolic product using C++ operator*.
    ///
    /// Both operands retain shared ownership of their immutable trees. Numeric operands on
    /// either side convert to double constants. Construction does not evaluate, simplify or
    /// mutate either operand. Existing expressions remain valid after operands are reassigned.
    /// @param left Left operand, sharing its immutable tree into the result.
    /// @param right Right operand, sharing its immutable tree into the result.
    /// @return Owned product expression, equivalent to left.multiply(right).
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = 2 * x;
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // 6
    /// @endcode
    /// @see multiply(), evaluate()
    [[nodiscard]] friend Expr operator*(const Expr& left, const Expr& right) {
        return left.multiply(right);
    }

    /// @brief Construct a symbolic quotient using C++ operator/.
    ///
    /// Both operands retain shared ownership of their immutable trees. Numeric operands on
    /// either side convert to double constants. Construction does not evaluate, simplify or
    /// mutate either operand. Existing expressions remain valid after operands are reassigned.
    /// Zero denominators are retained; evaluation follows the existing double-division rules.
    /// @param left Left operand, sharing its immutable tree into the result.
    /// @param right Right operand, sharing its immutable tree into the result.
    /// @return Owned quotient expression, equivalent to left.divide(right).
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = 1 / (x + 1);
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // 0.25
    /// @endcode
    /// @see divide(), evaluate()
    [[nodiscard]] friend Expr operator/(const Expr& left, const Expr& right) {
        return left.divide(right);
    }

    /// @brief Construct a symbolic power using C++ operator^.
    ///
    /// Both operands retain shared ownership of their immutable trees. Numeric operands on
    /// either side convert to double constants. Construction does not evaluate, simplify or
    /// mutate either operand. Existing expressions remain valid after operands are reassigned.
    /// C++ fixes ^ below +, -, * and / in precedence: write (x ^ 3) - 2 * x + 1.
    /// Powers group left-to-right; use x ^ (y ^ z) for a right-associated power. At least one
    /// operand must be Expr; 2 ^ 3 on ordinary integers is still C++ bitwise XOR. Negative
    /// bases and negated powers differ: (-x) ^ 2 versus -(x ^ 2). Variable exponents can be
    /// built and evaluated; differentiation retains power()'s constant-exponent restriction.
    /// @param left Left operand, sharing its immutable tree into the result.
    /// @param right Right operand, sharing its immutable tree into the result.
    /// @return Owned power expression, equivalent to left.power(right).
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = (x ^ 3) - 2 * x + 1;
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // 22
    /// @endcode
    /// @par References
    /// - ISO C++ working draft, expression grammar and operator overloading:
    ///   https://eel.is/c++draft/expr.xor and https://eel.is/c++draft/over.oper
    /// @see power(), evaluate()
    [[nodiscard]] friend Expr operator^(const Expr& left, const Expr& right) {
        return left.power(right);
    }

    /// @brief Return an expression unchanged with unary plus.
    /// Shares the immutable node tree; no evaluation, simplification or operand mutation.
    /// @param value Expression to copy, retaining shared ownership.
    /// @return Cheap owned copy of value.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = +x;
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // 3
    /// @endcode
    /// @see operator-(), evaluate()
    [[nodiscard]] friend Expr operator+(const Expr& value) { return value; }

    /// @brief Construct a symbolic negation using unary minus.
    /// Retains shared ownership of the immutable operand tree without evaluation,
    /// simplification or mutation. Parenthesize powers explicitly: -(x ^ 2).
    /// @param value Operand to negate, sharing its immutable tree.
    /// @return Owned negation expression, equivalent to value.negate().
    /// @throws std::bad_alloc If the expression node cannot be allocated.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = -(x ^ 2);
    /// std::print("{}\n", f.evaluate({"x"}, {3})); // -9
    /// @endcode
    /// @see negate(), evaluate()
    [[nodiscard]] friend Expr operator-(const Expr& value) { return value.negate(); }
#endif

    /// @brief The symbolic derivative with respect to `var` (any other variable name is
    ///        treated as a constant).
    /// @throws std::invalid_argument if the expression contains `base ^ exponent` where
    ///         `exponent` is not a constant (only the constant-exponent power rule is
    ///         supported).
    [[nodiscard]] Expr differentiate(const std::string& var) const {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_differentiate(node_.get(), base::text(var), &out));
        return Expr(Ref(out));
    }

    /// @brief The symbolic antiderivative with respect to `var` (any other variable name is
    ///        treated as a constant, matching differentiate()). Supports: the sum/difference
    ///        and constant-multiple rules; the power rule x^c (any real c != -1) and its log
    ///        special case (c == -1); sin/cos/exp/log of any expression that is affine
    ///        (a*var + b) in var, via the standard substitution result for each; a constant
    ///        divided by an affine expression (reduces to the log rule); and, for a product of
    ///        two var-dependent factors, generic tabular integration by parts -- reusing
    ///        differentiate() to peel one factor down to the constant 0 across at most 15
    ///        repeated derivatives (terminates for any genuine polynomial factor), paired with
    ///        repeated antiderivatives of the other factor. Not a full computer-algebra
    ///        integrator: general rational functions (a non-constant denominator that isn't
    ///        affine), a variable exponent, and products/quotients outside the forms above
    ///        (e.g. sin(x)*cos(x), which never reduces to zero under repeated differentiation)
    ///        are not attempted.
    /// @throws std::invalid_argument when no rule above applies.
    [[nodiscard]] Expr integrate(const std::string& var) const {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_integrate(node_.get(), base::text(var), &out));
        return Expr(Ref(out));
    }

    /// @brief Basic algebraic simplification: constant folding, plus identities like x+0, x*1,
    ///        x*0, x/1, x^0, x^1. Not a full computer-algebra simplifier (no factoring,
    ///        collecting like terms, or trig identities).
    [[nodiscard]] Expr simplify() const {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_simplify(node_.get(), &out));
        return Expr(Ref(out));
    }

    /// @brief Evaluates the expression, binding each entry of `names` to the corresponding
    ///        entry of `values` (parallel arrays, must be the same length).
    /// @throws std::invalid_argument if names/values sizes disagree or a variable in the
    ///         expression has no binding.
    [[nodiscard]] double evaluate(const std::vector<std::string>& names, const std::vector<double>& values) const {
        std::array<datamunge_text, 8> small{};
        std::vector<datamunge_text> large;
        datamunge_text* bound = small.data();
        if (names.size() > small.size()) {
            large.resize(names.size());
            bound = large.data();
        }
        for (std::size_t i = 0; i < names.size(); ++i) bound[i] = base::text(names[i]);
        double result = 0.0;
        const datamunge_algebra_ExprNode* unbound = nullptr;
        const datamunge_status status = datamunge_algebra_ExprNode_evaluate(
            node_.get(), bound, names.size(), values.data(), values.size(), &result, &unbound);
        if (unbound) throw_unbound(unbound);
        base::check(status);
        return result;
    }

    [[nodiscard]] std::string to_string() const {
        char* text = nullptr;
        std::size_t size = 0;
        base::check(datamunge_algebra_ExprNode_to_string(node_.get(), &text, &size));
        return detail::adopt_tex(text, size);
    }

#ifndef SWIG
    /// @brief Render this symbolic expression as a composable C++ Tex value.
    ///
    /// Preserves the tree's operations without evaluating or simplifying it. Products use
    /// cdot, quotients use frac, powers group their full exponents and ambiguous bases,
    /// and sin/cos/exp/log use named math operators with sized parentheses. Single ASCII
    /// letter names are math symbols; all other logical variable names are escaped literally
    /// with Tex::text(). Constants use a locale-independent decimal point, integer scientific
    /// exponents, and explicit infinity/NaN commands; signed zero prints as 0.
    /// The result owns its source, has no math-mode delimiters and supports Tex chaining.
    /// Read-only serialization may run concurrently and does not mutate shared tree nodes.
    /// @param precision Significant decimal digits, default 7; from 1 to double's max_digits10.
    /// @return Owned Tex fragment; call display() or inline_math() to insert it in a report.
    /// @throws std::invalid_argument If precision is outside the supported range.
    /// @par Example
    /// @code
    /// const auto x = dm::algebra::Expr::variable("x");
    /// const auto f = x ^ 3;
    /// std::print("{}\n", f.differentiate("x").simplify().to_tex().underbrace("f'(x)").display());
    /// @endcode
    /// @par References
    /// - American Mathematical Society, User's Guide for the amsmath Package:
    ///   https://www.latex-project.org/help/documentation/amsldoc.pdf
    /// @see to_string(), Tex, Polynomial::to_tex()
    [[nodiscard]] Tex to_tex(int precision = 7) const {
        detail::validate_tex_precision(precision);
        std::unordered_map<const datamunge_algebra_ExprNode*, detail::ExprNodePtr> seen;
        return Tex(detail::expression_tex(view(node_.get(), seen), precision).source);
    }
#endif


 private:
#ifndef SWIG
    /// @brief Owning reference to an immutable C expression node (retain on copy, release on
    ///        destruction), so Expr keeps its implicit, noexcept copy and move operations.
    class Ref {
     public:
        explicit Ref(datamunge_algebra_ExprNode* node) noexcept : node_(node) {}
        Ref(const Ref& other) noexcept : node_(other.node_) { datamunge_algebra_ExprNode_retain(node_); }
        Ref(Ref&& other) noexcept : node_(std::exchange(other.node_, nullptr)) {}
        Ref& operator=(const Ref& other) noexcept {
            datamunge_algebra_ExprNode_retain(other.node_);
            datamunge_algebra_ExprNode_release(node_);
            node_ = other.node_;
            return *this;
        }
        Ref& operator=(Ref&& other) noexcept {
            if (this != &other) {
                datamunge_algebra_ExprNode_release(node_);
                node_ = std::exchange(other.node_, nullptr);
            }
            return *this;
        }
        ~Ref() { datamunge_algebra_ExprNode_release(node_); }
        [[nodiscard]] datamunge_algebra_ExprNode* get() const noexcept { return node_; }

     private:
        datamunge_algebra_ExprNode* node_;
    };

    explicit Expr(Ref node) : node_(std::move(node)) {}

    /// @brief The C tree behind @p e (borrowed), for the C++ wrappers in calculus.hpp.
    friend const datamunge_algebra_ExprNode* expr_c_node(const Expr& e) noexcept { return e.node_.get(); }

    [[nodiscard]] Expr binary(detail::ExprOp op, const Expr& other) const {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_binary(static_cast<datamunge_algebra_ExprOp>(op), node_.get(),
                                                      other.node_.get(), &out));
        return Expr(Ref(out));
    }
    [[nodiscard]] Expr unary(detail::ExprOp op) const {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_unary(static_cast<datamunge_algebra_ExprOp>(op), node_.get(), &out));
        return Expr(Ref(out));
    }

    [[nodiscard]] static Ref make_const(double v) {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_constant(v, &out));
        return Ref(out);
    }
    [[nodiscard]] static Ref make_var(const std::string& name) {
        datamunge_algebra_ExprNode* out = nullptr;
        base::check(datamunge_algebra_ExprNode_variable(base::text(name), &out));
        return Ref(out);
    }

    /// @brief Throws evaluate()'s error for an unbound variable, with the full name.
    [[noreturn]] static void throw_unbound(const datamunge_algebra_ExprNode* var) {
        const datamunge_text name = datamunge_algebra_ExprNode_name(var);
        throw std::invalid_argument("no binding provided for variable '" + std::string(name.data, name.size) + "'");
    }

    /// @brief The C tree @p n as a detail::ExprNode tree (shared subtrees stay shared), for
    ///        detail::expression_tex().
    [[nodiscard]] static detail::ExprNodePtr view(
        const datamunge_algebra_ExprNode* n,
        std::unordered_map<const datamunge_algebra_ExprNode*, detail::ExprNodePtr>& seen) {
        if (const auto found = seen.find(n); found != seen.end()) return found->second;
        auto node = std::make_shared<detail::ExprNode>();
        node->op = static_cast<detail::ExprOp>(datamunge_algebra_ExprNode_op(n));
        node->value = datamunge_algebra_ExprNode_value(n);
        const datamunge_text name = datamunge_algebra_ExprNode_name(n);
        node->name.assign(name.data, name.size);
        if (const auto* left = datamunge_algebra_ExprNode_left(n)) node->left = view(left, seen);
        if (const auto* right = datamunge_algebra_ExprNode_right(n)) node->right = view(right, seen);
        seen.emplace(n, node);
        return node;
    }

    Ref node_;
#endif
};

} // namespace datamunge::algebra
