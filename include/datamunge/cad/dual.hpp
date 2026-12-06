// Ported from mep; MIT license: third_party_licenses/mep-cad-LICENSE.
/// @file dual.hpp
/// @brief C++ value types for native CAD dual-number arithmetic.
#ifndef DATAMUNGE_CAD_DUAL_H
#define DATAMUNGE_CAD_DUAL_H

#include <array>
#include <cmath>
#include <cstddef>
#include <datamunge/cad/dual.h>

// Forward-mode dual numbers, and the bookkeeping that turns them into
// rows of a Jacobian.
//
// Each Dual carries a value and its partial derivatives with respect to
// the handful of parameters the residual being evaluated touches. The
// arithmetic applies the chain rule, so writing the residual writes the
// Jacobian row with it -- which is the whole reason the sketch solver in
// Part D.2 has exact derivatives rather than finite differences, and why
// it converges quadratically on a well-posed sketch instead of crawling.
//
// Extracted from cad_constraint.cpp when Part E.6's assembly solver
// needed the same thing in three dimensions. Shared rather than copied,
// because the softening below is the kind of thing that gets fixed in
// one place and forgotten in the other.
//
// SIXTEEN SLOTS is comfortably more than any residual in the kernel
// needs. The widest in Part D.2 is an angle or a collinearity between two
// lines, at eight; the widest in Part E.6 is a mate between two
// instances, at fourteen.
namespace datamunge::cad {

/// @brief Maximum number of local derivative slots.
inline constexpr int kMaxLocal = DATAMUNGE_CAD_DUAL_SLOTS;

/// @brief Implementation helpers for the C++ dual-number types.
namespace dual_detail {
/// @brief Converts a local slot index to a C++ array index.
inline std::size_t Idx(int i) { return static_cast<std::size_t>(i); }
}  // namespace dual_detail

/// @brief A scalar and its forward-mode derivatives.
struct Dual {
    double v = 0.0;                      ///< Scalar value.
    std::array<double, kMaxLocal> d{};   ///< Local derivatives, initially zero.

    /// @brief Constructs a zero constant.
    Dual() = default;
    // Implicit, so a constant can be written as a plain number inside a
    // residual and the formula reads the way it does on paper.
    /// @brief Constructs a constant with zero derivatives.
    Dual(double value) : v(value) {}  // NOLINT(google-explicit-constructor)
};

/// @brief Adds two dual values and propagates their derivatives.
inline Dual operator+(const Dual &a, const Dual &b) {
    Dual r;
    r.v = datamunge_cad_dual_add_into(a.v, a.d.data(), b.v, b.d.data(), r.d.data());
    return r;
}
/// @brief Subtracts two dual values and propagates their derivatives.
inline Dual operator-(const Dual &a, const Dual &b) {
    Dual r;
    r.v = datamunge_cad_dual_subtract_into(a.v, a.d.data(), b.v, b.d.data(), r.d.data());
    return r;
}
/// @brief Multiplies two dual values and propagates their derivatives.
inline Dual operator*(const Dual &a, const Dual &b) {
    Dual r;
    r.v = datamunge_cad_dual_multiply_into(a.v, a.d.data(), b.v, b.d.data(), r.d.data());
    return r;
}
/// @brief Divides two dual values and propagates their derivatives.
inline Dual operator/(const Dual &a, const Dual &b) {
    Dual r;
    r.v = datamunge_cad_dual_divide_into(a.v, a.d.data(), b.v, b.d.data(), r.d.data());
    return r;
}
/// @brief Returns the square root and its derivatives.
inline Dual Sqrt(const Dual &a) {
    Dual r;
    r.v = datamunge_cad_dual_sqrt_into(a.v, a.d.data(), r.d.data());
    return r;
}

/// @brief Returns atan2(y,x) and its derivatives.
inline Dual Atan2(const Dual &y, const Dual &x) {
    Dual r;
    r.v = datamunge_cad_dual_atan2_into(y.v, y.d.data(), x.v, x.d.data(), r.d.data());
    return r;
}

// Lengths and absolute values are softened by a term that is negligible
// against the model but keeps the square root away from zero, where its
// derivative does not exist. Without it a solver step that happens to
// make two points coincide -- which is exactly what a coincidence
// constraint is trying to do -- produces an infinite Jacobian entry and
// the solve ends in NaNs rather than in an answer.
/// @brief Positive addition to the squared magnitude in a softened residual.
struct Softening {
    double squared = DATAMUNGE_CAD_DUAL_SOFTENING; ///< Squared softening term.
};

/// @brief Returns the softened absolute value and its derivatives.
inline Dual SmoothAbs(const Dual &a, const Softening &soft) {
    Dual r;
    r.v = datamunge_cad_dual_smooth_abs_into(a.v, a.d.data(), soft.squared, r.d.data());
    return r;
}

// Maps each dual slot to the column of the Jacobian it belongs in. A
// parameter that does not exist -- a fixed point's coordinate, a
// grounded instance's position -- gets no slot and enters the arithmetic
// as a constant, which is exactly right: its derivative is zero and there
// is no column to put it in.
/// @brief Maps occupied local derivative slots to global Jacobian columns.
struct LocalVars {
    std::array<int, kMaxLocal> column{}; ///< Global column for each occupied slot.
    int count = 0;                       ///< Occupied slot count.

    /// @brief Seeds a parameter, or returns a constant when no slot is assigned.
    Dual Variable(double value, int global_column) {
        Dual d(value);
        datamunge_cad_dual_seed(column.data(), &count, global_column, d.d.data());
        return d;
    }
};

}  // namespace cad

#endif
