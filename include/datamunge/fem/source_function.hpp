#pragma once
/// @file source_function.hpp
/// @brief C++ director interfaces adapted to the native FEM callbacks by the solvers.
#include <datamunge/fem/source_function.h>

namespace datamunge::fem {

/// @brief A user-supplied scalar source-term function of one spatial variable, f(x).
///        Director-enabled extension point (same pattern as datamunge::ode::RHS and
///        datamunge::optim::ArbitraryFunction elsewhere in this codebase): subclass and
///        override evaluate() in C++, or, via SWIG directors, in any binding with director
///        support. Bindings without director support must instead use
///        FEM1D::solve_builtin()'s fixed set of named source terms.
/// @see datamunge_fem_ScalarField1DFn
class ScalarField1D {
public:
    /// @brief Destroy the derived source through the base interface.
    virtual ~ScalarField1D() = default;
    /// @brief Return the source term at the supplied quadrature point.
    /// @param x Spatial coordinate.
    /// @return f(x).
    virtual double evaluate(double x) = 0;
};

/// @brief A user-supplied scalar source-term function of two spatial variables, f(x, y).
///        Same director-enabled pattern as ScalarField1D; FEM2D::solve_builtin() is the
///        fallback for bindings without director support.
/// @see datamunge_fem_ScalarField2DFn
class ScalarField2D {
public:
    /// @brief Destroy the derived source through the base interface.
    virtual ~ScalarField2D() = default;
    /// @brief Return the source term at the supplied quadrature point.
    /// @param x Horizontal coordinate.
    /// @param y Vertical coordinate.
    /// @return f(x, y).
    virtual double evaluate(double x, double y) = 0;
};

} // namespace datamunge::fem
