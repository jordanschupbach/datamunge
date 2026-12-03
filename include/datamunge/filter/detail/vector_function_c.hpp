#pragma once

/// @file vector_function_c.hpp
/// @brief Adapter from the C++ VectorFunction director interface to the C vtable
///        datamunge_filter_VectorFunction (used by the nonlinear filter wrappers).

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/filter/vector_function.h>
#include <datamunge/filter/vector_function.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include <algorithm>
#include <new>
#include <vector>

namespace datamunge::filter::detail {

/// @brief C trampoline: evaluates the VectorFunction behind @p self; a thrown exception is held
///        by base::guard() for base::check() to rethrow.
inline datamunge_status vector_function_trampoline(void* self, const double* x, std::size_t n, double** out,
                                                   std::size_t* out_size) {
    return base::guard([&] {
        const std::vector<double> y = static_cast<VectorFunction*>(self)->evaluate(std::vector<double>(x, x + n));
        auto* p = static_cast<double*>(datamunge_alloc((y.empty() ? 1 : y.size()) * sizeof(double)));
        if (!p) throw std::bad_alloc();
        std::copy(y.begin(), y.end(), p);
        *out = p;
        *out_size = y.size();
    });
}

/// @brief The C vtable over @p f (borrowed; must outlive the filter).
inline datamunge_filter_VectorFunction c_function(VectorFunction& f) noexcept {
    return {&vector_function_trampoline, &f};
}

/// @brief Row-major data of @p m, or nullptr when empty.
inline const double* data_or_null(const linalg::DenseMatrix<double>& m) noexcept {
    return m.data().empty() ? nullptr : m.data().data();
}

} // namespace datamunge::filter::detail
