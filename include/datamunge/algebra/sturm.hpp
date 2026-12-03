#pragma once

#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/sturm.h>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::algebra {

/// @brief Builds the Sturm sequence of p: p0 = p, p1 = p', and p_(i+1) = -rem(p_(i-1), p_i)
///        until reaching a constant (or zero) polynomial. Used to count/isolate the real roots
///        of p in an interval via sign changes (Sturm's theorem). p should be square-free for
///        the sign-change count to equal the number of DISTINCT real roots exactly; callers
///        with a polynomial that may have repeated roots should first run
///        square_free_factorization() and apply Sturm's theorem to each factor.
[[nodiscard]] inline std::vector<Polynomial> sturm_sequence(const Polynomial& p) {
    const auto& c = p.coefficients();
    datamunge_algebra_SturmSequence cs{};
    base::check(datamunge_algebra_sturm_sequence(c.data(), c.size(), &cs));
    struct Release {
        datamunge_algebra_SturmSequence* s;
        ~Release() { datamunge_algebra_SturmSequence_free(s); }
    } release{&cs};
    std::vector<Polynomial> seq;
    seq.reserve(cs.count);
    for (std::size_t i = 0; i < cs.count; ++i)
        seq.emplace_back(std::vector<double>(cs.coefficients + cs.offsets[i], cs.coefficients + cs.offsets[i + 1]));
    return seq;
}

namespace detail {

[[nodiscard]] inline int sturm_sign_changes(const std::vector<Polynomial>& seq, double x) {
    std::vector<double> coefficients;
    std::vector<std::size_t> offsets{0};
    offsets.reserve(seq.size() + 1);
    for (const auto& poly : seq) {
        const auto& c = poly.coefficients();
        coefficients.insert(coefficients.end(), c.begin(), c.end());
        offsets.push_back(coefficients.size());
    }
    const datamunge_algebra_SturmSequence cs{coefficients.data(), offsets.data(), seq.size()};
    return datamunge_algebra_sturm_sign_changes(&cs, x);
}

[[nodiscard]] inline double cauchy_root_bound(const Polynomial& p) {
    const auto& c = p.coefficients();
    return datamunge_algebra_cauchy_root_bound(c.data(), c.size());
}

} // namespace detail

/// @brief The number of DISTINCT real roots of p in the interval (a, b], via Sturm's theorem
///        (the difference in sign-change count between the sequence evaluated at a and at b).
[[nodiscard]] inline int sturm_root_count(const Polynomial& p, double a, double b) {
    const auto& c = p.coefficients();
    int out = 0;
    base::check(datamunge_algebra_sturm_root_count(c.data(), c.size(), a, b, &out));
    return out;
}

/// @brief Isolating intervals for every distinct real root of p: parallel lower/upper bound
///        vectors where each (lower[i], upper[i]) contains exactly one root. Found by bisecting
///        a starting interval (a Cauchy bound on root magnitude) driven by sturm_root_count().
struct RealRootIntervals {
    std::vector<double> lower;
    std::vector<double> upper;
};

[[nodiscard]] inline RealRootIntervals isolate_real_roots(const Polynomial& p) {
    const auto& c = p.coefficients();
    datamunge_algebra_RealRootIntervals ci{};
    base::check(datamunge_algebra_isolate_real_roots(c.data(), c.size(), &ci));
    struct Release {
        datamunge_algebra_RealRootIntervals* i;
        ~Release() { datamunge_algebra_RealRootIntervals_free(i); }
    } release{&ci};
    RealRootIntervals result;
    result.lower.assign(ci.lower, ci.lower + ci.count);
    result.upper.assign(ci.upper, ci.upper + ci.count);
    return result;
}

/// @brief Refines a single isolating interval [lo, hi] (known to contain exactly one root) to
///        within `tolerance` via sign-based bisection (cheaper than re-running Sturm's theorem
///        once a root is already isolated to one per interval).
[[nodiscard]] inline double refine_root(const Polynomial& p, double lo, double hi, double tolerance = 1e-10) {
    const auto& c = p.coefficients();
    return datamunge_algebra_refine_root(c.data(), c.size(), lo, hi, tolerance);
}

/// @brief All distinct real roots of p, isolated via Sturm's theorem then refined by
///        bisection to within `tolerance`.
[[nodiscard]] inline std::vector<double> real_roots(const Polynomial& p, double tolerance = 1e-10) {
    const auto& c = p.coefficients();
    double* roots = nullptr;
    std::size_t count = 0;
    base::check(datamunge_algebra_real_roots(c.data(), c.size(), tolerance, &roots, &count));
    base::CBuffer<double> owned(roots);
    return std::vector<double>(roots, roots + count);
}

} // namespace datamunge::algebra
