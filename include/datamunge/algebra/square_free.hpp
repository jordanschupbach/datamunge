#pragma once

#include <datamunge/algebra/poly_gcd.hpp>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/square_free.h>
#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::algebra {

/// @brief One factor of a square-free decomposition: `factor` (itself square-free, i.e. no
///        repeated roots) appears with multiplicity `multiplicity` in the original polynomial.
struct SquareFreeFactor {
    Polynomial factor;
    int multiplicity = 0;
};

/// @brief Yun's algorithm: factors p (char-0 coefficients, doubles here) into square-free
///        pieces, each paired with its multiplicity, such that p equals the product of
///        `factor_i ^ multiplicity_i` up to an overall constant. Each returned `factor` is
///        itself square-free (no repeated roots) and the `multiplicity`-i factors are pairwise
///        coprime.
[[nodiscard]] inline std::vector<SquareFreeFactor> square_free_factorization(const Polynomial& p) {
    datamunge_algebra_SquareFreeFactor* c     = nullptr;
    std::size_t                         count = 0;
    base::check(datamunge_algebra_square_free_factorization(p.coefficients().data(), p.coefficients().size(), &c,
                                                            &count));
    struct Release {
        datamunge_algebra_SquareFreeFactor* c;
        std::size_t                         n;
        ~Release() { datamunge_algebra_SquareFreeFactor_free_array(c, n); }
    } release{c, count};
    std::vector<SquareFreeFactor> factors;
    factors.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        std::vector<double> coeffs(c[k].factor_size);
        for (std::size_t i = 0; i < coeffs.size(); ++i) coeffs[i] = c[k].factor[i];
        factors.push_back({Polynomial(std::move(coeffs)), c[k].multiplicity});
    }
    return factors;
}

} // namespace datamunge::algebra
