/// @file functional_pca.cpp
/// @brief C++ wrapper over the C functional principal components (functional_pca.h).
#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/functional_pca.h>
#include <datamunge/fda/functional_pca.hpp>

#include <algorithm>

namespace datamunge::fda {

FunctionalPCAFit functional_pca(const std::vector<double>& grid,
    const linalg::DenseMatrix<double>& curves, std::size_t components) {
    datamunge_fda_FunctionalPCAFit c{};
    base::check(datamunge_fda_functional_pca(grid.data(), grid.size(),
                                             datamunge_cmat_f64_of(curves.data().data(), curves.rows(),
                                                                   curves.cols()),
                                             components, &c));
    /// @brief Releases the C fit when this scope ends.
    struct Release {
        datamunge_fda_FunctionalPCAFit* p; ///< Owned fit.
        ~Release() { datamunge_fda_FunctionalPCAFit_clear(p); }
    } release{&c};
    const auto m = c.grid_size, n = c.curve_count, k = c.components;
    FunctionalPCAFit fit{std::vector<double>(c.mean, c.mean + m), std::vector<double>(c.weights, c.weights + m),
                         linalg::DenseMatrix<double>(m, k), linalg::DenseMatrix<double>(n, k),
                         std::vector<double>(c.eigenvalues, c.eigenvalues + k),
                         std::vector<double>(c.explained_fraction, c.explained_fraction + k), c.rank};
    std::copy(c.eigenfunctions, c.eigenfunctions + m * k, fit.eigenfunctions.data().begin());
    std::copy(c.scores, c.scores + n * k, fit.scores.data().begin());
    return fit;
}

} // namespace datamunge::fda
