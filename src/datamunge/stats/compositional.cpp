/// @file compositional.cpp
/// @brief Compositional data analysis wrappers over the C implementation (compositional.h).
#include <datamunge/stats/compositional.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/compositional.hpp>

namespace datamunge::stats {
namespace {
/// @brief Dense matrix alias.
using Matrix = linalg::DenseMatrix<double>;
/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }
} // namespace

linalg::DenseMatrix<double> closure(const linalg::DenseMatrix<double>& x, double total) {
    Matrix out(x.rows(), x.cols(), 0.0);
    base::check(datamunge_stats_closure(view(x), total, out.data().data()));
    return out;
}

linalg::DenseMatrix<double> clr(const linalg::DenseMatrix<double>& x) {
    Matrix z(x.rows(), x.cols(), 0.0);
    base::check(datamunge_stats_clr(view(x), z.data().data()));
    return z;
}

linalg::DenseMatrix<double> clr_inverse(const linalg::DenseMatrix<double>& z) {
    Matrix x(z.rows(), z.cols(), 0.0);
    base::check(datamunge_stats_clr_inverse(view(z), x.data().data()));
    return x;
}

linalg::DenseMatrix<double> alr(const linalg::DenseMatrix<double>& x, std::size_t reference) {
    Matrix z(x.rows(), x.cols() > 0 ? x.cols() - 1 : 0, 0.0);
    base::check(datamunge_stats_alr(view(x), reference, z.data().data()));
    return z;
}

linalg::DenseMatrix<double> alr_inverse(const linalg::DenseMatrix<double>& z, std::size_t reference) {
    Matrix x(z.rows(), z.cols() + 1, 0.0);
    base::check(datamunge_stats_alr_inverse(view(z), reference, x.data().data()));
    return x;
}

linalg::DenseMatrix<double> ilr_basis(std::size_t parts, IlrBasis basis) {
    Matrix v(parts, parts > 0 ? parts - 1 : 0, 0.0);
    base::check(datamunge_stats_ilr_basis(parts, static_cast<datamunge_stats_IlrBasis>(basis), v.data().data()));
    return v;
}

linalg::DenseMatrix<double> balance_basis(const linalg::DenseMatrix<double>& partition) {
    const std::size_t parts = partition.rows();
    Matrix v(parts, parts > 0 ? parts - 1 : 0, 0.0);
    base::check(datamunge_stats_balance_basis(view(partition), v.data().data()));
    return v;
}

linalg::DenseMatrix<double> ilr(const linalg::DenseMatrix<double>& x, const linalg::DenseMatrix<double>& basis) {
    Matrix z(x.rows(), basis.cols(), 0.0);
    base::check(datamunge_stats_ilr(view(x), view(basis), z.data().data()));
    return z;
}

linalg::DenseMatrix<double> ilr(const linalg::DenseMatrix<double>& x) { return ilr(x, ilr_basis(x.cols())); }

linalg::DenseMatrix<double> ilr_inverse(const linalg::DenseMatrix<double>& z,
                                        const linalg::DenseMatrix<double>& basis) {
    Matrix x(z.rows(), basis.rows(), 0.0);
    base::check(datamunge_stats_ilr_inverse(view(z), view(basis), x.data().data()));
    return x;
}

double aitchison_distance(const std::vector<double>& a, const std::vector<double>& b) {
    double out = 0;
    base::check(datamunge_stats_aitchison_distance(a.data(), a.size(), b.data(), b.size(), &out));
    return out;
}

linalg::DenseMatrix<double> aitchison_distances(const linalg::DenseMatrix<double>& x) {
    Matrix d(x.rows(), x.rows(), 0.0);
    base::check(datamunge_stats_aitchison_distances(view(x), d.data().data()));
    return d;
}

std::vector<double> compositional_center(const linalg::DenseMatrix<double>& x) {
    std::vector<double> out(x.cols());
    base::check(datamunge_stats_compositional_center(view(x), out.data()));
    return out;
}

linalg::DenseMatrix<double> variation_matrix(const linalg::DenseMatrix<double>& x) {
    Matrix t(x.cols(), x.cols(), 0.0);
    base::check(datamunge_stats_variation_matrix(view(x), t.data().data()));
    return t;
}

double total_variance(const linalg::DenseMatrix<double>& x) {
    double out = 0;
    base::check(datamunge_stats_total_variance(view(x), &out));
    return out;
}

linalg::DenseMatrix<double> multiplicative_replacement(const linalg::DenseMatrix<double>& x,
                                                       const std::vector<double>& detection_limits,
                                                       double fraction) {
    Matrix out(x.rows(), x.cols(), 0.0);
    base::check(datamunge_stats_multiplicative_replacement(view(x), detection_limits.data(), detection_limits.size(),
                                                           fraction, out.data().data()));
    return out;
}

linalg::DenseMatrix<double> count_zero_replacement(const linalg::DenseMatrix<double>& counts,
                                                   const CountZeroOptions& options) {
    const datamunge_stats_CountZeroOptions c{static_cast<datamunge_stats_CountZeroMethod>(options.method),
                                             options.fraction, options.threshold, options.adjust ? 1 : 0};
    Matrix out(counts.rows(), counts.cols(), 0.0);
    base::check(datamunge_stats_count_zero_replacement(view(counts), &c, out.data().data()));
    return out;
}

} // namespace datamunge::stats
