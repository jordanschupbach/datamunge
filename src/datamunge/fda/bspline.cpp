#include <datamunge/fda/bspline.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/fda/bspline.h>

#include <stdexcept>
#include <string>

namespace datamunge::fda {
namespace {

datamunge_fda_BSplineBasisView view_of(const BSplineBasis& b) {
    return {b.degree(), b.knots().data(), b.knots().size(), b.basis_size()};
}

/// Owns the library-allocated arrays of a tensor-product evaluation.
struct PointOwner {
    std::size_t* indices = nullptr;
    double*      values = nullptr;
    std::size_t  count = 0;
    ~PointOwner() {
        datamunge_free(indices);
        datamunge_free(values);
    }
};

} // namespace

BSplineBasis::BSplineBasis() : BSplineBasis(0, {0.0, 1.0}) {}

BSplineBasis::BSplineBasis(std::size_t degree, std::vector<double> knots)
    : degree_(degree), basis_size_(0), knots_(std::move(knots)) {
    base::check(datamunge_fda_bspline_basis_check(degree_, knots_.data(), knots_.size(), &basis_size_));
}

BSplineBasis BSplineBasis::open_uniform(std::size_t degree,
                                        std::size_t basis_size,
                                        double      min_x,
                                        double      max_x) {
    double*     raw = nullptr;
    std::size_t n = 0;
    base::check(datamunge_fda_bspline_open_uniform_knots(degree, basis_size, min_x, max_x, &raw, &n));
    std::vector<double> knots(raw, raw + n);
    datamunge_free(raw);
    return BSplineBasis(degree, std::move(knots));
}

std::pair<double, double> BSplineBasis::domain() const noexcept {
    return {knots_[degree_], knots_[basis_size_]};
}

std::size_t BSplineBasis::find_span(double x) const {
    const auto v = view_of(*this);
    return datamunge_fda_bspline_basis_find_span(&v, x);
}

LocalBSplineEvaluation BSplineBasis::evaluate_point(double x) const {
    const auto v = view_of(*this);
    std::vector<std::size_t> indices(degree_ + 1);
    std::vector<double>      values(degree_ + 1);
    std::size_t              count = 0;
    base::check(datamunge_fda_bspline_basis_evaluate_point(&v, x, indices.data(), values.data(), &count));
    if (count == 0) return {};
    LocalBSplineEvaluation out;
    out.indices.reserve(degree_ + 1);
    out.values.reserve(degree_ + 1);
    out.indices.assign(indices.begin(), indices.begin() + static_cast<std::ptrdiff_t>(count));
    out.values.assign(values.begin(), values.begin() + static_cast<std::ptrdiff_t>(count));
    return out;
}

linalg::SparseCOO<double> BSplineBasis::evaluate(const std::vector<double>& points) const {
    linalg::SparseCOO<double> values(points.size(), basis_size_, points.size() * (degree_ + 1));

    for (std::size_t row = 0; row < points.size(); ++row) {
        const auto local = evaluate_point(points[row]);
        for (std::size_t k = 0; k < local.indices.size(); ++k)
            values.set(row, local.indices[k], local.values[k]);
    }

    values.compress();
    return values;
}

linalg::DenseMatrix<double> BSplineBasis::evaluate_dense(const std::vector<double>& points) const {
    linalg::DenseMatrix<double> values(points.size(), basis_size_, 0.0);

    for (std::size_t row = 0; row < points.size(); ++row) {
        const auto local = evaluate_point(points[row]);
        for (std::size_t k = 0; k < local.indices.size(); ++k)
            values(row, local.indices[k]) = local.values[k];
    }

    return values;
}

BSpline::BSpline(BSplineBasis basis) : BSpline(std::vector<BSplineBasis>{std::move(basis)}) {}

BSpline::BSpline(std::vector<BSplineBasis> bases) : bases_(std::move(bases)) {
    std::vector<std::size_t> sizes(bases_.size());
    for (std::size_t i = 0; i < bases_.size(); ++i) sizes[i] = bases_[i].basis_size();
    strides_.resize(bases_.size());
    base::check(datamunge_fda_bspline_strides(sizes.data(), sizes.size(), strides_.data(), &basis_size_));
}

BSpline BSpline::open_uniform(std::size_t degree, std::size_t basis_size, double min_x, double max_x) {
    return BSpline(BSplineBasis::open_uniform(degree, basis_size, min_x, max_x));
}

BSpline BSpline::open_uniform(std::vector<std::size_t> degrees, std::vector<std::size_t> basis_sizes,
                              std::vector<double> mins, std::vector<double> maxs) {
    if (degrees.empty() || degrees.size() != basis_sizes.size() || degrees.size() != mins.size()
        || degrees.size() != maxs.size())
        throw std::invalid_argument("BSpline::open_uniform: all dimension vectors must be non-empty and equal-sized");
    std::vector<BSplineBasis> bases;
    bases.reserve(degrees.size());
    for (std::size_t i = 0; i < degrees.size(); ++i)
        bases.push_back(BSplineBasis::open_uniform(degrees[i], basis_sizes[i], mins[i], maxs[i]));
    return BSpline(std::move(bases));
}

LocalBSplineEvaluation BSpline::evaluate_point(const std::vector<double>& point) const {
    std::vector<datamunge_fda_BSplineBasisView> views(bases_.size());
    for (std::size_t d = 0; d < bases_.size(); ++d) views[d] = view_of(bases_[d]);
    PointOwner p;
    base::check(datamunge_fda_bspline_evaluate_point(views.data(), strides_.data(), bases_.size(), point.data(),
                                                     point.size(), &p.indices, &p.values, &p.count));
    if (p.count == 0) return {};
    LocalBSplineEvaluation out;
    out.indices.assign(p.indices, p.indices + p.count);
    out.values.assign(p.values, p.values + p.count);
    return out;
}

linalg::SparseCOO<double> BSpline::evaluate(const std::vector<double>& points) const {
    if (dimensions() != 1) throw std::invalid_argument("BSpline::evaluate: scalar points require a one-dimensional basis");
    std::vector<std::vector<double>> rows;
    rows.reserve(points.size());
    for (double x : points) rows.push_back({x});
    return evaluate(rows);
}

linalg::SparseCOO<double> BSpline::evaluate(const std::vector<std::vector<double>>& points) const {
    linalg::SparseCOO<double> values(points.size(), basis_size_);
    for (std::size_t row = 0; row < points.size(); ++row) {
        const auto local = evaluate_point(points[row]);
        for (std::size_t k = 0; k < local.indices.size(); ++k) values.set(row, local.indices[k], local.values[k]);
    }
    values.compress();
    return values;
}

linalg::DenseMatrix<double> BSpline::evaluate_dense(const std::vector<double>& points) const {
    const auto sparse = evaluate(points);
    linalg::DenseMatrix<double> dense(sparse.rows(), sparse.cols(), 0.0);
    for (std::size_t i = 0; i < sparse.nnz(); ++i) dense(sparse.row_indices()[i], sparse.col_indices()[i]) = sparse.values()[i];
    return dense;
}

linalg::DenseMatrix<double> BSpline::evaluate_dense(const std::vector<std::vector<double>>& points) const {
    const auto sparse = evaluate(points);
    linalg::DenseMatrix<double> dense(sparse.rows(), sparse.cols(), 0.0);
    for (std::size_t i = 0; i < sparse.nnz(); ++i) dense(sparse.row_indices()[i], sparse.col_indices()[i]) = sparse.values()[i];
    return dense;
}

} // namespace datamunge::fda
