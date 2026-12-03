/// @file embedding_quality.cpp
/// @brief C++ wrappers over the C embedding-quality measures (datamunge/stats/embedding_quality.h).

#include <datamunge/stats/embedding_quality.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/embedding_quality.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief Helpers private to this file.
namespace {

/// @brief C view of a row-major matrix.
/// @param A  Matrix.
/// @return Borrowed view.
datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& A) {
    return {A.data().data(), A.rows(), A.cols(), static_cast<std::ptrdiff_t>(A.cols()), 1};
}

/// @brief T(k) of @p near against ranks in @p far (C kernel).
/// @param far  Space whose ranks are used.
/// @param near  Space whose k nearest neighbours are checked.
/// @param k  Neighbourhood size.
/// @return The measure.
double rank_penalty(const linalg::DenseMatrix<double>& far, const linalg::DenseMatrix<double>& near, std::size_t k) {
    double out = 0.0;
    base::check(datamunge_stats_trustworthiness(cview(far), cview(near), k, &out));
    return out;
}

/// @brief The numeric @p columns of @p data as a matrix, one row per row.
/// @param data  Data frame.
/// @param columns  Column names.
/// @return n x columns.size() matrix.
/// @throws std::invalid_argument  If a column is missing, not numeric or has a null.
linalg::DenseMatrix<double> column_matrix(const dstruct::DataFrame& data, const std::vector<std::string>& columns) {
    if (columns.empty()) throw std::invalid_argument("trustworthiness: no columns");
    linalg::DenseMatrix<double> X(data.nrows(), columns.size(), 0.0);
    for (std::size_t j = 0; j < columns.size(); ++j) {
        if (!data.has_column(columns[j])) throw std::invalid_argument("trustworthiness: column '" + columns[j] + "' not found");
        if (data.column_type(columns[j]) != dstruct::DataFrame::ColumnType::Numeric)
            throw std::invalid_argument("trustworthiness: column '" + columns[j] + "' must be numeric");
        for (std::size_t i = 0; i < data.nrows(); ++i) {
            if (data.is_null(columns[j], i))
                throw std::invalid_argument("trustworthiness: column '" + columns[j] + "' has a null");
            X(i, j) = data.double_at(columns[j], i);
        }
    }
    return X;
}

} // namespace

double trustworthiness(const dstruct::DataFrame& data, const std::vector<std::string>& columns,
                       const linalg::DenseMatrix<double>& embedding, std::size_t k) {
    return rank_penalty(column_matrix(data, columns), embedding, k);
}

double continuity(const dstruct::DataFrame& data, const std::vector<std::string>& columns,
                  const linalg::DenseMatrix<double>& embedding, std::size_t k) {
    return rank_penalty(embedding, column_matrix(data, columns), k);
}

double trustworthiness(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding,
                       std::size_t k) {
    return rank_penalty(data, embedding, k);
}

double continuity(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding,
                  std::size_t k) {
    return rank_penalty(embedding, data, k);
}

linalg::DenseMatrix<double> co_ranking_matrix(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding) {
    const std::size_t n = data.rows();
    if (embedding.rows() != n || n < 2) base::check(datamunge_stats_co_ranking_matrix(cview(data), cview(embedding), nullptr));
    linalg::DenseMatrix<double> Q(n - 1, n - 1);
    base::check(datamunge_stats_co_ranking_matrix(cview(data), cview(embedding), Q.data().data()));
    return Q;
}

NeighbourhoodQuality neighbourhood_quality(const linalg::DenseMatrix<double>& data, const linalg::DenseMatrix<double>& embedding, std::size_t max_k) {
    const std::size_t n = data.rows();
    const bool ok = !(max_k < 1 || 2 * max_k >= n);
    NeighbourhoodQuality out;
    out.trustworthiness.resize(ok ? max_k : 0);
    out.continuity.resize(ok ? max_k : 0);
    out.q_nx.resize(ok ? max_k : 0);
    base::check(datamunge_stats_neighbourhood_quality(cview(data), cview(embedding), max_k, out.trustworthiness.data(),
                                                      out.continuity.data(), out.q_nx.data()));
    for (std::size_t k = 1; k <= max_k; ++k) out.k.push_back(k);
    return out;
}

} // namespace datamunge::stats
