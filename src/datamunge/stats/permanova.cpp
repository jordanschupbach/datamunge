/// @file permanova.cpp
/// @brief C++ API over the C implementation (datamunge/stats/permanova.h).
#include <datamunge/stats/permanova.h>
#include <datamunge/stats/permanova.hpp>

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::stats {
namespace {

/// @brief Dense matrix alias.
using Matrix = linalg::DenseMatrix<double>;

/// @brief Read-only C view of a dense matrix.
/// @param m Matrix.
/// @return Row-major view.
datamunge_cmat_f64 view(const Matrix& m) { return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols()); }

/// @brief Copies a row-major C array into a dense matrix.
/// @param data Values.
/// @param rows Rows.
/// @param cols Columns.
/// @return The matrix.
Matrix matrix(const double* data, std::size_t rows, std::size_t cols) {
  Matrix m(rows, cols, 0.0);
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < cols; ++j) m(i, j) = data[i * cols + j];
  return m;
}

/// @brief Borrowed text views of strings.
/// @param s Strings.
/// @return Views.
std::vector<datamunge_text> texts(const std::vector<std::string>& s) {
  std::vector<datamunge_text> t;
  t.reserve(s.size());
  for (const auto& x : s) t.push_back({x.data(), x.size()});
  return t;
}

/// @brief Row pointers and sizes of explicit permutations.
struct Rows {
  std::vector<const std::size_t*> rows; ///< Row pointers.
  std::vector<std::size_t> sizes;       ///< Row lengths.
  /// @brief Borrows @p m.
  /// @param m Permutation rows.
  explicit Rows(const std::vector<std::vector<std::size_t>>& m) {
    for (const auto& r : m) rows.push_back(r.data()), sizes.push_back(r.size());
  }
  /// @brief C view.
  /// @return The rows.
  datamunge_stats_PermutationRows c() const { return {rows.data(), sizes.data(), rows.size()}; }
};

} // namespace

linalg::DenseMatrix<double> bray_curtis_distances(const linalg::DenseMatrix<double>& x) {
  const std::size_t n = x.rows();
  std::vector<double> d(n * n);
  base::check(datamunge_stats_bray_curtis_distances(view(x), d.data()));
  return matrix(d.data(), n, n);
}

PermanovaTerm factor_term(const std::string& name, const std::vector<std::string>& labels) {
  const auto t = texts(labels);
  double* columns = nullptr;
  std::size_t cols = 0;
  base::check(datamunge_stats_factor_term_columns(t.data(), t.size(), &columns, &cols));
  struct Owner {
    double* p;
    ~Owner() { datamunge_free(p); }
  } owner{columns};
  return {name, matrix(columns, labels.size(), cols)};
}

PermanovaTerm numeric_term(const std::string& name, const std::vector<double>& values) {
  return {name, Matrix(values.size(), 1, values)};
}

PermanovaTerm interaction_term(const std::string& name, const PermanovaTerm& a, const PermanovaTerm& b) {
  const std::size_t rows = a.columns.rows(), cols = a.columns.cols() * b.columns.cols();
  std::vector<double> m(a.columns.rows() == b.columns.rows() ? rows * cols : 0);
  base::check(datamunge_stats_interaction_columns(view(a.columns), view(b.columns), m.data()));
  return {name, matrix(m.data(), rows, cols)};
}

Permanova permanova(const linalg::DenseMatrix<double>& distances, const std::vector<PermanovaTerm>& terms,
                    const PermanovaOptions& options) {
  std::vector<datamunge_stats_PermanovaTerm> c_terms;
  c_terms.reserve(terms.size());
  for (const auto& t : terms) c_terms.push_back({{t.name.data(), t.name.size()}, view(t.columns)});
  const Rows rows(options.permutation_matrix);
  const datamunge_stats_PermanovaOptions c{static_cast<datamunge_stats_PermanovaBy>(options.by),
                                           options.permutations,
                                           options.seed,
                                           options.strata.data(),
                                           options.strata.size(),
                                           rows.c()};
  struct Owner {
    datamunge_stats_Permanova p{};
    ~Owner() { datamunge_stats_Permanova_clear(&p); }
  } owner;
  base::check(datamunge_stats_permanova(view(distances), c_terms.data(), c_terms.size(), &c, &owner.p));
  Permanova out;
  out.permutations = owner.p.permutations;
  for (std::size_t k = 0; k < owner.p.row_count; ++k) {
    const auto& r = owner.p.rows[k];
    out.rows.push_back({std::string(r.term.data, r.term.size), r.df, r.sum_of_squares, r.r_squared, r.f, r.p_value});
  }
  return out;
}

Dispersion dispersion_test(const linalg::DenseMatrix<double>& distances, const std::vector<std::string>& groups,
                           const DispersionOptions& options) {
  const auto t = texts(groups);
  const Rows rows(options.permutation_matrix);
  const datamunge_stats_DispersionOptions c{static_cast<datamunge_stats_DispersionCenter>(options.center),
                                            options.bias_adjust, options.permutations, options.seed, rows.c()};
  struct Owner {
    datamunge_stats_Dispersion d{};
    ~Owner() { datamunge_stats_Dispersion_clear(&d); }
  } owner;
  base::check(datamunge_stats_dispersion_test(view(distances), t.data(), t.size(), &c, &owner.d));
  const auto& d = owner.d;
  Dispersion out;
  for (std::size_t g = 0; g < d.group_count; ++g) out.groups.push_back(groups[d.group_rows[g]]);
  out.distances.assign(d.distances, d.distances + d.n);
  out.group_mean_distances.assign(d.group_mean_distances, d.group_mean_distances + d.group_count);
  out.eigenvalues.assign(d.eigenvalues, d.eigenvalues + d.axis_count);
  out.coordinates = matrix(d.coordinates, d.n, d.axis_count);
  out.df_groups = d.df_groups;
  out.df_residual = d.df_residual;
  out.sum_sq_groups = d.sum_sq_groups;
  out.sum_sq_residual = d.sum_sq_residual;
  out.f = d.f;
  out.parametric_p_value = d.parametric_p_value;
  out.permutation_p_value = d.permutation_p_value;
  out.permutations = d.permutations;
  return out;
}

} // namespace datamunge::stats
