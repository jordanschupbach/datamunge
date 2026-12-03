/// @file matrix.cpp
/// @brief The Mat facade over the C kernels of datamunge/linalg/matrix.h.

#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/matrix.h>
#include <datamunge/linalg/matrix.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <optional>
#include <type_traits>

namespace datamunge::linalg::matrix_detail {

namespace {

/// @brief The C kernels and view types for element type T.
template <class T>
struct C;
/// @brief Specializes C<TYPE> for suffix S.
#define DATAMUNGE_MATRIX_C(TYPE, S)                                                          \
  template <>                                                                                \
  struct C<TYPE> {                                                                           \
    using csr  = datamunge_linalg_SparseCSR_##S;                                             \
    using cmat = datamunge_cmat_##S;                                                         \
    using mat  = datamunge_mat_##S;                                                          \
    static constexpr auto coefficient           = &datamunge_linalg_csr_coefficient_##S;      \
    static constexpr auto to_dense              = &datamunge_linalg_SparseCSR_to_dense_##S;   \
    static constexpr auto to_csr_count          = &datamunge_linalg_dense_to_csr_count_##S;   \
    static constexpr auto to_csr                = &datamunge_linalg_dense_to_csr_##S;         \
    static constexpr auto transpose             = &datamunge_linalg_SparseCSR_transpose_##S;  \
    static constexpr auto multiply_dense        = &datamunge_linalg_matrix_multiply_dense_##S; \
    static constexpr auto multiply_sparse_dense = &datamunge_linalg_matrix_multiply_sparse_dense_##S; \
    static constexpr auto multiply_dense_sparse = &datamunge_linalg_matrix_multiply_dense_sparse_##S; \
    static constexpr auto multiply_sparse       = &datamunge_linalg_SparseCSR_multiply_##S;   \
    static constexpr auto solve_system          = &datamunge_linalg_matrix_solve_system_##S;  \
    static constexpr auto integer_power         = &datamunge_linalg_matrix_integer_power_##S; \
    static constexpr auto real_power            = &datamunge_linalg_matrix_real_power_##S;    \
  }
DATAMUNGE_MATRIX_C(double, f64);
DATAMUNGE_MATRIX_C(float, f32);
DATAMUNGE_MATRIX_C(long double, ld);
#undef DATAMUNGE_MATRIX_C

/// @brief C view of CSR storage.
template <class T>
typename C<T>::csr csr_view(const SparseCSR<T>& s) {
  return {s.nrows, s.ncols, s.values.size(), s.row_ptr.data(), s.col_idx.data(), s.values.data()};
}

/// @brief Read-only row-major view of dense storage.
template <class T>
typename C<T>::cmat cview(const DenseMatrix<T>& m) {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Mutable row-major view of dense storage.
template <class T>
typename C<T>::mat view(DenseMatrix<T>& m) {
  return {m.data().data(), m.rows(), m.cols(), static_cast<std::ptrdiff_t>(m.cols()), 1};
}

/// @brief Shape of a (possibly transposed) operand's product with another.
template <class A, class B>
DenseMatrix<typename A::value_type> product_storage(const A& a, bool ta, const B& b, bool tb) {
  return dense_zeros<typename A::value_type>(ta ? a.cols() : a.rows(), tb ? b.rows() : b.cols());
}

} // namespace

template<class T>
void validate_csr(const SparseCSR<T>& s) {
  base::check(datamunge_linalg_csr_validate(s.nrows, s.ncols, s.row_ptr.data(), s.row_ptr.size(), s.col_idx.data(),
                                            s.col_idx.size(), s.values.size()));
}

template<class T>
T sparse_coefficient(const SparseCSR<T>& s, std::size_t row, std::size_t col) {
  return C<T>::coefficient(csr_view(s), row, col);
}

template<class T>
void sparse_set(SparseCSR<T>& s, std::size_t row, std::size_t col, T value) {
  auto        updated = s;
  std::size_t offset  = 0;
  const bool  present = datamunge_linalg_csr_find(updated.row_ptr.data(), updated.col_idx.data(), row, col, &offset) != 0;
  if (present && value != 0)
    updated.values[offset] = value;
  else if (present) {
    updated.col_idx.erase(updated.col_idx.begin() + static_cast<std::ptrdiff_t>(offset));
    updated.values.erase(updated.values.begin() + static_cast<std::ptrdiff_t>(offset));
    for (std::size_t i = row + 1; i < updated.row_ptr.size(); ++i)
      --updated.row_ptr[i];
  } else if (value != 0) {
    updated.col_idx.insert(updated.col_idx.begin() + static_cast<std::ptrdiff_t>(offset), col);
    updated.values.insert(updated.values.begin() + static_cast<std::ptrdiff_t>(offset), value);
    for (std::size_t i = row + 1; i < updated.row_ptr.size(); ++i)
      ++updated.row_ptr[i];
  }
  s = std::move(updated);
}

template<class T>
DenseMatrix<T> dense_zeros(std::size_t rows, std::size_t cols) {
  if (cols && rows > std::numeric_limits<std::size_t>::max() / cols)
    throw std::length_error("Mat: matrix dimensions overflow");
  return DenseMatrix<T>(rows, cols);
}

template<class T>
DenseMatrix<T> dense_storage(const SparseFacade<T>& a) {
  auto result = dense_zeros<T>(a.rows(), a.cols());
  base::check(C<T>::to_dense(csr_view(a.storage()), view(result)));
  return result;
}

template<class T>
SparseCSR<T> sparse_storage(const DenseFacade<T>& a) {
  SparseCSR<T> result;
  result.nrows      = a.rows();
  result.ncols      = a.cols();
  const auto nnz    = C<T>::to_csr_count(cview(a.storage()));
  result.row_ptr.resize(a.rows() + 1);
  result.col_idx.resize(nnz);
  result.values.resize(nnz);
  C<T>::to_csr(cview(a.storage()), result.row_ptr.data(), result.col_idx.data(), result.values.data());
  return result;
}

template<class T>
DenseFacade<T> transposed(const DenseFacade<T>& a) {
  return DenseFacade<T>(a.storage().transpose());
}

template<class T>
SparseFacade<T> transposed(const SparseFacade<T>& a) {
  if (a.cols() == std::numeric_limits<std::size_t>::max())
    throw std::length_error("SpMat transpose: too many rows");
  SparseCSR<T> result;
  result.nrows = a.cols();
  result.ncols = a.rows();
  result.row_ptr.assign(result.nrows + 1, 0);
  result.col_idx.resize(a.nnz());
  result.values.resize(a.nnz());
  base::check(C<T>::transpose(csr_view(a.storage()), result.row_ptr.data(), result.col_idx.data(),
                              result.values.data()));
  return SparseFacade<T>(std::move(result));
}

template<class T>
DenseFacade<T> multiply(const DenseFacade<T>& a, bool ta, const DenseFacade<T>& b, bool tb) {
  auto result = product_storage(a, ta, b, tb);
  base::check(C<T>::multiply_dense(cview(a.storage()), ta, cview(b.storage()), tb, view(result)));
  return DenseFacade<T>(std::move(result));
}

template<class T>
DenseFacade<T> multiply(const SparseFacade<T>& a, bool ta, const DenseFacade<T>& b, bool tb) {
  auto result = product_storage(a, ta, b, tb);
  base::check(C<T>::multiply_sparse_dense(csr_view(a.storage()), ta, cview(b.storage()), tb, view(result)));
  return DenseFacade<T>(std::move(result));
}

template<class T>
DenseFacade<T> multiply(const DenseFacade<T>& a, bool ta, const SparseFacade<T>& b, bool tb) {
  auto result = product_storage(a, ta, b, tb);
  base::check(C<T>::multiply_dense_sparse(cview(a.storage()), ta, csr_view(b.storage()), tb, view(result)));
  return DenseFacade<T>(std::move(result));
}

template<class T>
SparseFacade<T> multiply(const SparseFacade<T>& a, bool ta, const SparseFacade<T>& b, bool tb) {
  // Only CSR transposes need materialising: dense kernels consume a logical transpose directly.
  std::optional<SparseFacade<T>> at, bt;
  if (ta)
    at = transposed(a);
  if (tb)
    bt = transposed(b);
  const auto&  left  = ta ? at->storage() : a.storage();
  const auto&  right = tb ? bt->storage() : b.storage();
  SparseCSR<T> result;
  result.nrows = left.rows();
  result.ncols = right.cols();
  result.row_ptr.resize(left.rows() + 1);
  std::size_t* cols   = nullptr;
  T*           values = nullptr;
  std::size_t  nnz    = 0;
  base::check(C<T>::multiply_sparse(csr_view(left), csr_view(right), result.row_ptr.data(), &cols, &values, &nnz));
  result.col_idx.assign(cols, cols + nnz);
  result.values.assign(values, values + nnz);
  datamunge_free(cols);
  datamunge_free(values);
  return SparseFacade<T>(std::move(result));
}

template<class T>
DenseFacade<T> identity(std::size_t n) {
  return DenseFacade<T>(DenseMatrix<T>::identity(n));
}

template<class T>
DenseFacade<T> solve_system(const DenseFacade<T>& a, const DenseFacade<T>& b) {
  auto x = dense_zeros<T>(a.rows() == a.cols() ? a.rows() : a.cols(), b.cols());
  base::check(C<T>::solve_system(cview(a.storage()), cview(b.storage()), view(x)));
  return DenseFacade<T>(std::move(x));
}

/// @brief Explicit supported-scalar instantiation of the validate_csr backend kernel.
template void validate_csr(const SparseCSR<float>&);
/// @brief Explicit supported-scalar instantiation of the sparse_coefficient backend kernel.
template float sparse_coefficient(const SparseCSR<float>&, std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the sparse_set backend kernel.
template void sparse_set(SparseCSR<float>&, std::size_t, std::size_t, float);
/// @brief Explicit supported-scalar instantiation of the dense_zeros backend kernel.
template DenseMatrix<float> dense_zeros(std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the dense_storage backend kernel.
template DenseMatrix<float> dense_storage(const SparseFacade<float>&);
/// @brief Explicit supported-scalar instantiation of the sparse_storage backend kernel.
template SparseCSR<float> sparse_storage(const DenseFacade<float>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template DenseFacade<float> transposed(const DenseFacade<float>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template SparseFacade<float> transposed(const SparseFacade<float>&);
/// @brief Explicit supported-scalar instantiation of the identity backend kernel.
template DenseFacade<float> identity(std::size_t);
/// @brief Explicit supported-scalar instantiation of the solve_system backend kernel.
template DenseFacade<float> solve_system(const DenseFacade<float>&, const DenseFacade<float>&);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<float>
multiply(const DenseFacade<float>&, bool, const DenseFacade<float>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<float>
multiply(const SparseFacade<float>&, bool, const DenseFacade<float>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<float>
multiply(const DenseFacade<float>&, bool, const SparseFacade<float>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template SparseFacade<float>
multiply(const SparseFacade<float>&, bool, const SparseFacade<float>&, bool);
/// @brief Explicit supported-scalar instantiation of the validate_csr backend kernel.
template void validate_csr(const SparseCSR<double>&);
/// @brief Explicit supported-scalar instantiation of the sparse_coefficient backend kernel.
template double sparse_coefficient(const SparseCSR<double>&, std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the sparse_set backend kernel.
template void sparse_set(SparseCSR<double>&, std::size_t, std::size_t, double);
/// @brief Explicit supported-scalar instantiation of the dense_zeros backend kernel.
template DenseMatrix<double> dense_zeros(std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the dense_storage backend kernel.
template DenseMatrix<double> dense_storage(const SparseFacade<double>&);
/// @brief Explicit supported-scalar instantiation of the sparse_storage backend kernel.
template SparseCSR<double> sparse_storage(const DenseFacade<double>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template DenseFacade<double> transposed(const DenseFacade<double>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template SparseFacade<double> transposed(const SparseFacade<double>&);
/// @brief Explicit supported-scalar instantiation of the identity backend kernel.
template DenseFacade<double> identity(std::size_t);
/// @brief Explicit supported-scalar instantiation of the solve_system backend kernel.
template DenseFacade<double> solve_system(const DenseFacade<double>&, const DenseFacade<double>&);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<double>
multiply(const DenseFacade<double>&, bool, const DenseFacade<double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<double>
multiply(const SparseFacade<double>&, bool, const DenseFacade<double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<double>
multiply(const DenseFacade<double>&, bool, const SparseFacade<double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template SparseFacade<double>
multiply(const SparseFacade<double>&, bool, const SparseFacade<double>&, bool);
/// @brief Explicit supported-scalar instantiation of the validate_csr backend kernel.
template void validate_csr(const SparseCSR<long double>&);
/// @brief Explicit supported-scalar instantiation of the sparse_coefficient backend kernel.
template long double sparse_coefficient(const SparseCSR<long double>&, std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the sparse_set backend kernel.
template void sparse_set(SparseCSR<long double>&, std::size_t, std::size_t, long double);
/// @brief Explicit supported-scalar instantiation of the dense_zeros backend kernel.
template DenseMatrix<long double> dense_zeros(std::size_t, std::size_t);
/// @brief Explicit supported-scalar instantiation of the dense_storage backend kernel.
template DenseMatrix<long double> dense_storage(const SparseFacade<long double>&);
/// @brief Explicit supported-scalar instantiation of the sparse_storage backend kernel.
template SparseCSR<long double> sparse_storage(const DenseFacade<long double>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template DenseFacade<long double> transposed(const DenseFacade<long double>&);
/// @brief Explicit supported-scalar instantiation of the transposed backend kernel.
template SparseFacade<long double> transposed(const SparseFacade<long double>&);
/// @brief Explicit supported-scalar instantiation of the identity backend kernel.
template DenseFacade<long double> identity(std::size_t);
/// @brief Explicit supported-scalar instantiation of the solve_system backend kernel.
template DenseFacade<long double> solve_system(
    const DenseFacade<long double>&,
    const DenseFacade<long double>&);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<long double>
multiply(const DenseFacade<long double>&, bool, const DenseFacade<long double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<long double>
multiply(const SparseFacade<long double>&, bool, const DenseFacade<long double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template DenseFacade<long double>
multiply(const DenseFacade<long double>&, bool, const SparseFacade<long double>&, bool);
/// @brief Explicit supported-scalar instantiation of the native matrix product kernel.
template SparseFacade<long double>
multiply(const SparseFacade<long double>&, bool, const SparseFacade<long double>&, bool);

} // namespace datamunge::linalg::matrix_detail

namespace datamunge {

template<bool S, class T>
BasicMat<S, T>::BasicMat(std::size_t rows, std::size_t cols) {
  if constexpr (S) {
    if (rows == std::numeric_limits<std::size_t>::max())
      throw std::length_error("SpMat: too many rows");
    storage_.nrows = rows;
    storage_.ncols = cols;
    storage_.row_ptr.assign(rows + 1, 0);
  } else
    storage_ = linalg::matrix_detail::dense_zeros<T>(rows, cols);
}

template<bool S, class T>
BasicMat<S, T>::BasicMat(std::initializer_list<std::initializer_list<T>> rows)
    : BasicMat(rows.size(), rows.size() ? rows.begin()->size() : 0) {
  std::size_t i = 0;
  for (const auto& row : rows) {
    if (row.size() != cols())
      throw std::invalid_argument("Mat: initializer rows must have equal length");
    std::size_t j = 0;
    for (const T value : row) {
      if constexpr (S) {
        if (value != 0) {
          storage_.col_idx.push_back(j);
          storage_.values.push_back(value);
        }
      } else
        storage_(i, j) = value;
      ++j;
    }
    if constexpr (S)
      storage_.row_ptr[i + 1] = storage_.nnz();
    ++i;
  }
}

template<bool S, class T>
std::size_t BasicMat<S, T>::nnz() const {
  if constexpr (S)
    return storage_.nnz();
  else
    return linalg::matrix_detail::C<T>::to_csr_count(linalg::matrix_detail::cview(storage_));
}

template<bool S, class T>
T BasicMat<S, T>::operator()(std::size_t row, std::size_t col) const {
  if (row >= rows() || col >= cols())
    throw std::out_of_range("Mat: coefficient index out of range");
  if constexpr (S)
    return linalg::matrix_detail::sparse_coefficient(storage_, row, col);
  else
    return storage_(row, col);
}

template<bool S, class T>
void BasicMat<S, T>::set(std::size_t row, std::size_t col, T value) {
  if (row >= rows() || col >= cols())
    throw std::out_of_range("Mat::set: coefficient index out of range");
  if constexpr (S)
    linalg::matrix_detail::sparse_set(storage_, row, col, value);
  else
    storage_(row, col) = value;
}

template class BasicMat<false, float>;
template class BasicMat<true, float>;
template class BasicMat<false, double>;
template class BasicMat<true, double>;
template class BasicMat<false, long double>;
template class BasicMat<true, long double>;

} // namespace datamunge

namespace datamunge::linalg::matrix_detail {

template<class T>
DenseFacade<T> integer_power(DenseFacade<T> matrix, std::uintmax_t magnitude, bool negative) {
  auto result = dense_zeros<T>(matrix.rows(), matrix.rows());
  base::check(C<T>::integer_power(cview(matrix.storage()), magnitude, negative, view(result)));
  return DenseFacade<T>(std::move(result));
}

template<class T>
DenseFacade<T> real_power(const DenseFacade<T>& matrix, long double exponent) {
  auto result = dense_zeros<T>(matrix.rows(), matrix.rows());
  base::check(C<T>::real_power(cview(matrix.storage()), exponent, view(result)));
  return DenseFacade<T>(std::move(result));
}

/// @brief Instantiate checked binary powers for float matrices.
template DenseFacade<float> integer_power(DenseFacade<float>, std::uintmax_t, bool);
/// @brief Instantiate checked binary powers for double matrices.
template DenseFacade<double> integer_power(DenseFacade<double>, std::uintmax_t, bool);
/// @brief Instantiate checked binary powers for long double matrices.
template DenseFacade<long double> integer_power(DenseFacade<long double>, std::uintmax_t, bool);
/// @brief Instantiate real principal powers for float matrices.
template DenseFacade<float> real_power(const DenseFacade<float>&, long double);
/// @brief Instantiate real principal powers for double matrices.
template DenseFacade<double> real_power(const DenseFacade<double>&, long double);
/// @brief Instantiate real principal powers for long double matrices.
template DenseFacade<long double> real_power(const DenseFacade<long double>&, long double);

} // namespace datamunge::linalg::matrix_detail
