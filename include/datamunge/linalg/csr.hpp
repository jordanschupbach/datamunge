#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>

#include <datamunge/linalg/sparse_coo.hpp>

namespace datamunge {
namespace linalg {

// ============================================================
// Compressed Sparse Row (CSR)
//
// row_ptr[i]..row_ptr[i+1] is the half-open range of entries for row i.
// col_idx and values are in row-major order; within each row, entries are
// column-sorted (guaranteed when built from a compressed COO).
//
// Strengths: sequential inner-loop reads for SpMV, row slicing in O(1),
//   direct compatibility with MKL, cuSPARSE, and most iterative solver libs.
// ============================================================

template <typename T = double>
struct SparseCSR {
    using value_type = T;

    std::size_t              nrows{}, ncols{};
    std::vector<std::size_t> row_ptr;  // size nrows+1
    std::vector<std::size_t> col_idx;  // size nnz
    std::vector<T>           values;   // size nnz

    std::size_t rows() const { return nrows; }
    std::size_t cols() const { return ncols; }
    std::size_t nnz()  const { return values.size(); }

    // y = A * x
    void spmv(const std::vector<T>& x, std::vector<T>& y) const {
        if constexpr (sparse_detail::has_c<T>) {
            if (y.size() == nrows && &x != &y && &values != &y) {
                sparse_detail::spmv(c_view(), x.data(), y.data());
                return;
            }
        }
        // Every ordinary output row is assigned below; aliased/oversized
        // buffers retain the original zero-and-accumulate behavior.
        if (y.size() != nrows || &x == &y || &values == &y ||
            static_cast<const void*>(&y) == static_cast<const void*>(&col_idx) ||
            static_cast<const void*>(&y) == static_cast<const void*>(&row_ptr)) {
            std::fill(y.begin(), y.end(), T{0});
            for (std::size_t i = 0; i < nrows; ++i)
                for (std::size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
                    y[i] += values[k] * x[col_idx[k]];
            return;
        }
        for (std::size_t i = 0; i < nrows; ++i) {
            T sum = T{0};
            for (std::size_t k = row_ptr[i]; k < row_ptr[i + 1]; ++k)
                sum += values[k] * x[col_idx[k]];
            y[i] = sum;
        }
    }

    std::vector<T> spmv(const std::vector<T>& x) const {
        std::vector<T> y(nrows, T{0});
        spmv(x, y);
        return y;
    }
    /// @brief C view (double and float only).
    /// @return The view; valid while the vectors are unchanged.
    auto c_view() const {
        return typename sparse_detail::views<T>::csr{nrows, ncols, values.size(), row_ptr.data(), col_idx.data(), values.data()};
    }
};

// ============================================================
// Conversions
// ============================================================

/// COO → CSR.  Requires coo.is_compressed() (sorted, no zeros, no duplicates).
template <typename T>
SparseCSR<T> to_csr(const SparseCOO<T>& coo) {
    assert(coo.is_compressed() && "to_csr: call compress() first");
    SparseCSR<T> out;
    out.nrows   = coo.rows();
    out.ncols   = coo.cols();
    out.col_idx = coo.col_indices();
    out.values  = coo.values();

    out.row_ptr.assign(coo.rows() + 1, 0);
    datamunge_linalg_csr_row_ptr_from_coo(coo.row_indices().data(), coo.nnz(), coo.rows(), out.row_ptr.data());

    return out;
}

/// CSR → COO.  Output is already row-sorted and compressed.
template <typename T>
SparseCOO<T> to_coo(const SparseCSR<T>& csr) {
    SparseCOO<T> out(csr.nrows, csr.ncols, csr.nnz());
    if constexpr (sparse_detail::has_c<T>) {
        std::vector<std::size_t> r(csr.nnz()), c(csr.nnz());
        std::vector<T> v(csr.nnz());
        sparse_detail::to_coo(csr.c_view(), r.data(), c.data(), v.data());
        out.set_batch(r, c, v);
        out.compress();
        return out;
    }
    for (std::size_t i = 0; i < csr.nrows; ++i)
        for (std::size_t k = csr.row_ptr[i]; k < csr.row_ptr[i + 1]; ++k)
            out.set(i, csr.col_idx[k], csr.values[k]);
    out.compress();
    return out;
}

} // namespace linalg
} // namespace datamunge
