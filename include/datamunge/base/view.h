/** @file view.h
 *  @brief Borrowed, strided views of caller-owned numeric arrays.
 *
 *  Vectors and matrices cross the C API as views: a data pointer plus extents and strides
 *  (in elements, so negative and zero strides work). They never own memory, which lets
 *  bindings pass NumPy/R/Julia buffers without copying. Each element type has a mutable view
 *  (`datamunge_vec_f64`, `datamunge_mat_f64`) and a read-only one (`datamunge_cvec_f64`,
 *  `datamunge_cmat_f64`), plus inline constructors and accessors.
 *
 *  Element type suffixes: f64 double, f32 float, ld long double, i64 int64_t, i32 int32_t,
 *  u8 uint8_t, sz size_t.
 */
#ifndef DATAMUNGE_BASE_VIEW_H
#define DATAMUNGE_BASE_VIEW_H

#include <stddef.h>
#include <stdint.h>

#include "export.h"

DATAMUNGE_C_BEGIN

/* clang-format off */
/** @brief Declares the vector/matrix views and helpers for one element type. */
#define DATAMUNGE_DECLARE_VIEWS(T, S)                                                            \
  /** @brief Mutable strided vector of T. */                                                    \
  typedef struct datamunge_vec_##S { T* data; size_t size; ptrdiff_t stride; } datamunge_vec_##S; \
  /** @brief Read-only strided vector of T. */                                                  \
  typedef struct datamunge_cvec_##S { const T* data; size_t size; ptrdiff_t stride; } datamunge_cvec_##S; \
  /** @brief Mutable strided matrix of T (element (i, j) at data[i*row_stride + j*col_stride]). */ \
  typedef struct datamunge_mat_##S {                                                            \
    T* data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride;              \
  } datamunge_mat_##S;                                                                          \
  /** @brief Read-only strided matrix of T. */                                                  \
  typedef struct datamunge_cmat_##S {                                                           \
    const T* data; size_t rows; size_t cols; ptrdiff_t row_stride; ptrdiff_t col_stride;        \
  } datamunge_cmat_##S;                                                                         \
  /** @brief Contiguous vector view of @p size elements. */                                    \
  DATAMUNGE_C_INLINE datamunge_vec_##S datamunge_vec_##S##_of(T* data, size_t size) {          \
    datamunge_vec_##S v; v.data = data; v.size = size; v.stride = 1; return v;                  \
  }                                                                                             \
  /** @brief Contiguous read-only vector view of @p size elements. */                          \
  DATAMUNGE_C_INLINE datamunge_cvec_##S datamunge_cvec_##S##_of(const T* data, size_t size) {  \
    datamunge_cvec_##S v; v.data = data; v.size = size; v.stride = 1; return v;                 \
  }                                                                                             \
  /** @brief Row-major contiguous matrix view. */                                               \
  DATAMUNGE_C_INLINE datamunge_mat_##S datamunge_mat_##S##_of(T* data, size_t rows, size_t cols) { \
    datamunge_mat_##S m; m.data = data; m.rows = rows; m.cols = cols;                           \
    m.row_stride = (ptrdiff_t)cols; m.col_stride = 1; return m;                                 \
  }                                                                                             \
  /** @brief Row-major contiguous read-only matrix view. */                                     \
  DATAMUNGE_C_INLINE datamunge_cmat_##S datamunge_cmat_##S##_of(const T* data, size_t rows, size_t cols) { \
    datamunge_cmat_##S m; m.data = data; m.rows = rows; m.cols = cols;                          \
    m.row_stride = (ptrdiff_t)cols; m.col_stride = 1; return m;                                 \
  }                                                                                             \
  /** @brief Read-only view of a mutable vector. */                                             \
  DATAMUNGE_C_INLINE datamunge_cvec_##S datamunge_vec_##S##_const(datamunge_vec_##S v) {       \
    datamunge_cvec_##S c; c.data = v.data; c.size = v.size; c.stride = v.stride; return c;      \
  }                                                                                             \
  /** @brief Read-only view of a mutable matrix. */                                             \
  DATAMUNGE_C_INLINE datamunge_cmat_##S datamunge_mat_##S##_const(datamunge_mat_##S m) {       \
    datamunge_cmat_##S c; c.data = m.data; c.rows = m.rows; c.cols = m.cols;                    \
    c.row_stride = m.row_stride; c.col_stride = m.col_stride; return c;                         \
  }                                                                                             \
  /** @brief Address of element @p i (no bounds check). */                                      \
  DATAMUNGE_C_INLINE T* datamunge_vec_##S##_at(datamunge_vec_##S v, size_t i) {                \
    return v.data + (ptrdiff_t)i * v.stride;                                                    \
  }                                                                                             \
  /** @brief Element @p i (no bounds check). */                                                 \
  DATAMUNGE_C_INLINE T datamunge_cvec_##S##_get(datamunge_cvec_##S v, size_t i) {              \
    return v.data[(ptrdiff_t)i * v.stride];                                                     \
  }                                                                                             \
  /** @brief Address of element (@p i, @p j) (no bounds check). */                              \
  DATAMUNGE_C_INLINE T* datamunge_mat_##S##_at(datamunge_mat_##S m, size_t i, size_t j) {      \
    return m.data + (ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride;                  \
  }                                                                                             \
  /** @brief Element (@p i, @p j) (no bounds check). */                                         \
  DATAMUNGE_C_INLINE T datamunge_cmat_##S##_get(datamunge_cmat_##S m, size_t i, size_t j) {    \
    return m.data[(ptrdiff_t)i * m.row_stride + (ptrdiff_t)j * m.col_stride];                   \
  }
/* clang-format on */

DATAMUNGE_DECLARE_VIEWS(double, f64)
DATAMUNGE_DECLARE_VIEWS(float, f32)
DATAMUNGE_DECLARE_VIEWS(long double, ld)
DATAMUNGE_DECLARE_VIEWS(int64_t, i64)
DATAMUNGE_DECLARE_VIEWS(int32_t, i32)
DATAMUNGE_DECLARE_VIEWS(uint8_t, u8)
DATAMUNGE_DECLARE_VIEWS(size_t, sz)

DATAMUNGE_C_END

#endif /* DATAMUNGE_BASE_VIEW_H */
