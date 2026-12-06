/** @file dense_matrix_impl.h
 *  @brief The dense kernels, written once and instantiated per element type by dense_matrix.c.
 *
 *  Define before including: DM_T (element type), DM_S (suffix), and for floating types
 *  DM_NORMS with DM_SQRT / DM_FABS. Everything is undefined again at the end.
 */
#define DM_CAT_(a, b) a##b
#define DM_CAT(a, b) DM_CAT_(a, b)
#define DM_FN(name) DM_CAT(DM_CAT(datamunge_linalg_dense_, name), DM_CAT(_, DM_S))
#define DM_MAT DM_CAT(datamunge_mat_, DM_S)
#define DM_CMAT DM_CAT(datamunge_cmat_, DM_S)
#define DM_VEC DM_CAT(datamunge_vec_, DM_S)
#define DM_CVEC DM_CAT(datamunge_cvec_, DM_S)
#define DM_AT(m, i, j) ((m).data[(ptrdiff_t)(i) * (m).row_stride + (ptrdiff_t)(j) * (m).col_stride])
#define DM_NAME_(s) #s
#define DM_NAME(s) DM_NAME_(s)

datamunge_status DM_FN(add)(DM_CMAT a, DM_CMAT b, DM_MAT out) {
  if (a.rows != b.rows || a.cols != b.cols || out.rows != a.rows || out.cols != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_add_" DM_NAME(DM_S) ": shape mismatch");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) DM_AT(out, i, j) = (DM_T)(DM_AT(a, i, j) + DM_AT(b, i, j));
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(sub)(DM_CMAT a, DM_CMAT b, DM_MAT out) {
  if (a.rows != b.rows || a.cols != b.cols || out.rows != a.rows || out.cols != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_sub_" DM_NAME(DM_S) ": shape mismatch");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) DM_AT(out, i, j) = (DM_T)(DM_AT(a, i, j) - DM_AT(b, i, j));
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(neg)(DM_CMAT a, DM_MAT out) {
  if (out.rows != a.rows || out.cols != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_neg_" DM_NAME(DM_S) ": shape mismatch");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j)
#ifdef DM_NORMS
      DM_AT(out, i, j) = -DM_AT(a, i, j);
#else
      DM_AT(out, i, j) = (DM_T)((DM_T)0 - DM_AT(a, i, j));
#endif
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(scale)(DM_CMAT a, DM_T s, DM_MAT out) {
  if (out.rows != a.rows || out.cols != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_scale_" DM_NAME(DM_S) ": shape mismatch");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) DM_AT(out, i, j) = (DM_T)(DM_AT(a, i, j) * s);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(matmul)(DM_CMAT a, DM_CMAT b, DM_MAT out) {
  if (a.cols != b.rows || out.rows != a.rows || out.cols != b.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "datamunge_linalg_dense_matmul_" DM_NAME(DM_S) ": inner dimensions or output shape mismatch");
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) DM_AT(out, i, j) = 0;
  /* i-k-j: the inner loop streams along rows of b and out. */
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t k = 0; k < a.cols; ++k) {
      const DM_T aik = DM_AT(a, i, k);
      for (size_t j = 0; j < b.cols; ++j) DM_AT(out, i, j) = (DM_T)(DM_AT(out, i, j) + aik * DM_AT(b, k, j));
    }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(matvec)(DM_CMAT a, DM_CVEC x, DM_VEC y) {
  if (x.size != a.cols || y.size != a.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_matvec_" DM_NAME(DM_S) ": size mismatch");
  for (size_t i = 0; i < a.rows; ++i) {
    DM_T s = 0;
    for (size_t j = 0; j < a.cols; ++j) s = (DM_T)(s + DM_AT(a, i, j) * x.data[(ptrdiff_t)j * x.stride]);
    y.data[(ptrdiff_t)i * y.stride] = s;
  }
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(transpose)(DM_CMAT a, DM_MAT out) {
  if (out.rows != a.cols || out.cols != a.rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "datamunge_linalg_dense_transpose_" DM_NAME(DM_S) ": output must be cols x rows");
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) DM_AT(out, j, i) = DM_AT(a, i, j);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(set_identity)(DM_MAT out) {
  if (out.rows != out.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "datamunge_linalg_dense_set_identity_" DM_NAME(DM_S) ": matrix is not square");
  for (size_t i = 0; i < out.rows; ++i)
    for (size_t j = 0; j < out.cols; ++j) DM_AT(out, i, j) = (DM_T)(i == j);
  return DATAMUNGE_OK;
}

datamunge_status DM_FN(trace)(DM_CMAT a, DM_T* trace) {
  *trace = 0;
  if (a.rows != a.cols)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "datamunge_linalg_dense_trace_" DM_NAME(DM_S) ": matrix is not square");
  DM_T s = 0;
  for (size_t i = 0; i < a.rows; ++i) s = (DM_T)(s + DM_AT(a, i, i));
  *trace = s;
  return DATAMUNGE_OK;
}

#ifdef DM_NORMS
DM_T DM_FN(norm_frobenius)(DM_CMAT a) {
  DM_T s = 0;
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) s += DM_AT(a, i, j) * DM_AT(a, i, j);
  return DM_SQRT(s);
}

DM_T DM_FN(norm_1)(DM_CMAT a) {
  DM_T best = 0;
  for (size_t j = 0; j < a.cols; ++j) {
    DM_T s = 0;
    for (size_t i = 0; i < a.rows; ++i) s += DM_FABS(DM_AT(a, i, j));
    if (s > best) best = s;
  }
  return best;
}

DM_T DM_FN(norm_inf)(DM_CMAT a) {
  DM_T best = 0;
  for (size_t i = 0; i < a.rows; ++i) {
    DM_T s = 0;
    for (size_t j = 0; j < a.cols; ++j) s += DM_FABS(DM_AT(a, i, j));
    if (s > best) best = s;
  }
  return best;
}

DM_T DM_FN(norm_max)(DM_CMAT a) {
  DM_T best = 0;
  for (size_t i = 0; i < a.rows; ++i)
    for (size_t j = 0; j < a.cols; ++j) {
      const DM_T v = DM_FABS(DM_AT(a, i, j));
      if (v > best) best = v;
    }
  return best;
}
#endif

#undef DM_CAT_
#undef DM_CAT
#undef DM_FN
#undef DM_MAT
#undef DM_CMAT
#undef DM_VEC
#undef DM_CVEC
#undef DM_AT
#undef DM_NAME_
#undef DM_NAME
#undef DM_T
#undef DM_S
#undef DM_NORMS
#undef DM_SQRT
#undef DM_FABS
