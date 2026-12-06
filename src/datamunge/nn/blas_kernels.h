/** @file blas_kernels.h
 *  @brief Type-specialized in-house BLAS kernels for one vector width.
 *
 *  Included twice by each ISA translation unit with BLAS_DOUBLE and BLAS_BYTES set. The
 *  packed GEMM shares its micro-kernels between serial and threaded callers, preserving
 *  tile order and floating-point reductions across thread counts.
 */

#define Job BLAS_NAME(Job)
#define KC BLAS_NAME(KC)
#define MC BLAS_NAME(MC)
#define MR BLAS_NAME(MR)
#define NC BLAS_NAME(NC)
#define NR BLAS_NAME(NR)
#define NV BLAS_NAME(NV)
#define V BLAS_NAME(V)
#define VL BLAS_NAME(VL)
#define align_rows BLAS_NAME(align_rows)
#define axpy_kernel BLAS_NAME(axpy_kernel)
#define broadcast BLAS_NAME(broadcast)
#define compute_task BLAS_NAME(compute_task)
#define depth_step BLAS_NAME(depth_step)
#define dot_kernel BLAS_NAME(dot_kernel)
#define dot_unit BLAS_NAME(dot_unit)
#define gemm_packed BLAS_NAME(gemm_packed)
#define gemm_packed_mt BLAS_NAME(gemm_packed_mt)
#define gemv_finish BLAS_NAME(gemv_finish)
#define gemv_kernel BLAS_NAME(gemv_kernel)
#define gemv_n_unit BLAS_NAME(gemv_n_unit)
#define gemv_pair_kernel BLAS_NAME(gemv_pair_kernel)
#define head_mask BLAS_NAME(head_mask)
#define kMinTaskFlop BLAS_NAME(kMinTaskFlop)
#define kSerialPackElems BLAS_NAME(kSerialPackElems)
#define macro_kernel BLAS_NAME(macro_kernel)
#define macro_kernel_direct BLAS_NAME(macro_kernel_direct)
#define max_i BLAS_NAME(max_i)
#define micro_kernel BLAS_NAME(micro_kernel)
#define micro_kernel_strided BLAS_NAME(micro_kernel_strided)
#define min_i BLAS_NAME(min_i)
#define pack_a BLAS_NAME(pack_a)
#define pack_b BLAS_NAME(pack_b)
#define pack_range BLAS_NAME(pack_range)
#define compute_range BLAS_NAME(compute_range)
#define pack_task BLAS_NAME(pack_task)
#define potrf_small_kernel BLAS_NAME(potrf_small_kernel)
#define scal_kernel BLAS_NAME(scal_kernel)
#define scale_c BLAS_NAME(scale_c)
#define trsm_rows_kernel BLAS_NAME(trsm_rows_kernel)
#define trsm_rows_strip BLAS_NAME(trsm_rows_strip)

#define T BLAS_NAME(scalar)
typedef BLAS_SCALAR T;

/** @brief Register tile and cache-block extents for this precision and ISA.
 *  Keep A within L2 and pack one B micro-panel for L1 reuse. The wider AVX-512
 *  tile uses longer depth blocks and fewer passes over C. */
enum {
  VL = BLAS_BYTES / sizeof(T),
  NV = 2,
  NR = NV * VL,
#if BLAS_BYTES == 64
  MR = 12,
  KC = 512,
  MC = BLAS_DOUBLE ? 48 : 96,
  NC = BLAS_DOUBLE ? 1024 : 2048
#elif BLAS_BYTES == 32
  MR = 6,
  KC = 256,
  MC = BLAS_DOUBLE ? 96 : 192,
  NC = BLAS_DOUBLE ? 1024 : 2048
#else
  MR = 4,
  KC = 256,
  MC = BLAS_DOUBLE ? 64 : 128,
  NC = BLAS_DOUBLE ? 512 : 1024
#endif
};

#if defined(__GNUC__) || defined(__clang__)
typedef T V __attribute__((vector_size(BLAS_BYTES)));
#define VLANE(a, l) ((a)[l])
#define VADD(a, b) ((a) + (b))
#define VMUL(a, b) ((a) * (b))
#define VDIV(a, b) ((a) / (b))
#define VMADD(a, b, c) ((a) += (b) * (c))
#else
typedef struct V {
  T lane[VL];
} V;
#define VLANE(a, l) ((a).lane[l])
BLAS_INLINE V BLAS_NAME(add_vector)(V a, V b) {
  for (int i = 0; i < VL; ++i)
    a.lane[i] += b.lane[i];
  return a;
}
BLAS_INLINE V BLAS_NAME(mul_vector)(V a, V b) {
  for (int i = 0; i < VL; ++i)
    a.lane[i] *= b.lane[i];
  return a;
}
#if BLAS_DOUBLE
BLAS_INLINE V BLAS_NAME(div_vector)(V a, V b) {
  for (int i = 0; i < VL; ++i)
    a.lane[i] /= b.lane[i];
  return a;
}
#endif
#define VADD(a, b) BLAS_NAME(add_vector)(a, b)
#define VMUL(a, b) BLAS_NAME(mul_vector)(a, b)
#define VDIV(a, b) BLAS_NAME(div_vector)(a, b)
#define VMADD(a, b, c) ((a) = VADD((a), VMUL((b), (c))))
#endif

/** @brief Fill all vector lanes with one scalar. */
BLAS_INLINE V broadcast(T s) {
#if defined(__GNUC__) || defined(__clang__)
#if BLAS_BYTES == 64 && !BLAS_DOUBLE
  return (V){s, s, s, s, s, s, s, s, s, s, s, s, s, s, s, s};
#elif BLAS_BYTES == 64 || (BLAS_BYTES == 32 && !BLAS_DOUBLE)
  return (V){s, s, s, s, s, s, s, s};
#elif BLAS_BYTES == 32 || !BLAS_DOUBLE
  return (V){s, s, s, s};
#else
  return (V){s, s};
#endif
#else
  V v;
  for (int i = 0; i < VL; ++i)
    v.lane[i] = s;
  return v;
#endif
}

BLAS_INLINE I64 min_i(I64 a, I64 b) {
  return a < b ? a : b;
}
BLAS_INLINE I64 max_i(I64 a, I64 b) {
  return a < b ? b : a;
}
BLAS_INLINE I64 align_rows(I64 n) {
  return (n + MR - 1) / MR * MR;
}

/// C[MR x NV*VL] (row stride ldc) = alpha * A~ @ B~ + beta * C, where A~ is an
/// MR x kc block of A with element (i, k) at a[i * ars + k * acs] and B~ a
/// packed kc x NR micro-panel (b[k * NR + j]). The first vectors * VL
/// columns are used. A zero beta skips reads of C.
BLAS_INLINE void micro_kernel_strided(
    I64 kc,
    const T* restrict a,
    I64 ars,
    I64 acs,
    const T* restrict b,
    T alpha,
    T beta,
    T* restrict c,
    I64 ldc,
    int vectors) {
  V acc[MR][NV];
  // The C tile is read (or written) only after the whole depth loop: fetch it
  // now so its rows, ldc apart and often on as many pages, arrive in time.
  enum { kLines = (NR * (int)sizeof(T) + 63) / 64 };
  BLAS_UNROLL(16)
  for (int i = 0; i < MR; ++i) {
    BLAS_UNROLL(4)
    for (int l = 0; l < kLines; ++l)
      BLAS_PREFETCH(c + i * ldc + l * (64 / (int)sizeof(T)));
  }
  BLAS_UNROLL(16)
  for (int i = 0; i < MR; ++i) {
    BLAS_UNROLL(4)
    for (int v = 0; v < vectors; ++v)
      acc[i][v] = (V){0};
  }
  for (I64 k = 0; k < kc; ++k) {
    V bv[NV];
    BLAS_UNROLL(4)
    for (int v = 0; v < vectors; ++v)
      memcpy(&bv[v], b + k * NR + v * VL, sizeof(V));
    BLAS_UNROLL(16)
    for (int i = 0; i < MR; ++i) {
      const V av = broadcast(a[i * ars + k * acs]);
      BLAS_UNROLL(4)
      for (int v = 0; v < vectors; ++v)
        VMADD(acc[i][v], av, bv[v]);
    }
  }
  const V valpha = broadcast(alpha);
  if (beta == (T)0) {
    BLAS_UNROLL(16)
    for (int i = 0; i < MR; ++i) {
      BLAS_UNROLL(4)
      for (int v = 0; v < vectors; ++v) {
        const V r = VMUL(valpha, acc[i][v]);
        memcpy(c + i * ldc + v * VL, &r, sizeof(V));
      }
    }
  } else {
    const V vbeta = broadcast(beta);
    BLAS_UNROLL(16)
    for (int i = 0; i < MR; ++i) {
      BLAS_UNROLL(4)
      for (int v = 0; v < vectors; ++v) {
        V old;
        memcpy(&old, c + i * ldc + v * VL, sizeof(V));
        const V r = VADD(VMUL(valpha, acc[i][v]), VMUL(vbeta, old));
        memcpy(c + i * ldc + v * VL, &r, sizeof(V));
      }
    }
  }
}

/// micro_kernel_strided on a packed A micro-panel (k-major: a[k * MR + i]).
BLAS_INLINE void micro_kernel(
    I64 kc,
    const T* restrict a,
    const T* restrict b,
    T alpha,
    T beta,
    T* restrict c,
    I64 ldc,
    int vectors) {
  micro_kernel_strided(kc, a, 1, MR, b, alpha, beta, c, ldc, vectors);
}

// ---- packing --------------------------------------------------------------------------------

/// Packs rows [0, mc) x cols [0, kc) of op(A) into micro-panels of MR rows,
/// k-major inside a panel; rows past mc in the last panel are zero.
static void pack_a(bool trans, I64 mc, I64 kc, const T* a, I64 lda, T* restrict out) {
  for (I64 i0 = 0; i0 < mc; i0 += MR) {
    const I64 rows  = min_i(MR, mc - i0);
    T* restrict dst = out + i0 * kc;
    if (!trans) {
      // op(A) stored [M, K]: panel rows are MR strided streams.
      if (rows == MR) {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = a + i0 * lda + k;
          BLAS_UNROLL(16)
          for (int i = 0; i < MR; ++i)
            dst[k * MR + i] = src[i * lda];
        }
      } else {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = a + i0 * lda + k;
          for (I64 i = 0; i < rows; ++i)
            dst[k * MR + i] = src[i * lda];
          for (I64 i = rows; i < MR; ++i)
            dst[k * MR + i] = (T)0;
        }
      }
    } else {
      // op(A) stored transposed [K, M]: each k gives MR contiguous values.
      if (rows == MR) {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = a + k * lda + i0;
          BLAS_UNROLL(16)
          for (int i = 0; i < MR; ++i)
            dst[k * MR + i] = src[i];
        }
      } else {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = a + k * lda + i0;
          for (I64 i = 0; i < rows; ++i)
            dst[k * MR + i] = src[i];
          for (I64 i = rows; i < MR; ++i)
            dst[k * MR + i] = (T)0;
        }
      }
    }
  }
}

/// Packs rows [0, kc) x cols [0, nc) of op(B) into micro-panels of NR columns,
/// k-major inside a panel; columns past nc in the last panel are zero.
static void pack_b(bool trans, I64 kc, I64 nc, const T* b, I64 ldb, T* restrict out) {
  for (I64 j0 = 0; j0 < nc; j0 += NR) {
    const I64 cols  = min_i(NR, nc - j0);
    T* restrict dst = out + j0 * kc;
    if (!trans) {
      // op(B) stored [K, N]: each k gives NR contiguous values.
      if (cols == NR) {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = b + k * ldb + j0;
          BLAS_UNROLL(32)
          for (int j = 0; j < NR; ++j)
            dst[k * NR + j] = src[j];
        }
      } else {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = b + k * ldb + j0;
          for (I64 j = 0; j < cols; ++j)
            dst[k * NR + j] = src[j];
          for (I64 j = cols; j < NR; ++j)
            dst[k * NR + j] = (T)0;
        }
      }
    } else {
      // op(B) stored transposed [N, K]: panel columns are NR strided streams.
      if (cols == NR) {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = b + j0 * ldb + k;
          BLAS_UNROLL(32)
          for (int j = 0; j < NR; ++j)
            dst[k * NR + j] = src[j * ldb];
        }
      } else {
        for (I64 k = 0; k < kc; ++k) {
          const T* src = b + j0 * ldb + k;
          for (I64 j = 0; j < cols; ++j)
            dst[k * NR + j] = src[j * ldb];
          for (I64 j = cols; j < NR; ++j)
            dst[k * NR + j] = (T)0;
        }
      }
    }
  }
}

// ---- GEMM driver ----------------------------------------------------------------------------

/// Depth of each block when k is cut into the fewest blocks of at most KC:
/// equal blocks (576 = 288 + 288, not 512 + 64), so no block is too shallow
/// to amortise its packing.
static inline I64 depth_step(I64 k) {
  const I64 blocks = (k + KC - 1) / KC;
  return (k + blocks - 1) / blocks;
}

/// Scales the m x n block of C by beta (beta == 0 writes zeros without reading).
static void scale_c(I64 m, I64 n, T beta, T* c, I64 ldc) {
  if (beta == (T)1)
    return;
  for (I64 i = 0; i < m; ++i) {
    T* row = c + i * ldc;
    if (beta == (T)0)
      for (I64 j = 0; j < n; ++j)
        row[j] = (T)0;
    else
      for (I64 j = 0; j < n; ++j)
        row[j] *= beta;
  }
}

/// C[0:mc, panels p0..p1) of one block: packed A (mc rows, MR-row panels) times
/// the packed B panels p0..p1 (NR columns each, the last one possibly
/// partial; nc columns in all). Full tiles go straight into C, edge tiles
/// through a scratch tile. Serial and threaded drivers share it, so every C
/// element is computed by the same instructions in the same order.
BLAS_INLINE void macro_kernel(
    I64      mc,
    I64      nc,
    I64      kc,
    const T* ap,
    const T* bp,
    I64      p0,
    I64      p1,
    T        alpha,
    T        beta_eff,
    T*       c,
    I64      ldc) {
  _Alignas(64) T tile[MR * NR];
  for (I64 p = p0; p < p1; ++p) {
    const I64 jr = p * NR, nr = min_i(NR, nc - jr);
    const T*  bpanel = bp + jr * kc;
    for (I64 ir = 0; ir < mc; ir += MR) {
      const I64 mr     = min_i(MR, mc - ir);
      const T*  apanel = ap + ir * kc;
      T*        cblk   = c + ir * ldc + jr;
      if (mr == MR && nr == NR) {
        micro_kernel(kc, apanel, bpanel, alpha, beta_eff, cblk, ldc, NV);
      } else if (mr == MR && nr == VL && NV > 1) {
        micro_kernel(kc, apanel, bpanel, alpha, beta_eff, cblk, ldc, 1);
      } else {
        // Edge tile: full kernel into scratch, then the valid part into C.
        if (nr <= VL && NV > 1)
          micro_kernel(kc, apanel, bpanel, (T)1, (T)0, tile, NR, 1);
        else
          micro_kernel(kc, apanel, bpanel, (T)1, (T)0, tile, NR, NV);
        for (I64 i = 0; i < mr; ++i) {
          T*       crow = cblk + i * ldc;
          const T* trow = tile + i * NR;
          if (beta_eff == (T)0)
            for (I64 j = 0; j < nr; ++j)
              crow[j] = alpha * trow[j];
          else
            for (I64 j = 0; j < nr; ++j)
              crow[j] = alpha * trow[j] + beta_eff * crow[j];
        }
      }
    }
  }
}

/// C[0:mc, 0:nc) for a B block of a single panel (nc <= NR). Each element of A
/// is then used once per depth block, so packing A would cost about as much as
/// the products it feeds (a third of the time at 8192 x 16 x 128): full row
/// tiles read A in place (row i, column k at a[i * ars + k * acs]) and only
/// the last, partial tile is packed (zero rows). Every C element sees the
/// same instructions as through macro_kernel.
BLAS_INLINE void macro_kernel_direct(
    I64      mc,
    I64      nc,
    I64      kc,
    const T* a,
    I64      ars,
    I64      acs,
    const T* bp,
    T        alpha,
    T        beta_eff,
    T*       c,
    I64      ldc) {
  _Alignas(64) T tile[MR * NR];
  for (I64 ir = 0; ir < mc; ir += MR) {
    const I64 mr   = min_i(MR, mc - ir);
    const T*  ablk = a + ir * ars;
    T*        cblk = c + ir * ldc;
    if (mr == MR && nc == NR) {
      micro_kernel_strided(kc, ablk, ars, acs, bp, alpha, beta_eff, cblk, ldc, NV);
      continue;
    }
    if (mr == MR && nc == VL && NV > 1) {
      micro_kernel_strided(kc, ablk, ars, acs, bp, alpha, beta_eff, cblk, ldc, 1);
      continue;
    }
    // Edge tile into scratch, then the valid part into C.
    if (mr == MR) {
      if (nc <= VL && NV > 1)
        micro_kernel_strided(kc, ablk, ars, acs, bp, (T)1, (T)0, tile, NR, 1);
      else
        micro_kernel_strided(kc, ablk, ars, acs, bp, (T)1, (T)0, tile, NR, NV);
    } else {
      _Alignas(64) T apanel[MR * KC];
      for (I64 k = 0; k < kc; ++k) {
        for (I64 i = 0; i < mr; ++i)
          apanel[k * MR + i] = ablk[i * ars + k * acs];
        for (I64 i = mr; i < MR; ++i)
          apanel[k * MR + i] = (T)0;
      }
      if (nc <= VL && NV > 1)
        micro_kernel(kc, apanel, bp, (T)1, (T)0, tile, NR, 1);
      else
        micro_kernel(kc, apanel, bp, (T)1, (T)0, tile, NR, NV);
    }
    for (I64 i = 0; i < mr; ++i) {
      T*       crow = cblk + i * ldc;
      const T* trow = tile + i * NR;
      if (beta_eff == (T)0)
        for (I64 j = 0; j < nc; ++j)
          crow[j] = alpha * trow[j];
      else
        for (I64 j = 0; j < nc; ++j)
          crow[j] = alpha * trow[j] + beta_eff * crow[j];
    }
  }
}

static datamunge_status gemm_packed(
    bool                           ta,
    bool                           tb,
    I64                            m,
    I64                            n,
    I64                            k,
    T                              alpha,
    const T*                       a,
    I64                            lda,
    const T*                       b,
    I64                            ldb,
    T                              beta,
    T*                             c,
    I64                            ldc,
    const datamunge_nn_BlasMemory* memory) {
  if (m <= 0 || n <= 0)
    return DATAMUNGE_OK;
  if (k <= 0 || alpha == (T)0) {
    scale_c(m, n, beta, c, ldc);
    return DATAMUNGE_OK;
  }
  void* packed_b;
  if (n <= NR) {
    // One B panel: A is read in place (macro_kernel_direct).
    const I64 ks = depth_step(k);
    DATAMUNGE_TRY(
        memory->get(BLAS_SERIAL_B, (size_t)NR * ks * sizeof(T), &packed_b, memory->userdata));
    T* bp = packed_b;
    for (I64 pc = 0; pc < k; pc += ks) {
      const I64 kc = min_i(ks, k - pc);
      pack_b(tb, kc, n, tb ? b + pc : b + pc * ldb, ldb, bp);
      macro_kernel_direct(
          m,
          n,
          kc,
          ta ? a + pc * lda : a + pc,
          ta ? 1 : lda,
          ta ? lda : 1,
          bp,
          alpha,
          pc == 0 ? beta : (T)1,
          c,
          ldc);
    }
    if (memory->release)
      memory->release(packed_b, memory->userdata);
    return DATAMUNGE_OK;
  }
  const I64 mc_max = min_i(MC, (m + MR - 1) / MR * MR);
  const I64 nc_max = min_i(NC, (n + NR - 1) / NR * NR);
  const I64 kc_max = depth_step(k);
  void*     packed_a;
  DATAMUNGE_TRY(
      memory->get(BLAS_SERIAL_A, (size_t)mc_max * kc_max * sizeof(T), &packed_a, memory->userdata));
  const datamunge_status status =
      memory->get(BLAS_SERIAL_B, (size_t)nc_max * kc_max * sizeof(T), &packed_b, memory->userdata);
  if (status != DATAMUNGE_OK) {
    if (memory->release)
      memory->release(packed_a, memory->userdata);
    return status;
  }
  T* restrict ap = packed_a;
  T* restrict bp = packed_b;
  for (I64 jc = 0; jc < n; jc += NC) {
    const I64 nc = min_i(NC, n - jc);
    for (I64 pc = 0; pc < k; pc += kc_max) {
      const I64 kc       = min_i(kc_max, k - pc);
      const T   beta_eff = pc == 0 ? beta : (T)1;
      pack_b(tb, kc, nc, tb ? b + jc * ldb + pc : b + pc * ldb + jc, ldb, bp);
      for (I64 ic = 0; ic < m; ic += MC) {
        const I64 mc = min_i(MC, m - ic);
        pack_a(ta, mc, kc, ta ? a + pc * lda + ic : a + ic * lda + pc, lda, ap);
        macro_kernel(
            mc, nc, kc, ap, bp, 0, (nc + NR - 1) / NR, alpha, beta_eff, c + ic * ldc + jc, ldc);
      }
    }
  }
  if (memory->release) {
    memory->release(packed_b, memory->userdata);
    memory->release(packed_a, memory->userdata);
  }
  return DATAMUNGE_OK;
}

/** @brief Small B blocks are packed by the caller, and small compute tasks are grouped. */
enum { kSerialPackElems = 1 << 14, kMinTaskFlop = 1 << 21 };

/** @brief One depth and column block plus the ranges assigned to workers. */
typedef struct Job {
  bool     ta, tb;
  I64      m, lda, ldb, ldc, jc, pc, nc, kc, panels, rows, groups, per_group, pack_tasks;
  T        alpha, beta_eff;
  const T *a, *b;
  T *      c, *bp;
  const datamunge_nn_BlasMemory* memory;
} Job;

/** @brief Pack one contiguous run of B panels into the shared block. */
static datamunge_status pack_task(void* p, I64 t) {
  const Job* j     = p;
  const I64  per   = (j->panels + j->pack_tasks - 1) / j->pack_tasks;
  const I64  first = t * per, last = min_i(j->panels, first + per);
  if (first >= last)
    return DATAMUNGE_OK;
  const I64 c0 = first * NR, cols = min_i(j->nc, last * NR) - c0;
  const T*  src = j->tb ? j->b + (j->jc + c0) * j->ldb + j->pc : j->b + j->pc * j->ldb + j->jc + c0;
  pack_b(j->tb, j->kc, cols, src, j->ldb, j->bp + c0 * j->kc);
  return DATAMUNGE_OK;
}
/** @brief Pack the assigned rows of A and multiply them by the assigned panels. */
static datamunge_status compute_task(void* p, I64 t) {
  const Job* j  = p;
  const I64  rb = t / j->groups, g = t % j->groups;
  const I64  r0 = rb * j->rows, mc = min_i(j->rows, j->m - r0);
  const I64  p0 = g * j->per_group, p1 = min_i(j->panels, p0 + j->per_group);
  if (mc <= 0 || p0 >= p1)
    return DATAMUNGE_OK;
  const T* asrc = j->ta ? j->a + j->pc * j->lda + r0 : j->a + r0 * j->lda + j->pc;
  if (j->panels == 1) {
    macro_kernel_direct(
        mc,
        j->nc,
        j->kc,
        asrc,
        j->ta ? 1 : j->lda,
        j->ta ? j->lda : 1,
        j->bp,
        j->alpha,
        j->beta_eff,
        j->c + r0 * j->ldc + j->jc,
        j->ldc);
    return DATAMUNGE_OK;
  }
  void* packed;
  DATAMUNGE_TRY(j->memory->get(
      BLAS_WORKER_A,
      (size_t)((mc + MR - 1) / MR * MR) * j->kc * sizeof(T),
      &packed,
      j->memory->userdata));
  T* ap = packed;
  pack_a(j->ta, mc, j->kc, asrc, j->lda, ap);
  macro_kernel(
      mc,
      j->nc,
      j->kc,
      ap,
      j->bp,
      p0,
      p1,
      j->alpha,
      j->beta_eff,
      j->c + r0 * j->ldc + j->jc,
      j->ldc);
  if (j->memory->release)
    j->memory->release(packed, j->memory->userdata);
  return DATAMUNGE_OK;
}

/** @brief Pack a synchronous range in the shared B block. */
static datamunge_status pack_range(void* data, I64 lo, I64 hi) {
  for (I64 i = lo; i < hi; ++i)
    DATAMUNGE_TRY(pack_task(data, i));
  return DATAMUNGE_OK;
}

/** @brief Compute the output tiles assigned to one worker range. */
static datamunge_status compute_range(void* data, I64 lo, I64 hi) {
  for (I64 i = lo; i < hi; ++i)
    DATAMUNGE_TRY(compute_task(data, i));
  return DATAMUNGE_OK;
}

/// gemm_packed on `threads` threads sharing each packed block of B: per
/// (jc, pc) block the threads first pack B's panels together (the caller alone
/// when the block is small), then split C
/// into row blocks (multiples of MR, at most MC) and, when that gives too few
/// tasks, panel groups, each packing its own rows of A. The tiles and the
/// order of the depth blocks are those of gemm_packed, so the result is
/// identical for every thread count.
static datamunge_status gemm_packed_mt(
    bool                             ta,
    bool                             tb,
    I64                              m,
    I64                              n,
    I64                              k,
    T                                alpha,
    const T*                         a,
    I64                              lda,
    const T*                         b,
    I64                              ldb,
    T                                beta,
    T*                               c,
    I64                              ldc,
    I64                              threads,
    const datamunge_nn_BlasExecutor* executor,
    const datamunge_nn_BlasMemory*   memory) {
  if (threads <= 1 || !executor || m <= 0 || n <= 0 || k <= 0 || alpha == (T)0) {
    return gemm_packed(ta, tb, m, n, k, alpha, a, lda, b, ldb, beta, c, ldc, memory);
  }
  const I64 nc_max = min_i(NC, (n + NR - 1) / NR * NR), kc_max = depth_step(k);
  void*     packed;
  DATAMUNGE_TRY(
      memory->get(BLAS_SHARED_B, (size_t)nc_max * kc_max * sizeof(T), &packed, memory->userdata));
  T* bp = packed;
  // Row blocks (MR-aligned): at most what keeps a packed A block in L2 (MC x KC
  // elements, so a shallow product takes more rows), split evenly over rounds
  // of `threads` tasks, and at least kMinTaskFlop of work each so a shallow,
  // narrow product is not cut into tasks that cost less than claiming them.
  const I64 rows_cap   = max_i(MR, MC * KC / kc_max / MR * MR);
  const I64 rounds     = (m + threads * rows_cap - 1) / (threads * rows_cap);
  const I64 even       = align_rows((m + threads * rounds - 1) / (threads * rounds));
  const I64 min_work   = align_rows(kMinTaskFlop / (2 * min_i(n, NC) * kc_max));
  const I64 rows       = min_i(rows_cap, max_i(even, min_work));
  const I64 row_blocks = (m + rows - 1) / rows;

  Job job = {
      .ta     = ta,
      .tb     = tb,
      .m      = m,
      .lda    = lda,
      .ldb    = ldb,
      .ldc    = ldc,
      .rows   = rows,
      .alpha  = alpha,
      .a      = a,
      .b      = b,
      .c      = c,
      .bp     = bp,
      .memory = memory};

  datamunge_status status = DATAMUNGE_OK;
  for (I64 jc = 0; jc < n && status == DATAMUNGE_OK; jc += NC) {
    const I64 nc     = min_i(NC, n - jc);
    const I64 panels = (nc + NR - 1) / NR;
    // Panel groups: enough tasks to fill the threads when C has few row blocks.
    const I64 groups = min_i(panels, max_i(1, (threads + row_blocks - 1) / row_blocks));
    for (I64 pc = 0; pc < k; pc += kc_max) {
      job.jc = jc, job.pc = pc, job.nc = nc, job.kc = min_i(kc_max, k - pc), job.panels = panels;
      job.beta_eff   = pc == 0 ? beta : (T)1;
      job.groups     = groups;
      job.per_group  = (panels + groups - 1) / groups;
      job.pack_tasks = min_i(panels, threads);
      if (nc * job.kc <= kSerialPackElems)
        pack_b(tb, job.kc, nc, tb ? b + jc * ldb + pc : b + pc * ldb + jc, ldb, bp);
      else
        status = blas_run(executor, job.pack_tasks, 1, pack_range, &job);
      if (status == DATAMUNGE_OK)
        status = blas_run(executor, row_blocks * groups, 1, compute_range, &job);
      if (status != DATAMUNGE_OK)
        break;
    }
  }
  if (memory->release)
    memory->release(packed, memory->userdata);
  return status;
}

// ---- level-1 / level-2 ----------------------------------------------------------------------

/// Sum of x[i] * y[i] with eight independent vector accumulators (unit stride).
static T dot_unit(I64 n, const T* restrict x, const T* restrict y) {
  V acc[8];
  for (int u = 0; u < 8; ++u)
    acc[u] = (V){0};
  I64 i = 0;
  for (; i + 8 * VL <= n; i += 8 * VL) {
    BLAS_UNROLL(8)
    for (int u = 0; u < 8; ++u) {
      V xv, yv;
      memcpy(&xv, x + i + u * VL, sizeof(V));
      memcpy(&yv, y + i + u * VL, sizeof(V));
      VMADD(acc[u], xv, yv);
    }
  }
  for (; i + VL <= n; i += VL) {
    V xv, yv;
    memcpy(&xv, x + i, sizeof(V));
    memcpy(&yv, y + i, sizeof(V));
    VMADD(acc[0], xv, yv);
  }
  V total = VADD(
      VADD(VADD(acc[0], acc[1]), VADD(acc[2], acc[3])),
      VADD(VADD(acc[4], acc[5]), VADD(acc[6], acc[7])));
  T s = (T)0;
  for (int l = 0; l < VL; ++l)
    s += VLANE(total, l);
  for (; i < n; ++i)
    s += x[i] * y[i];
  return s;
}

static T dot_kernel(I64 n, const T* x, I64 incx, const T* y, I64 incy) {
  if (n <= 0)
    return (T)0;
  if (incx == 1 && incy == 1)
    return dot_unit(n, x, y);
  T s = (T)0;
  for (I64 i = 0; i < n; ++i)
    s += x[i * incx] * y[i * incy];
  return s;
}

static void axpy_kernel(I64 n, T alpha, const T* x, I64 incx, T* y, I64 incy) {
  if (n <= 0 || alpha == (T)0)
    return;
  if (incx == 1 && incy == 1) {
    for (I64 i = 0; i < n; ++i)
      y[i] += alpha * x[i];
    return;
  }
  for (I64 i = 0; i < n; ++i)
    y[i * incy] += alpha * x[i * incx];
}

static void scal_kernel(I64 n, T alpha, T* x, I64 incx) {
  if (n <= 0)
    return;
  if (incx == 1) {
    const V factor = broadcast(alpha);
    I64     i      = 0;
    for (; i <= n - 4 * VL; i += 4 * VL) {
      BLAS_UNROLL(4)
      for (int lane_group = 0; lane_group < 4; ++lane_group) {
        T* block = x + i + lane_group * VL;
        V  values;
        memcpy(&values, block, sizeof values);
        values = VMUL(values, factor);
        memcpy(block, &values, sizeof values);
      }
    }
    for (; i < n; ++i)
      x[i] *= alpha;
    return;
  }
  for (I64 i = 0; i < n; ++i)
    x[i * incx] *= alpha;
}

/** @brief Reduce a GEMV row in vector-lane order, then visit scalar tail entries. */
BLAS_INLINE T gemv_finish(V acc0, V acc1, const T* row, const T* x, I64 body, I64 cols) {
  const V total = VADD(acc0, acc1);
  T       sum   = 0;
  for (int l = 0; l < VL; ++l)
    sum += VLANE(total, l);
  for (I64 j = body; j < cols; ++j)
    sum += row[j] * x[j];
  return sum;
}

/// y_i += alpha * (A_i . x) over rows [0, rows) of the row-major A (unit-stride x), four rows at
/// a time sharing each load of x (four streams through memory keep more lines in flight than
/// one; 1.3-1.4x on matrices past the caches). Every row sums with the same two accumulators
/// whether it runs in a group of four or alone, so the results do not depend on where a caller
/// splits the rows.
static void
gemv_n_unit(I64 rows, I64 cols, T alpha, const T* a, I64 lda, const T* x, T* y, I64 incy) {
  const I64 body = cols / (2 * VL) * (2 * VL);
  I64       i    = 0;
  for (; i + 4 <= rows; i += 4) {
    const T* restrict r0 = a + i * lda;
    const T* restrict r1 = r0 + lda;
    const T* restrict r2 = r1 + lda;
    const T* restrict r3 = r2 + lda;
    V a00 = (V){0}, a01 = (V){0}, a10 = (V){0}, a11 = (V){0}, a20 = (V){0}, a21 = (V){0},
      a30 = (V){0}, a31 = (V){0};
    for (I64 j = 0; j < body; j += 2 * VL) {
      V x0, x1, v;
      memcpy(&x0, x + j, sizeof(V));
      memcpy(&x1, x + j + VL, sizeof(V));
      memcpy(&v, r0 + j, sizeof(V));
      VMADD(a00, v, x0);
      memcpy(&v, r0 + j + VL, sizeof(V));
      VMADD(a01, v, x1);
      memcpy(&v, r1 + j, sizeof(V));
      VMADD(a10, v, x0);
      memcpy(&v, r1 + j + VL, sizeof(V));
      VMADD(a11, v, x1);
      memcpy(&v, r2 + j, sizeof(V));
      VMADD(a20, v, x0);
      memcpy(&v, r2 + j + VL, sizeof(V));
      VMADD(a21, v, x1);
      memcpy(&v, r3 + j, sizeof(V));
      VMADD(a30, v, x0);
      memcpy(&v, r3 + j + VL, sizeof(V));
      VMADD(a31, v, x1);
    }
    y[i * incy] += alpha * gemv_finish(a00, a01, r0, x, body, cols);
    y[(i + 1) * incy] += alpha * gemv_finish(a10, a11, r1, x, body, cols);
    y[(i + 2) * incy] += alpha * gemv_finish(a20, a21, r2, x, body, cols);
    y[(i + 3) * incy] += alpha * gemv_finish(a30, a31, r3, x, body, cols);
  }
  for (; i < rows; ++i) {
    const T* restrict r0 = a + i * lda;
    V a00 = (V){0}, a01 = (V){0};
    for (I64 j = 0; j < body; j += 2 * VL) {
      V x0, x1, v;
      memcpy(&x0, x + j, sizeof(V));
      memcpy(&x1, x + j + VL, sizeof(V));
      memcpy(&v, r0 + j, sizeof(V));
      VMADD(a00, v, x0);
      memcpy(&v, r0 + j + VL, sizeof(V));
      VMADD(a01, v, x1);
    }
    y[i * incy] += alpha * gemv_finish(a00, a01, r0, x, body, cols);
  }
}

/// y = alpha * op(A) x + beta * y with op(A) [m, n] (A stored [m, n] row-major,
/// or [n, m] when trans). Rows [r0, r1) of the stored matrix only, so callers
/// can split the work; for trans the split is over the stored rows too (each
/// contributes a scaled row to all of y), so callers must then use one range.
static void gemv_kernel(
    bool     trans,
    I64      m,
    I64      n,
    T        alpha,
    const T* a,
    I64      lda,
    const T* x,
    I64      incx,
    T        beta,
    T*       y,
    I64      incy) {
  const I64 rows = trans ? n : m; // length of y
  const I64 cols = trans ? m : n; // length of x
  if (rows <= 0)
    return;
  if (beta == (T)0) {
    // BLAS: beta = 0 does not read y (a NaN there must not survive).
    for (I64 i = 0; i < rows; ++i)
      y[i * incy] = (T)0;
  } else if (beta != (T)1) {
    scal_kernel(rows, beta, y, incy);
  }
  if (cols <= 0 || alpha == (T)0)
    return;
  if (!trans) {
    if (incx == 1) {
      gemv_n_unit(rows, cols, alpha, a, lda, x, y, incy);
    } else {
      for (I64 i = 0; i < rows; ++i) {
        const T* row = a + i * lda;
        T        s   = (T)0;
        for (I64 j = 0; j < cols; ++j)
          s += row[j] * x[j * incx];
        y[i * incy] += alpha * s;
      }
    }
    return;
  }
  // y += alpha * A^T x: accumulate rows of the stored [cols, rows] matrix,
  // four at a time so y is loaded and stored once per four rows (the adds
  // still run in row order, so the result equals one row at a time).
  if (incy == 1) {
    T* restrict yv = y;
    I64 j          = 0;
    for (; j + 4 <= cols; j += 4) {
      const T x0 = alpha * x[j * incx], x1 = alpha * x[(j + 1) * incx],
              x2 = alpha * x[(j + 2) * incx], x3 = alpha * x[(j + 3) * incx];
      const T* restrict r0 = a + j * lda;
      const T* restrict r1 = r0 + lda;
      const T* restrict r2 = r1 + lda;
      const T* restrict r3 = r2 + lda;
      for (I64 i = 0; i < rows; ++i) {
        T v = yv[i];
        v += x0 * r0[i];
        v += x1 * r1[i];
        v += x2 * r2[i];
        v += x3 * r3[i];
        yv[i] = v;
      }
    }
    for (; j < cols; ++j) {
      const T xj            = alpha * x[j * incx];
      const T* restrict row = a + j * lda;
      for (I64 i = 0; i < rows; ++i)
        yv[i] += xj * row[i];
    }
  } else {
    for (I64 j = 0; j < cols; ++j) {
      const T  xj  = alpha * x[j * incx];
      const T* row = a + j * lda;
      for (I64 i = 0; i < rows; ++i)
        y[i * incy] += xj * row[i];
    }
  }
}

#if BLAS_DOUBLE
/// Two products from one pass over the stored [m, n] row-major A (unit strides): y += alpha A^T x
/// (y has n entries, x has m) and t += alpha A z (t has m entries, z has n). Rows go four at a
/// time, so y and z are read once per four rows of A. These are the off-diagonal blocks of a
/// symmetric matrix-vector product that reads one triangle (BLAS dsymv).
static void
gemv_pair_kernel(I64 m, I64 n, T alpha, const T* a, I64 lda, const T* x, const T* z, T* y, T* t) {
  if (m <= 0 || n <= 0 || alpha == (T)0)
    return;
  T* restrict yv = y;
  I64 r          = 0;
  for (; r + 4 <= m; r += 4) {
    const T* restrict r0 = a + r * lda;
    const T* restrict r1 = r0 + lda;
    const T* restrict r2 = r1 + lda;
    const T* restrict r3 = r2 + lda;
    const T x0 = alpha * x[r], x1 = alpha * x[r + 1], x2 = alpha * x[r + 2], x3 = alpha * x[r + 3];
    const V bx0 = broadcast(x0), bx1 = broadcast(x1), bx2 = broadcast(x2), bx3 = broadcast(x3);
    V       acc0 = (V){0}, acc1 = (V){0}, acc2 = (V){0}, acc3 = (V){0};
    I64     i = 0;
    for (; i + VL <= n; i += VL) {
      V a0, a1, a2, a3, zi, yi;
      memcpy(&a0, r0 + i, sizeof(V));
      memcpy(&a1, r1 + i, sizeof(V));
      memcpy(&a2, r2 + i, sizeof(V));
      memcpy(&a3, r3 + i, sizeof(V));
      memcpy(&zi, z + i, sizeof(V));
      memcpy(&yi, yv + i, sizeof(V));
      VMADD(yi, bx0, a0);
      VMADD(yi, bx1, a1);
      VMADD(yi, bx2, a2);
      VMADD(yi, bx3, a3);
      memcpy(yv + i, &yi, sizeof(V));
      VMADD(acc0, a0, zi);
      VMADD(acc1, a1, zi);
      VMADD(acc2, a2, zi);
      VMADD(acc3, a3, zi);
    }
    T s0 = (T)0, s1 = (T)0, s2 = (T)0, s3 = (T)0;
    for (int l = 0; l < VL; ++l) {
      s0 += VLANE(acc0, l);
      s1 += VLANE(acc1, l);
      s2 += VLANE(acc2, l);
      s3 += VLANE(acc3, l);
    }
    for (; i < n; ++i) {
      T v = yv[i];
      v += x0 * r0[i];
      v += x1 * r1[i];
      v += x2 * r2[i];
      v += x3 * r3[i];
      yv[i] = v;
      s0 += r0[i] * z[i];
      s1 += r1[i] * z[i];
      s2 += r2[i] * z[i];
      s3 += r3[i] * z[i];
    }
    t[r] += alpha * s0;
    t[r + 1] += alpha * s1;
    t[r + 2] += alpha * s2;
    t[r + 3] += alpha * s3;
  }
  for (; r < m; ++r) {
    const T* restrict row = a + r * lda;
    const T xr            = alpha * x[r];
    for (I64 i = 0; i < n; ++i)
      yv[i] += xr * row[i];
    t[r] += alpha * dot_unit(n, row, z);
  }
}

// ---- small triangular solves and Cholesky (blocks of the factorizations in linalg.cpp) ----------

/// Columns [0, S * VL) of the rows of Y: see trsm_rows_kernel. Two rows at a time share the
/// loads of every solved row; S = 0 is one scalar column.
BLAS_INLINE void
trsm_rows_strip(I64 m, const T* L, I64 rs, I64 cs, bool unit, T* Y, I64 ldy, int strips) {
  if (strips == 0) {
    for (I64 j = 0; j < m; ++j) {
      const T* lj = L + j * rs;
      T        v  = Y[j * ldy];
      for (I64 p = 0; p < j; ++p)
        v -= lj[p * cs] * Y[p * ldy];
      Y[j * ldy] = unit ? v : v / lj[j * cs];
    }
  } else {
    I64 j = 0;
    for (; j + 2 <= m; j += 2) {
      T* restrict ya = Y + j * ldy;
      T* restrict yb = ya + ldy;
      const T* la    = L + j * rs;
      const T* lb    = la + rs;
      V        a[4], b[4];
      for (int s = 0; s < strips; ++s) {
        memcpy(&a[s], ya + s * VL, sizeof(V));
        memcpy(&b[s], yb + s * VL, sizeof(V));
      }
      for (I64 p = 0; p < j; ++p) {
        const T* yp = Y + p * ldy;
        const V  fa = broadcast(-la[p * cs]), fb = broadcast(-lb[p * cs]);
        for (int s = 0; s < strips; ++s) {
          V v;
          memcpy(&v, yp + s * VL, sizeof(V));
          VMADD(a[s], fa, v);
          VMADD(b[s], fb, v);
        }
      }
      if (!unit) {
        const V d = broadcast(la[j * cs]);
        for (int s = 0; s < strips; ++s)
          a[s] = VDIV(a[s], d);
      }
      const V f = broadcast(-lb[j * cs]);
      for (int s = 0; s < strips; ++s) {
        memcpy(ya + s * VL, &a[s], sizeof(V));
        VMADD(b[s], f, a[s]);
      }
      if (!unit) {
        const V d = broadcast(lb[(j + 1) * cs]);
        for (int s = 0; s < strips; ++s)
          b[s] = VDIV(b[s], d);
      }
      for (int s = 0; s < strips; ++s)
        memcpy(yb + s * VL, &b[s], sizeof(V));
    }
    if (j < m) {
      T* restrict ya = Y + j * ldy;
      const T* la    = L + j * rs;
      V        a[4];
      for (int s = 0; s < strips; ++s)
        memcpy(&a[s], ya + s * VL, sizeof(V));
      for (I64 p = 0; p < j; ++p) {
        const T* yp = Y + p * ldy;
        const V  fa = broadcast(-la[p * cs]);
        for (int s = 0; s < strips; ++s) {
          V v;
          memcpy(&v, yp + s * VL, sizeof(V));
          VMADD(a[s], fa, v);
        }
      }
      if (!unit) {
        const V d = broadcast(la[j * cs]);
        for (int s = 0; s < strips; ++s)
          a[s] = VDIV(a[s], d);
      }
      for (int s = 0; s < strips; ++s)
        memcpy(ya + s * VL, &a[s], sizeof(V));
    }
  }
}

/// Forward substitution on the rows of Y [m, w] (row stride ldy): for j in order,
/// Y_j = (Y_j - sum_{p<j} L(j, p) Y_p) / L(j, j) with L(j, p) = L[j * rs + p * cs], or without
/// the division when unit. Strides may be negative (an upper triangle runs as a reversed lower
/// one). Each column's arithmetic is the same wherever it sits in Y.
static void trsm_rows_kernel(I64 m, I64 w, const T* L, I64 rs, I64 cs, bool unit, T* Y, I64 ldy) {
  I64 c = 0;
  for (; c + 4 * VL <= w; c += 4 * VL)
    trsm_rows_strip(m, L, rs, cs, unit, Y + c, ldy, 4);
  for (; c + VL <= w; c += VL)
    trsm_rows_strip(m, L, rs, cs, unit, Y + c, ldy, 1);
  for (; c < w; ++c)
    trsm_rows_strip(m, L, rs, cs, unit, Y + c, ldy, 0);
}

/** @brief Lane masks with zero entries before the first active column. */
_Alignas(64) static const T head_mask[VL][VL] = {
    {1,
     1
#if BLAS_BYTES >= 32
     ,
     1,
     1
#endif
#if BLAS_BYTES >= 64
     ,
     1,
     1,
     1,
     1
#endif
    },
    {0,
     1
#if BLAS_BYTES >= 32
     ,
     1,
     1
#endif
#if BLAS_BYTES >= 64
     ,
     1,
     1,
     1,
     1
#endif
    },
#if BLAS_BYTES == 32
    {0, 0, 1, 1},
    {0, 0, 0, 1},
#elif BLAS_BYTES == 64
    {0, 0, 1, 1, 1, 1, 1, 1},
    {0, 0, 0, 1, 1, 1, 1, 1},
    {0, 0, 0, 0, 1, 1, 1, 1},
    {0, 0, 0, 0, 0, 1, 1, 1},
    {0, 0, 0, 0, 0, 0, 1, 1},
    {0, 0, 0, 0, 0, 0, 0, 1},
#endif
};

/// Lower Cholesky factor of the lower triangle of a [n, n] (row stride lda) into the lower
/// triangle of l (row stride ldl; may alias a); nothing above the diagonal is written. False if
/// not positive definite. Right-looking on U = L^T in work (n * (n + 8) + 8 values), so every
/// update runs along a contiguous row of U. Rows of U are vector aligned and every vector loop
/// starts at an aligned column: the lanes before the diagonal hold zeros (masked out of each
/// update), the columns past n are zero padding, and zeros stay zero.
static bool potrf_small_kernel(I64 n, const T* a, I64 lda, T* l, I64 ldl, T* work) {
  const I64 ld  = (n + VL - 1) / VL * VL;
  T* restrict u = (T*)(((uintptr_t)work + 63) & ~(uintptr_t)63);
  for (I64 i = 0; i < n; ++i) {
    for (I64 j = i / VL * VL; j < i; ++j)
      u[i * ld + j] = (T)0;
    for (I64 j = n; j < ld; ++j)
      u[i * ld + j] = (T)0;
  }
  for (I64 j = 0; j < n; ++j) // rows of a's lower triangle into columns of U
    for (I64 i = 0; i <= j; ++i)
      u[i * ld + j] = a[j * lda + i];
  for (I64 k = 0; k < n; ++k) {
    T* restrict uk = u + k * ld;
    if (!(uk[k] > (T)0))
      return false;
    const T   d  = sqrt(uk[k]);
    const V   dv = broadcast(d);
    const I64 k0 = k / VL * VL;
    V         v;
    memcpy(&v, uk + k0, sizeof(V));
    v                = VDIV(v, dv);
    VLANE(v, k - k0) = d;
    memcpy(uk + k0, &v, sizeof(V));
    for (I64 j = k0 + VL; j < n; j += VL) {
      memcpy(&v, uk + j, sizeof(V));
      v = VDIV(v, dv);
      memcpy(uk + j, &v, sizeof(V));
    }
    for (I64 i = k + 1; i < n; ++i) {
      T* restrict ui = u + i * ld;
      const I64 i0   = i / VL * VL;
      const V   f    = broadcast(-uk[i]);
      V         x, y, fm;
      memcpy(&fm, head_mask[i - i0], sizeof(V));
      fm = VMUL(fm, f);
      memcpy(&x, uk + i0, sizeof(V));
      memcpy(&y, ui + i0, sizeof(V));
      VMADD(y, fm, x);
      memcpy(ui + i0, &y, sizeof(V));
      for (I64 j = i0 + VL; j < n; j += VL) {
        memcpy(&x, uk + j, sizeof(V));
        memcpy(&y, ui + j, sizeof(V));
        VMADD(y, f, x);
        memcpy(ui + j, &y, sizeof(V));
      }
    }
  }
  for (I64 j = 0; j < n; ++j)
    for (I64 i = 0; i <= j; ++i)
      l[j * ldl + i] = u[i * ld + j];
  return true;
}

#endif

#undef Job
#undef KC
#undef MC
#undef MR
#undef NC
#undef NR
#undef NV
#undef V
#undef VL
#undef align_rows
#undef axpy_kernel
#undef broadcast
#undef compute_task
#undef depth_step
#undef dot_kernel
#undef dot_unit
#undef gemm_packed
#undef gemm_packed_mt
#undef gemv_finish
#undef gemv_kernel
#undef gemv_n_unit
#undef gemv_pair_kernel
#undef head_mask
#undef kMinTaskFlop
#undef kSerialPackElems
#undef macro_kernel
#undef macro_kernel_direct
#undef max_i
#undef micro_kernel
#undef micro_kernel_strided
#undef min_i
#undef pack_a
#undef pack_b
#undef pack_range
#undef compute_range
#undef pack_task
#undef potrf_small_kernel
#undef scal_kernel
#undef scale_c
#undef trsm_rows_kernel
#undef trsm_rows_strip
#undef T
#undef VLANE
#undef VADD
#undef VMUL
#undef VDIV
#undef VMADD
