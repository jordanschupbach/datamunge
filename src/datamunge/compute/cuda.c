/** @file cuda.c
 *  @brief CUDA Driver API executor, PTX programs and in-house GEMM for C compute contexts. */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>

#include "gpu.h"

#if defined(DATAMUNGE_ENABLE_CUDA) && !defined(_WIN32)
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>

#include "../base/platform/dl.h"
#include "cuda_blas_ptx.h"

#ifdef DATAMUNGE_ENABLE_CUBLAS
#include <cublas_v2.h>
#endif

/** @brief CUDA result code from the stable Driver ABI. */
typedef int Result;
/** @brief Device address from the 64-bit CUDA Driver ABI. */
typedef uint64_t DevicePointer;

/** @brief Retained driver library and resolved versioned entry points. */
typedef struct Driver {
  void* library; /**< Native driver shared library. */

  /** @brief Native cuInit entrypoint initializes the driver before device discovery. */
  Result (*init)(unsigned);

  /** @brief Native cuDeviceGetCount. */
  Result (*device_count)(int*);

  /** @brief Native cuDeviceGet. */
  Result (*device_get)(int*, int);

  /** @brief Native cuDeviceGetName. */
  Result (*device_name)(char*, int, int);

  /** @brief Native cuDeviceGetAttribute. */
  Result (*device_attribute)(int*, int, int);

  /** @brief Native Stable cuCtxCreate_v2 ABI. */
  Result (*context_create)(void**, unsigned, int);

  /** @brief Native cuCtxDestroy_v2. */
  Result (*context_destroy)(void*);

  /** @brief Native cuCtxPushCurrent_v2. */
  Result (*push)(void*);

  /** @brief Native cuCtxPopCurrent_v2. */
  Result (*pop)(void**);

  /** @brief Native cuMemAlloc_v2. */
  Result (*allocate)(DevicePointer*, size_t);

  /** @brief Native cuMemFree_v2. */
  Result (*free)(DevicePointer);

  /** @brief Native cuMemcpyHtoD_v2. */
  Result (*upload)(DevicePointer, const void*, size_t);

  /** @brief Native cuMemcpyDtoH_v2. */
  Result (*download)(void*, DevicePointer, size_t);

  /** @brief Native cuMemcpyDtoD_v2. */
  Result (*copy)(DevicePointer, DevicePointer, size_t);

  /** @brief Native cuMemsetD8_v2. */
  Result (*fill)(DevicePointer, unsigned char, size_t);

  /** @brief Native cuModuleLoadDataEx. */
  Result (*module_load)(void**, const void*, unsigned, int*, void**);

  /** @brief Native cuModuleUnload. */
  Result (*module_unload)(void*);

  /** @brief Native cuModuleGetFunction. */
  Result (*function)(void**, void*, const char*);

  /** @brief Native cuLaunchKernel dispatches a module function with explicit grid/block dimensions. */
  Result (*launch)(
      void*,
      unsigned,
      unsigned,
      unsigned,
      unsigned,
      unsigned,
      unsigned,
      unsigned,
      void*,
      void**,
      void**); /**< cuLaunchKernel. */

  /** @brief Native cuCtxSynchronize. */
  Result (*synchronize)(void);

  /** @brief Native cuGetErrorString. */
  Result (*error_string)(Result, const char**);

  /** @brief Native cuOccupancyMaxActiveBlocksPerMultiprocessor (GEMM planning). */
  Result (*occupancy)(int*, void*, int, size_t);
} Driver;

/** @brief Resolve a required function or release the partial driver and return its diagnostic. */
#define LOAD_DRIVER(driver, field, type, name)   do {     (driver)->field = (type)datamunge_dl_symbol((driver)->library, name);     if (!(driver)->field) {       datamunge_dl_close((driver)->library);       (driver)->library = NULL;       return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "missing CUDA driver symbol: %s", name);     }   } while (0)

/** @brief Open the selected CUDA driver and resolve the operations used by the executor. */
static datamunge_status driver_open(Driver* d) {
  const char* override = getenv("DATAMUNGE_CUDA_DRIVER_LIBRARY");
  if (override && *override) {
    d->library = datamunge_dl_try_open(override);
  } else {
    d->library = datamunge_dl_try_open("libcuda.so.1");
    if (!d->library) d->library = datamunge_dl_try_open("/run/opengl-driver/lib/libcuda.so.1");
  }
  if (!d->library) {
    const char* error = datamunge_dl_error();
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CUDA driver unavailable: %s", error ? error : "unknown error");
  }
  LOAD_DRIVER(d, init, Result (*)(unsigned), "cuInit");
  LOAD_DRIVER(d, device_count, Result (*)(int*), "cuDeviceGetCount");
  LOAD_DRIVER(d, device_get, Result (*)(int*, int), "cuDeviceGet");
  LOAD_DRIVER(d, device_name, Result (*)(char*, int, int), "cuDeviceGetName");
  LOAD_DRIVER(d, device_attribute, Result (*)(int*, int, int), "cuDeviceGetAttribute");
  LOAD_DRIVER(d, context_create, Result (*)(void**, unsigned, int), "cuCtxCreate_v2");
  LOAD_DRIVER(d, context_destroy, Result (*)(void*), "cuCtxDestroy_v2");
  LOAD_DRIVER(d, push, Result (*)(void*), "cuCtxPushCurrent_v2");
  LOAD_DRIVER(d, pop, Result (*)(void**), "cuCtxPopCurrent_v2");
  LOAD_DRIVER(d, allocate, Result (*)(DevicePointer*, size_t), "cuMemAlloc_v2");
  LOAD_DRIVER(d, free, Result (*)(DevicePointer), "cuMemFree_v2");
  LOAD_DRIVER(d, upload, Result (*)(DevicePointer, const void*, size_t), "cuMemcpyHtoD_v2");
  LOAD_DRIVER(d, download, Result (*)(void*, DevicePointer, size_t), "cuMemcpyDtoH_v2");
  LOAD_DRIVER(d, copy, Result (*)(DevicePointer, DevicePointer, size_t), "cuMemcpyDtoD_v2");
  LOAD_DRIVER(d, fill, Result (*)(DevicePointer, unsigned char, size_t), "cuMemsetD8_v2");
  LOAD_DRIVER(d, module_load, Result (*)(void**, const void*, unsigned, int*, void**), "cuModuleLoadDataEx");
  LOAD_DRIVER(d, module_unload, Result (*)(void*), "cuModuleUnload");
  LOAD_DRIVER(d, function, Result (*)(void**, void*, const char*), "cuModuleGetFunction");
  LOAD_DRIVER(d, launch, Result (*)(void*, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned,
                                    unsigned, void*, void**, void**), "cuLaunchKernel");
  LOAD_DRIVER(d, synchronize, Result (*)(void), "cuCtxSynchronize");
  LOAD_DRIVER(d, error_string, Result (*)(Result, const char**), "cuGetErrorString");
  LOAD_DRIVER(d, occupancy, Result (*)(int*, void*, int, size_t), "cuOccupancyMaxActiveBlocksPerMultiprocessor");
  return DATAMUNGE_OK;
}
#undef LOAD_DRIVER

/** @brief Return the driver's description of a result with a fallback when unavailable. */
static const char* result_text(const Driver* d, Result result) {
  const char* text = NULL;
  d->error_string(result, &text);
  return text ? text : "unknown CUDA error";
}

/** @brief Record the operation and native status on a CUDA failure. */
static datamunge_status check(const Driver* d, Result result, const char* operation) {
  return result == 0 ? DATAMUNGE_OK
      : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: %s (CUDA error %d)", operation, result_text(d, result), result);
}

/** @brief Load a PTX module and append the compiler log to a driver failure. */
static datamunge_status load_module(const Driver* d, const char* operation, const char* ptx, void** module) {
  char log[4096] = {0};
  int options[] = {5, 6}; /* CUDA JIT error log and log capacity. */
  void* values[] = {log, (void*)(uintptr_t)sizeof(log)};
  const Result result = d->module_load(module, ptx, 2, options, values);
  log[sizeof(log) - 1] = '\0';
  return result == 0 ? DATAMUNGE_OK : datamunge_error(DATAMUNGE_RUNTIME_ERROR,
      "%s: %s (CUDA error %d): %s", operation, result_text(d, result), result, log);
}

/** @brief Initialize the driver and obtain the count of visible ordinals. */
static datamunge_status visible_devices(const Driver* d, uint32_t* out) {
  DATAMUNGE_TRY(check(d, d->init(0), "cuInit"));
  int count = 0;
  DATAMUNGE_TRY(check(d, d->device_count(&count), "cuDeviceGetCount"));
  *out = (uint32_t)count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_compute_cuda_device_count(uint32_t* out) {
  Driver driver = {0};
  DATAMUNGE_TRY(driver_open(&driver));
  const datamunge_status status = visible_devices(&driver, out);
  datamunge_dl_close(driver.library);
  return status;
}

/** @brief By-value parameter block for the gemm_* kernels. */
typedef struct GemmParameters {
  uint64_t m; /**< Product rows. */
  uint64_t n; /**< Product columns. */
  uint64_t k; /**< Inner dimension. */
  uint64_t lda; /**< Left leading dimension. */
  uint64_t ldb; /**< Right leading dimension. */
  uint64_t ldc; /**< Output leading dimension. */
  uint32_t transpose_a; /**< Whether to transpose the left input. */
  uint32_t transpose_b; /**< Whether to transpose the right input. */
  double alpha; /**< Scale on the computed product. */
  double beta;  /**< Scale on the previous destination. */
  uint64_t whole;  /**< Number of tiles computed in one block. */
  uint64_t splits; /**< Number of blocks per split tile. */
  uint64_t kchunk; /**< Inner elements per split block. */
} GemmParameters;
_Static_assert(sizeof(GemmParameters) == 96, "GemmParameters must match shaders/compute/blas.cu");

/** @brief By-value parameter block for the reduce_* kernels. */
typedef struct ReduceParameters {
  uint64_t m;   /**< Output rows. */
  uint64_t n;   /**< Output columns. */
  uint64_t ldc; /**< Output leading dimension. */
  uint64_t bm;     /**< Rows per tile. */
  uint64_t bn;     /**< Columns per tile. */
  uint64_t whole;  /**< Leading tiles needing no reduction. */
  uint64_t splits; /**< Partial slabs per split tile. */
  uint64_t count;  /**< Output vectors covered by the reduction. */
  double alpha; /**< Scale on the reduced product. */
  double beta;  /**< Scale on the previous destination. */
} ReduceParameters;
_Static_assert(sizeof(ReduceParameters) == 80, "ReduceParameters must match shaders/compute/blas.cu");

/** @brief One CUDA GEMM entry with its tile, block shape and fitted timing constants. */
typedef struct GemmKernel {
  const char* entry;  /**< PTX entry name. */
  uint64_t bm;       /**< Rows per output tile. */
  uint64_t bn;       /**< Columns per output tile. */
  unsigned threads;   /**< Threads per block. */
  bool f32;           /**< Whether this entry accepts Float32 operands. */
  double a;           /**< Fitted fixed launch time in microseconds. */
  double b;           /**< Fitted microseconds per inner element per resident wave. */
  void* function;     /**< Driver function after successful module preparation. */
  int occupancy;      /**< Resident blocks per multiprocessor. */
} GemmKernel;

/** @brief Deterministically chosen entry and whole/split tile layout. */
typedef struct GemmPlan {
  const GemmKernel* kernel;       /**< Selected GEMM entry. */
  uint64_t whole;          /**< Leading tiles computed without a reduction. */
  uint64_t splits;         /**< Blocks per split tile. */
  uint64_t kchunk;         /**< Inner elements per split block. */
} GemmPlan;

/** @brief Shape key and cached plan, with a null kernel marking an empty slot. */
typedef struct PlanEntry {
  uint64_t m;      /**< Product rows. */
  uint64_t n;      /**< Product columns. */
  uint64_t k;      /**< Product inner dimension. */
  bool f32;        /**< Float32 precision selector. */
  GemmPlan plan;   /**< Cached launch choice. */
} PlanEntry;

/** @brief Fixed cache limits preserving eviction after 256 distinct shapes. */
enum {
  PLAN_CAPACITY = 512, /**< Power-of-two bucket count. */
  PLAN_LIMIT = 256     /**< Number of plans stored before clearing. */
};

/** @brief CUDA state owned by one C compute context. */
typedef struct CudaDevice {
  Driver driver;                               /**< Immutable after connection. */
  void* context;                               /**< Native CUDA context. */
  void* gemm_module;                           /**< Lazily loaded in-house GEMM module. */
  GemmKernel kernels[6];                       /**< Supported tilings and runtime occupancy. */
  void* reduce_f32;                            /**< Float32 split-K reduction. */
  void* reduce_f64;                            /**< Float64 split-K reduction. */
  int multiprocessors;                         /**< Device multiprocessor count, at least one. */
  DevicePointer workspace;                     /**< Reusable split-K slabs. */
  size_t workspace_bytes;                      /**< Capacity of the current workspace. */
  PlanEntry plans[PLAN_CAPACITY];              /**< Shape-keyed plan cache. */
  size_t plan_count;                           /**< Number of occupied buckets. */
#ifdef DATAMUNGE_ENABLE_CUBLAS
  bool use_cublas;                             /**< Explicit comparison path requested at creation. */
  cublasHandle_t blas;                         /**< Lazy cuBLAS handle bound to this context. */
#endif
} CudaDevice;

/** @brief CUDA allocation retained by its outer C Context. */
typedef struct CudaMemory {
  CudaDevice* owner;    /**< Allocating context retained by the C allocation. */
  DevicePointer address; /**< Native memory address. */
} CudaMemory;

/** @brief CUDA program retained by its outer C Context. */
typedef struct CudaProgram {
  CudaDevice* owner; /**< Context retained by the C program. */
  void* module;      /**< Module returned by the driver. */
  void* function;    /**< Selected entry in that module. */
  uint32_t local[3]; /**< CUDA block dimensions. */
} CudaProgram;

/** @brief Push the selected context without changing the caller's previous context. */
static datamunge_status enter(const CudaDevice* d) {
  return check(&d->driver, d->driver.push(d->context), "cuCtxPushCurrent");
}

/** @brief Restore the previous current context, leaving the operation's status intact. */
static void leave(const CudaDevice* d) {
  void* popped = NULL;
  (void)d->driver.pop(&popped);
}

/** @brief Load the GEMM module and initialize all entries before publishing it. */
static datamunge_status prepare_gemm(CudaDevice* d) {
  if (d->gemm_module) return DATAMUNGE_OK;
  const Driver* driver = &d->driver;
  void* module = NULL;
  DATAMUNGE_TRY(load_module(driver, "cuModuleLoadDataEx(gemm)", datamunge_compute_blas_ptx, &module));
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; status == DATAMUNGE_OK && i < sizeof(d->kernels) / sizeof(d->kernels[0]); ++i) {
    GemmKernel* kernel = &d->kernels[i];
    status = check(driver, driver->function(&kernel->function, module, kernel->entry), "cuModuleGetFunction(gemm)");
    if (status == DATAMUNGE_OK) status = check(driver,
        driver->occupancy(&kernel->occupancy, kernel->function, (int)kernel->threads, 0),
        "cuOccupancyMaxActiveBlocksPerMultiprocessor(gemm)");
    if (kernel->occupancy < 1) kernel->occupancy = 1;
  }
  if (status == DATAMUNGE_OK)
    status = check(driver, driver->function(&d->reduce_f32, module, "reduce_f32"), "cuModuleGetFunction(reduce_f32)");
  if (status == DATAMUNGE_OK)
    status = check(driver, driver->function(&d->reduce_f64, module, "reduce_f64"), "cuModuleGetFunction(reduce_f64)");
  if (status == DATAMUNGE_OK) d->gemm_module = module;
  else (void)driver->module_unload(module);
  return status;
}

/** @brief Grow the persistent split-K workspace while holding the CUDA context. */
static datamunge_status ensure_workspace(CudaDevice* d, size_t bytes) {
  if (bytes <= d->workspace_bytes) return DATAMUNGE_OK;
  if (d->workspace) (void)d->driver.free(d->workspace);
  d->workspace = 0;
  d->workspace_bytes = 0;
  DATAMUNGE_TRY(check(&d->driver, d->driver.allocate(&d->workspace, bytes), "cuMemAlloc(gemm workspace)"));
  d->workspace_bytes = bytes;
  return DATAMUNGE_OK;
}

/** @brief Model the busiest multiprocessor's full and partial waves. */
static double rounds(const GemmKernel* g, uint64_t sms, uint64_t occ, uint64_t blocks, double kc) {
  const uint64_t per = (blocks + sms - 1) / sms;
  return g->b * kc * ((double)(per / occ) + sqrt((double)(per % occ) / (double)occ));
}

/** @brief Evaluate one whole/split layout under the 64 MiB split-workspace limit. */
static void consider(const GemmKernel* g, uint64_t sms, uint64_t occ, uint64_t tiles, uint64_t k,
                     double width, uint64_t whole, uint64_t splits, GemmPlan* best, double* best_time) {
  uint64_t kchunk = k;
  if (splits > 1) {
    kchunk = ((k + splits - 1) / splits + 15) / 16 * 16;
    splits = (k + kchunk - 1) / kchunk;
  }
  if (splits <= 1) {
    whole = tiles;
    splits = 1;
    kchunk = k;
  }
  const double slabs = (double)(tiles - whole) * (double)(g->bm * g->bn) * width;
  if (slabs * (double)splits > (double)(64u << 20)) return;
  double time = g->a + rounds(g, sms, occ, whole, (double)k);
  if (whole < tiles)
    time += rounds(g, sms, occ, (tiles - whole) * splits, (double)kchunk) + 2 + slabs * (double)(splits + 1) / 2.5e6;
  if (!best->kernel || time < *best_time) {
    *best = (GemmPlan){g, whole, splits, kchunk};
    *best_time = time;
  }
}

/** @brief Return the matching cache bucket or the next available slot. */
static PlanEntry* plan_slot(CudaDevice* d, uint64_t m, uint64_t n, uint64_t k, bool f32) {
  uint64_t hash = m * UINT64_C(0x9e3779b97f4a7c15) ^ n * UINT64_C(0xbf58476d1ce4e5b9) ^
                  k * UINT64_C(0x94d049bb133111eb) ^ (uint64_t)f32;
  size_t slot = (size_t)(hash ^ (hash >> 32)) & (PLAN_CAPACITY - 1);
  while (d->plans[slot].plan.kernel) {
    PlanEntry* entry = &d->plans[slot];
    if (entry->m == m && entry->n == n && entry->k == k && entry->f32 == f32) return entry;
    slot = (slot + 1) & (PLAN_CAPACITY - 1);
  }
  return &d->plans[slot];
}

/** @brief Pick and cache the fastest modeled tile and split layout, in original tie-breaking order. */
static GemmPlan plan(CudaDevice* d, uint64_t m, uint64_t n, uint64_t k, bool f32) {
  PlanEntry* entry = plan_slot(d, m, n, k, f32);
  if (entry->plan.kernel) return entry->plan;
  const uint64_t sms = (uint64_t)d->multiprocessors;
  const double width = f32 ? sizeof(float) : sizeof(double);
  GemmPlan best = {0};
  double best_time = 0;
  for (size_t i = 0; i < sizeof(d->kernels) / sizeof(d->kernels[0]); ++i) {
    const GemmKernel* g = &d->kernels[i];
    if (g->f32 != f32) continue;
    const uint64_t occ = (uint64_t)g->occupancy;
    const uint64_t tiles = ((m + g->bm - 1) / g->bm) * ((n + g->bn - 1) / g->bn);
    const uint64_t slots = sms * occ;
    consider(g, sms, occ, tiles, k, width, tiles, 1, &best, &best_time);
    for (uint64_t splits = 2; splits <= 64 && k / splits >= 32; ++splits) {
      if (tiles < slots)
        consider(g, sms, occ, tiles, k, width, 0, splits, &best, &best_time);
      else if (tiles % slots)
        consider(g, sms, occ, tiles, k, width, tiles / slots * slots, splits, &best, &best_time);
    }
  }
  if (d->plan_count >= PLAN_LIMIT) {
    memset(d->plans, 0, sizeof(d->plans));
    d->plan_count = 0;
    entry = plan_slot(d, m, n, k, f32);
  }
  *entry = (PlanEntry){m, n, k, f32, best};
  ++d->plan_count;
  return best;
}

/** @brief Run the packed product and, for split tiles, the ordered reduction. */
static datamunge_status gemm(CudaDevice* d, DevicePointer c, DevicePointer a, DevicePointer b,
                            const datamunge_compute_MatrixProduct* product) {
  DATAMUNGE_TRY(prepare_gemm(d));
  const bool f32 = product->type == DATAMUNGE_COMPUTE_FLOAT32;
  const uint64_t m = product->rows, n = product->columns, k = product->inner;
  const uint64_t width = f32 ? sizeof(float) : sizeof(double);
  const GemmPlan p = plan(d, m, n, k, f32);
  const GemmKernel* g = p.kernel;
  const uint64_t tiles = ((m + g->bm - 1) / g->bm) * ((n + g->bn - 1) / g->bn);
  const uint64_t split_tiles = tiles - p.whole;
  const uint64_t blocks = p.whole + split_tiles * p.splits;
  if (blocks > UINT64_C(0x7fffffff))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "matmul: product too large for one native launch");
  GemmParameters parameters = {m, n, k, product->transpose_a ? m : k, product->transpose_b ? k : n, n,
                               product->transpose_a ? 1u : 0u, product->transpose_b ? 1u : 0u,
                               1.0, 0.0, p.whole, p.splits, p.kchunk};
  DevicePointer workspace = 0;
  if (split_tiles) {
    DATAMUNGE_TRY(ensure_workspace(d, (size_t)(split_tiles * p.splits * g->bm * g->bn * width)));
    workspace = d->workspace;
  }
  const Driver* driver = &d->driver;
  void* args[] = {&a, &b, &c, &workspace, &parameters};
  DATAMUNGE_TRY(check(driver, driver->launch(g->function, (unsigned)blocks, 1, 1, g->threads, 1, 1,
                                            0, NULL, args, NULL), "cuLaunchKernel(gemm)"));
  if (!split_tiles) return DATAMUNGE_OK;

  const uint64_t vectors = split_tiles * g->bm * g->bn / (f32 ? 4u : 2u);
  ReduceParameters r = {m, n, n, g->bm, g->bn, p.whole, p.splits, vectors, 1.0, 0.0};
  void* reduce_args[] = {&workspace, &c, &r};
  /* A block has at most 256 threads across groups of eight chunks. */
  const uint64_t groups = (p.splits + 7) / 8;
  uint64_t x = 32 * (8 / groups);
  while (x > 32 && (vectors + x - 1) / x < 8 * (uint64_t)d->multiprocessors) x /= 2;
  return check(driver, driver->launch(f32 ? d->reduce_f32 : d->reduce_f64,
      (unsigned)((vectors + x - 1) / x), 1, 1, (unsigned)x, (unsigned)groups, 1, 0,
      NULL, reduce_args, NULL), "cuLaunchKernel(gemm reduce)");
}

#ifdef DATAMUNGE_ENABLE_CUBLAS
/** @brief Convert a cuBLAS result to the original runtime diagnostic. */
static datamunge_status check_blas(cublasStatus_t status, const char* operation) {
  return status == CUBLAS_STATUS_SUCCESS ? DATAMUNGE_OK
      : datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s: cuBLAS status %d", operation, (int)status);
}

/** @brief Create a cuBLAS handle with prescribed Float32/Float64 arithmetic. */
static datamunge_status prepare_blas(CudaDevice* d) {
  if (d->blas) return DATAMUNGE_OK;
  cublasHandle_t handle = NULL;
  DATAMUNGE_TRY(check_blas(cublasCreate(&handle), "cublasCreate"));
  const datamunge_status status = check_blas(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "cublasSetMathMode");
  if (status == DATAMUNGE_OK) d->blas = handle;
  else (void)cublasDestroy(handle);
  return status;
}

/** @brief Run the optional cuBLAS comparison path with row-major operands. */
static datamunge_status cublas_gemm(CudaDevice* d, DevicePointer c, DevicePointer a, DevicePointer b,
                                  const datamunge_compute_MatrixProduct* product) {
  DATAMUNGE_TRY(prepare_blas(d));
  const int m = (int)product->rows, n = (int)product->columns, k = (int)product->inner;
  const cublasOperation_t ta = product->transpose_a ? CUBLAS_OP_T : CUBLAS_OP_N;
  const cublasOperation_t tb = product->transpose_b ? CUBLAS_OP_T : CUBLAS_OP_N;
  const int lda = product->transpose_a ? m : k, ldb = product->transpose_b ? k : n;
  /* Packed row-major C as a column-major C^T is op(B)^T op(A)^T. */
  if (product->type == DATAMUNGE_COMPUTE_FLOAT32) {
    const float one = 1, zero = 0;
    return check_blas(cublasSgemm(d->blas, tb, ta, n, m, k, &one,
        (const float*)(uintptr_t)b, ldb, (const float*)(uintptr_t)a, lda, &zero,
        (float*)(uintptr_t)c, n), "cublasSgemm");
  }
  const double one = 1, zero = 0;
  return check_blas(cublasDgemm(d->blas, tb, ta, n, m, k, &one,
      (const double*)(uintptr_t)b, ldb, (const double*)(uintptr_t)a, lda, &zero,
      (double*)(uintptr_t)c, n), "cublasDgemm");
}
#endif

/** @brief Destroy native context resources before unloading the driver. */
static void release_device(void* device) {
  CudaDevice* d = device;
  if (d->context) {
    if (d->driver.push(d->context) == 0) {
      if (d->workspace) (void)d->driver.free(d->workspace);
      if (d->gemm_module) (void)d->driver.module_unload(d->gemm_module);
#ifdef DATAMUNGE_ENABLE_CUBLAS
      if (d->blas) (void)cublasDestroy(d->blas);
#endif
      leave(d);
    }
    (void)d->driver.context_destroy(d->context);
  }
  datamunge_dl_close(d->driver.library);
  datamunge_free(d);
}

/** @brief Allocate a CUDA buffer with at least one physical byte. */
static datamunge_status allocate(void* device, size_t bytes, void** out) {
  CudaDevice* d = device;
  CudaMemory* memory = datamunge_calloc(1, sizeof(*memory));
  if (!memory) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CUDA buffer metadata");
  memory->owner = d;
  datamunge_status status = enter(d);
  if (status == DATAMUNGE_OK) {
    status = check(&d->driver, d->driver.allocate(&memory->address, bytes ? bytes : 1), "cuMemAlloc");
    leave(d);
  }
  if (status == DATAMUNGE_OK) *out = memory;
  else datamunge_free(memory);
  return status;
}

/** @brief Release a CUDA buffer on its owning context. */
static void release_allocation(void* allocation) {
  CudaMemory* memory = allocation;
  CudaDevice* d = memory->owner;
  if (d->driver.push(d->context) == 0) {
    if (memory->address) (void)d->driver.free(memory->address);
    leave(d);
  }
  datamunge_free(memory);
}

/** @brief Resolve an owned allocation view to its native device address. */
static datamunge_status address(const CudaDevice* d, datamunge_compute_GpuArgument argument, DevicePointer* out) {
  const CudaMemory* memory = argument.allocation;
  if (!memory || memory->owner != d)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "foreign CUDA allocation");
  *out = memory->address + argument.offset;
  return DATAMUNGE_OK;
}

/** @brief Copy a host byte range to a CUDA buffer. */
static datamunge_status upload(void* device, datamunge_compute_GpuArgument dst, const void* src, size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  CudaDevice* d = device;
  DevicePointer target = 0;
  DATAMUNGE_TRY(address(d, dst, &target));
  DATAMUNGE_TRY(enter(d));
  const datamunge_status status = check(&d->driver, d->driver.upload(target, src, bytes), "cuMemcpyHtoD");
  leave(d);
  return status;
}

/** @brief Copy a CUDA buffer to a host byte range. */
static datamunge_status download(void* device, void* dst, datamunge_compute_GpuArgument src, size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  CudaDevice* d = device;
  DevicePointer source = 0;
  DATAMUNGE_TRY(address(d, src, &source));
  DATAMUNGE_TRY(enter(d));
  const datamunge_status status = check(&d->driver, d->driver.download(dst, source, bytes), "cuMemcpyDtoH");
  leave(d);
  return status;
}

/** @brief Copy a disjoint CUDA byte range, treating identical views as a no-op. */
static datamunge_status copy(void* device, datamunge_compute_GpuArgument dst, datamunge_compute_GpuArgument src,
                            size_t bytes) {
  if (!bytes) return DATAMUNGE_OK;
  CudaDevice* d = device;
  DevicePointer target = 0, source = 0;
  DATAMUNGE_TRY(address(d, dst, &target));
  DATAMUNGE_TRY(address(d, src, &source));
  DATAMUNGE_TRY(enter(d));
  datamunge_status status = DATAMUNGE_OK;
  if (target != source) {
    const DevicePointer distance = target < source ? source - target : target - source;
    status = dst.allocation == src.allocation && bytes > distance
        ? datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "overlapping GPU copies require a temporary buffer")
        : check(&d->driver, d->driver.copy(target, source, bytes), "cuMemcpyDtoD");
  }
  leave(d);
  return status;
}

/** @brief Fill a CUDA allocation view with a byte value. */
static datamunge_status fill(void* device, datamunge_compute_GpuArgument dst, uint8_t byte) {
  if (!dst.size) return DATAMUNGE_OK;
  CudaDevice* d = device;
  DevicePointer target = 0;
  DATAMUNGE_TRY(address(d, dst, &target));
  DATAMUNGE_TRY(enter(d));
  const datamunge_status status = check(&d->driver, d->driver.fill(target, byte, dst.size), "cuMemsetD8");
  leave(d);
  return status;
}

/** @brief CUDA contexts always support the in-house product. */
static int supports_matmul(void* device) {
  (void)device;
  return 1;
}

/** @brief Execute a validated product, including zero inner dimensions, in the current scope. */
static datamunge_status matmul_current(CudaDevice* d, datamunge_compute_GpuArgument dst,
                                      datamunge_compute_GpuArgument a, datamunge_compute_GpuArgument b,
                                      const datamunge_compute_MatrixProduct* product) {
  if (!product->rows || !product->columns) return DATAMUNGE_OK;
  DevicePointer c = 0;
  DATAMUNGE_TRY(address(d, dst, &c));
  if (!product->inner) {
    const size_t bytes = product->rows * product->columns *
                         (product->type == DATAMUNGE_COMPUTE_FLOAT32 ? sizeof(float) : sizeof(double));
    DATAMUNGE_TRY(check(&d->driver, d->driver.fill(c, 0, bytes), "cuMemsetD8"));
  } else {
    DevicePointer left = 0, right = 0;
    DATAMUNGE_TRY(address(d, a, &left));
    DATAMUNGE_TRY(address(d, b, &right));
#ifdef DATAMUNGE_ENABLE_CUBLAS
    if (d->use_cublas) DATAMUNGE_TRY(cublas_gemm(d, c, left, right, product));
    else
#endif
    DATAMUNGE_TRY(gemm(d, c, left, right, product));
  }
  return check(&d->driver, d->driver.synchronize(), "cuCtxSynchronize");
}

/** @brief Scope one synchronous matrix product to its CUDA context. */
static datamunge_status matmul(void* device, datamunge_compute_GpuArgument dst, datamunge_compute_GpuArgument a,
                              datamunge_compute_GpuArgument b, const datamunge_compute_MatrixProduct* product) {
  CudaDevice* d = device;
  DATAMUNGE_TRY(enter(d));
  const datamunge_status status = matmul_current(d, dst, a, b, product);
  leave(d);
  return status;
}

/** @brief Compile a native PTX entry and retain its module with the program. */
static datamunge_status program(void* device, const datamunge_compute_KernelSource* source, void** out) {
  if (!source->ptx || !source->ptx_size || memchr(source->ptx, '\0', source->ptx_size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CUDA program requires nonempty PTX text");
  CudaDevice* d = device;
  char* ptx = NULL;
  char* entry = NULL;
  CudaProgram* p = datamunge_calloc(1, sizeof(*p));
  if (!p) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CUDA program metadata");
  p->owner = d;
  memcpy(p->local, source->local_size, sizeof(p->local));
  datamunge_status status = datamunge_text_dup(datamunge_text_n(source->ptx, source->ptx_size), &ptx);
  if (status == DATAMUNGE_OK)
    status = datamunge_text_dup(datamunge_text_n(source->entry, source->entry_size), &entry);
  if (status == DATAMUNGE_OK) status = enter(d);
  if (status == DATAMUNGE_OK) {
    const Driver* driver = &d->driver;
    status = load_module(driver, "cuModuleLoadDataEx", ptx, &p->module);
    if (status == DATAMUNGE_OK)
      status = check(driver, driver->function(&p->function, p->module, entry), "cuModuleGetFunction");
    if (status != DATAMUNGE_OK && p->module) (void)driver->module_unload(p->module);
    leave(d);
  }
  datamunge_free(entry);
  datamunge_free(ptx);
  if (status == DATAMUNGE_OK) *out = p;
  else datamunge_free(p);
  return status;
}

/** @brief Release a kernel's loaded module on its compiling context. */
static void release_program(void* program) {
  CudaProgram* p = program;
  CudaDevice* d = p->owner;
  if (d->driver.push(d->context) == 0) {
    if (p->module) (void)d->driver.module_unload(p->module);
    leave(d);
  }
  datamunge_free(p);
}

/** @brief Bind validated allocation views and a parameter block and launch synchronously. */
static datamunge_status dispatch(void* device, void* program,
                                 const datamunge_compute_GpuArgument* buffers, size_t count,
                                 const void* parameters, size_t bytes, const uint32_t groups[3]) {
  CudaDevice* d = device;
  const CudaProgram* p = program;
  if (!p || p->owner != d) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "foreign CUDA program");
  /* The common program validator caps the layout at 32 buffers. */
  DevicePointer pointers[32];
  void* args[33];
  for (size_t i = 0; i < count; ++i) {
    DATAMUNGE_TRY(address(d, buffers[i], &pointers[i]));
    args[i] = &pointers[i];
  }
  if (bytes) args[count] = (void*)parameters;
  DATAMUNGE_TRY(enter(d));
  const Driver* driver = &d->driver;
  datamunge_status status = check(driver, driver->launch(p->function, groups[0], groups[1], groups[2],
      p->local[0], p->local[1], p->local[2], 0, NULL, count || bytes ? args : NULL, NULL), "cuLaunchKernel");
  if (status == DATAMUNGE_OK) status = check(driver, driver->synchronize(), "cuCtxSynchronize");
  leave(d);
  return status;
}

/** @brief Wait for work on the scoped CUDA context. */
static datamunge_status synchronize(void* device) {
  CudaDevice* d = device;
  DATAMUNGE_TRY(enter(d));
  const datamunge_status status = check(&d->driver, d->driver.synchronize(), "cuCtxSynchronize");
  leave(d);
  return status;
}

/** @brief Bind native CUDA operations to the shared C compute context. */
static const datamunge_compute_GpuOps cuda_ops = {
    .release = release_device,
    .allocate = allocate,
    .release_allocation = release_allocation,
    .upload = upload,
    .download = download,
    .copy = copy,
    .fill = fill,
    .supports_matmul = supports_matmul,
    .matmul = matmul,
    .program = program,
    .release_program = release_program,
    .dispatch = dispatch,
    .synchronize = synchronize};

/** @brief Initialize one CUDA device without leaving its context current. */
static datamunge_status initialize_device(CudaDevice* d, uint32_t index, char name[256]) {
  Driver* driver = &d->driver;
  DATAMUNGE_TRY(driver_open(driver));
  uint32_t count = 0;
  DATAMUNGE_TRY(visible_devices(driver, &count));
  if (index >= count) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CUDA device index unavailable");
  int device = 0;
  DATAMUNGE_TRY(check(driver, driver->device_get(&device, (int)index), "cuDeviceGet"));
  DATAMUNGE_TRY(check(driver, driver->device_name(name, 256, device), "cuDeviceGetName"));
  name[255] = '\0';
  DATAMUNGE_TRY(check(driver, driver->device_attribute(&d->multiprocessors, 16, device), "cuDeviceGetAttribute"));
  if (d->multiprocessors < 1) d->multiprocessors = 1;
#ifdef DATAMUNGE_ENABLE_CUBLAS
  const char* choice = getenv("DATAMUNGE_CUDA_GEMM");
  d->use_cublas = choice && strcmp(choice, "cublas") == 0;
#endif
  void* context = NULL;
  DATAMUNGE_TRY(check(driver, driver->context_create(&context, 0, device), "cuCtxCreate_v2"));
  void* popped = NULL;
  const datamunge_status status = check(driver, driver->pop(&popped), "cuCtxPopCurrent");
  if (status == DATAMUNGE_OK) d->context = context;
  else (void)driver->context_destroy(context);
  return status;
}

/** @brief Allocate a native executor and initialize its immutable tiling table. */
static datamunge_status create_device(uint32_t index, char name[256], CudaDevice** out) {
  static const GemmKernel kernels[] = {
      {"gemm_f32_128x256", 128, 256, 256, true, 11.7, 0.1356, NULL, 1},
      {"gemm_f32_128x128", 128, 128, 128, true, 11.3, 0.1474, NULL, 1},
      {"gemm_f32_128x64", 128, 64, 128, true, 9.5, 0.111, NULL, 1},
      {"gemm_f32_64x64", 64, 64, 256, true, 6.5, 0.0795, NULL, 1},
      {"gemm_f32_128x32", 128, 32, 256, true, 5.5, 0.102, NULL, 1},
      {"gemm_f64_64x32", 64, 32, 256, false, 5.8, 0.734, NULL, 1}};
  CudaDevice* device = datamunge_calloc(1, sizeof(*device));
  if (!device) return datamunge_error(DATAMUNGE_NO_MEMORY, "allocating CUDA device metadata");
  memcpy(device->kernels, kernels, sizeof(kernels));
  const datamunge_status status = initialize_device(device, index, name);
  if (status == DATAMUNGE_OK) *out = device;
  else release_device(device);
  return status;
}

datamunge_status datamunge_compute_cuda_probe(uint32_t index, char name[256]) {
  CudaDevice* device = NULL;
  DATAMUNGE_TRY(create_device(index, name, &device));
  release_device(device);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_compute_cuda_context_create(uint32_t index, datamunge_compute_Context** out) {
  CudaDevice* device = NULL;
  char name[256] = {0};
  DATAMUNGE_TRY(create_device(index, name, &device));
  return datamunge_compute_Context_create_gpu((datamunge_compute_Device){DATAMUNGE_COMPUTE_CUDA, index},
                                              &cuda_ops, device, out);
}
#else
/** @brief Preserve the C++ diagnostic for builds without the CUDA Driver backend. */
static datamunge_status unavailable(void) {
#ifdef DATAMUNGE_ENABLE_CUDA
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CUDA backend currently requires a POSIX driver loader");
#else
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "CUDA backend was not enabled at build time");
#endif
}

datamunge_status datamunge_compute_cuda_device_count(uint32_t* out) {
  (void)out;
  return unavailable();
}

datamunge_status datamunge_compute_cuda_probe(uint32_t index, char name[256]) {
  (void)index;
  (void)name;
  return unavailable();
}

datamunge_status datamunge_compute_cuda_context_create(uint32_t index, datamunge_compute_Context** out) {
  (void)index;
  (void)out;
  return unavailable();
}
#endif
