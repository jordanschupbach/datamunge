/** @file context.c
 *  @brief Compute contexts: reference-counted state, a persistent worker pool for CPU
 *         parallel_for, and GPU executors behind the private table in gpu.h (port of
 *         context.cpp). */
#include <datamunge/base/alloc.h>
#include <datamunge/base/text.h>
#include <datamunge/compute/context.h>

#include <limits.h>
#include "../base/platform/atomic.h"
#include <stdbool.h>
#include <string.h>

#include "../base/platform/thread.h"
#include "gpu.h"

struct datamunge_compute_Context {
  atomic_size_t refs;
  datamunge_compute_Device device;
  const datamunge_compute_GpuOps* ops; /* NULL for CPU */
  void* gpu;
  size_t lanes;               /* caller plus worker threads */
  atomic_size_t bytes;        /* logical live allocation bytes */
  datamunge_thread** threads; /* lanes - 1 workers */
  size_t nthreads;
  datamunge_mutex* submission; /* serializes complete jobs from independent callers */
  datamunge_mutex* mutex;      /* protects generation, job and completion/error state */
  datamunge_cond* ready;       /* a fresh job or shutdown */
  datamunge_cond* finished;    /* every worker left the current job */
  bool stop;
  size_t generation, remaining, count;
  atomic_size_t next;
  atomic_bool cancel;
  datamunge_compute_IndexFn function;
  void* user;
  datamunge_status error;
  char* error_message;
};

struct datamunge_compute_Allocation {
  atomic_size_t refs;
  datamunge_compute_Context* context;
  uint8_t* data; /* CPU storage (at least one byte) */
  void* native;  /* GPU allocation */
  size_t size;
};

struct datamunge_compute_Program {
  atomic_size_t refs;
  datamunge_compute_Context* context;
  void* native;
  uint32_t buffers, parameter_bytes;
};

/* ------------------------------------------------------------------ callback scopes */

typedef struct Scope {
  const datamunge_compute_Context* context;
  const struct Scope* previous;
} Scope;

DATAMUNGE_THREAD_STORAGE(const Scope*, scope_storage, NULL)

static bool executing(const datamunge_compute_Context* context) {
  const Scope* const* current = datamunge_thread_require(scope_storage());
  for (const Scope* scope = *current; scope; scope = scope->previous)
    if (scope->context == context) return true;
  return false;
}

/* ------------------------------------------------------------------ workers */

static void execute(datamunge_compute_Context* c) {
  const Scope** current = datamunge_thread_require(scope_storage());
  Scope scope = {c, *current};
  *current = &scope;
  enum { chunk = 16 };
  while (!atomic_load_explicit(&c->cancel, memory_order_relaxed)) {
    size_t begin = atomic_load_explicit(&c->next, memory_order_relaxed), end;
    do {
      if (begin >= c->count) goto done;
      end = begin + (c->count - begin < chunk ? c->count - begin : chunk);
    } while (!atomic_compare_exchange_weak_explicit(&c->next, &begin, end, memory_order_relaxed,
                                                    memory_order_relaxed));
    for (size_t i = begin; i < end && !atomic_load_explicit(&c->cancel, memory_order_relaxed); ++i) {
      const datamunge_status status = c->function(c->user, i);
      if (status != DATAMUNGE_OK) {
        char* message = NULL;
        (void)datamunge_text_dup(datamunge_text_of(datamunge_last_error()), &message);
        datamunge_mutex_lock(c->mutex);
        if (c->error == DATAMUNGE_OK) {
          c->error = status;
          c->error_message = message;
          message = NULL;
        }
        atomic_store_explicit(&c->cancel, true, memory_order_relaxed);
        datamunge_mutex_unlock(c->mutex);
        datamunge_free(message);
        goto done;
      }
    }
  }
done:
  *current = scope.previous;
}

static int worker(void* arg) {
  datamunge_compute_Context* c = (datamunge_compute_Context*)arg;
  size_t seen = 0;
  datamunge_mutex_lock(c->mutex);
  for (;;) {
    while (!c->stop && c->generation == seen) datamunge_cond_wait(c->ready, c->mutex);
    if (c->stop) break;
    seen = c->generation;
    datamunge_mutex_unlock(c->mutex);
    execute(c);
    datamunge_mutex_lock(c->mutex);
    if (--c->remaining == 0) datamunge_cond_signal(c->finished);
  }
  datamunge_mutex_unlock(c->mutex);
  return 0;
}

static void destroy(datamunge_compute_Context* c) {
  if (c->nthreads) {
    datamunge_mutex_lock(c->mutex);
    c->stop = true;
    datamunge_mutex_unlock(c->mutex);
    datamunge_cond_broadcast(c->ready);
  }
  for (size_t i = 0; i < c->nthreads; ++i) (void)datamunge_thread_join(c->threads[i], NULL);
  datamunge_free(c->threads);
  if (c->ops) c->ops->release(c->gpu);
  datamunge_cond_free(c->finished);
  datamunge_cond_free(c->ready);
  datamunge_mutex_free(c->mutex);
  datamunge_mutex_free(c->submission);
  datamunge_free(c->error_message);
  datamunge_free(c);
}

static datamunge_status create(datamunge_compute_Device device, size_t workers, const datamunge_compute_GpuOps* ops,
                               void* native, datamunge_compute_Context** out) {
  datamunge_compute_Context* c = (datamunge_compute_Context*)datamunge_alloc(sizeof *c);
  if (!c) {
    if (ops) ops->release(native);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  }
  memset(c, 0, sizeof *c);
  atomic_init(&c->refs, 1);
  atomic_init(&c->bytes, 0);
  atomic_init(&c->next, 0);
  atomic_init(&c->cancel, false);
  c->device = device;
  c->ops = ops;
  c->gpu = native;
  c->lanes = ops ? 1 : workers;
  datamunge_status status = datamunge_mutex_create(&c->submission);
  if (status == DATAMUNGE_OK) status = datamunge_mutex_create(&c->mutex);
  if (status == DATAMUNGE_OK) status = datamunge_cond_create(&c->ready);
  if (status == DATAMUNGE_OK) status = datamunge_cond_create(&c->finished);
  if (status == DATAMUNGE_OK && c->lanes > 1) {
    c->threads = (datamunge_thread**)datamunge_alloc((c->lanes - 1) * sizeof *c->threads);
    if (!c->threads) status = datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    for (size_t i = 1; i < c->lanes && status == DATAMUNGE_OK; ++i) {
      status = datamunge_thread_start(&c->threads[c->nthreads], worker, c);
      if (status == DATAMUNGE_OK) ++c->nthreads;
    }
  }
  if (status != DATAMUNGE_OK) {
    destroy(c);
    return status;
  }
  *out = c;
  return DATAMUNGE_OK;
}

/* ------------------------------------------------------------------ backends and devices */

datamunge_status datamunge_compute_backend_name(datamunge_compute_Backend backend, const char** out) {
  switch (backend) {
    case DATAMUNGE_COMPUTE_CPU: *out = "cpu"; return DATAMUNGE_OK;
    case DATAMUNGE_COMPUTE_CUDA: *out = "cuda"; return DATAMUNGE_OK;
    case DATAMUNGE_COMPUTE_VULKAN: *out = "vulkan"; return DATAMUNGE_OK;
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "unknown compute backend");
}

datamunge_status datamunge_compute_device_count(datamunge_compute_Backend backend, uint32_t* out) {
  const char* name = NULL;
  DATAMUNGE_TRY(datamunge_compute_backend_name(backend, &name));
#ifdef DATAMUNGE_ENABLE_CUDA
  if (backend == DATAMUNGE_COMPUTE_CUDA) return datamunge_compute_cuda_device_count(out);
#endif
#ifdef DATAMUNGE_ENABLE_VULKAN
  if (backend == DATAMUNGE_COMPUTE_VULKAN) return datamunge_compute_vulkan_device_count(out);
#endif
  if (backend != DATAMUNGE_COMPUTE_CPU)
    return datamunge_error(DATAMUNGE_UNSUPPORTED, "%s backend was not enabled at build time", name);
  *out = 1;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_compute_Context_create(datamunge_compute_Device device, size_t workers,
                                                  datamunge_compute_Context** out) {
  if (!workers) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "compute workers must be positive");
  if (device.backend == DATAMUNGE_COMPUTE_CPU && device.index != 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "CPU device index must be zero");
  const char* name = NULL;
  DATAMUNGE_TRY(datamunge_compute_backend_name(device.backend, &name));
#ifdef DATAMUNGE_ENABLE_CUDA
  if (device.backend == DATAMUNGE_COMPUTE_CUDA) return datamunge_compute_cuda_context_create(device.index, out);
#endif
#ifdef DATAMUNGE_ENABLE_VULKAN
  if (device.backend == DATAMUNGE_COMPUTE_VULKAN) return datamunge_compute_vulkan_context_create(device.index, out);
#endif
  if (device.backend != DATAMUNGE_COMPUTE_CPU)
    return datamunge_error(DATAMUNGE_UNSUPPORTED, "%s backend was not enabled at build time", name);
  return create(device, workers, NULL, NULL, out);
}

datamunge_status datamunge_compute_Context_create_gpu(datamunge_compute_Device device,
                                                      const datamunge_compute_GpuOps* ops, void* native,
                                                      datamunge_compute_Context** out) {
  return create(device, 1, ops, native, out);
}

void datamunge_compute_Context_retain(datamunge_compute_Context* context) {
  atomic_fetch_add_explicit(&context->refs, 1, memory_order_relaxed);
}

void datamunge_compute_Context_release(datamunge_compute_Context* context) {
  if (context && atomic_fetch_sub_explicit(&context->refs, 1, memory_order_acq_rel) == 1) destroy(context);
}

datamunge_compute_Device datamunge_compute_Context_device(const datamunge_compute_Context* context) {
  return context->device;
}

size_t datamunge_compute_Context_workers(const datamunge_compute_Context* context) { return context->lanes; }

size_t datamunge_compute_Context_live_bytes(const datamunge_compute_Context* context) {
  return atomic_load_explicit(&((datamunge_compute_Context*)context)->bytes, memory_order_relaxed);
}

int datamunge_compute_Context_supports_matmul(const datamunge_compute_Context* context) {
  return context->ops && context->ops->supports_matmul(context->gpu);
}

/* ------------------------------------------------------------------ buffers */

datamunge_status datamunge_compute_allocate(datamunge_compute_Context* context, size_t bytes,
                                            datamunge_compute_Buffer* out) {
  datamunge_compute_Allocation* a = (datamunge_compute_Allocation*)datamunge_alloc(sizeof *a);
  if (!a) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  a->data = NULL;
  a->native = NULL;
  if (context->ops) {
    const datamunge_status status = context->ops->allocate(context->gpu, bytes, &a->native);
    if (status != DATAMUNGE_OK) {
      datamunge_free(a);
      return status;
    }
  } else {
    a->data = (uint8_t*)datamunge_alloc(bytes ? bytes : 1);
    if (!a->data) {
      datamunge_free(a);
      return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
    }
  }
  atomic_init(&a->refs, 1);
  a->context = context;
  a->size = bytes;
  datamunge_compute_Context_retain(context);
  atomic_fetch_add_explicit(&context->bytes, bytes, memory_order_relaxed);
  out->allocation = a;
  out->offset = 0;
  out->size = bytes;
  return DATAMUNGE_OK;
}

void datamunge_compute_Buffer_retain(datamunge_compute_Buffer buffer) {
  if (buffer.allocation) atomic_fetch_add_explicit(&buffer.allocation->refs, 1, memory_order_relaxed);
}

void datamunge_compute_Buffer_release(datamunge_compute_Buffer* buffer) {
  datamunge_compute_Allocation* a = buffer->allocation;
  buffer->allocation = NULL;
  buffer->offset = buffer->size = 0;
  if (!a || atomic_fetch_sub_explicit(&a->refs, 1, memory_order_acq_rel) != 1) return;
  datamunge_compute_Context* c = a->context;
  atomic_fetch_sub_explicit(&c->bytes, a->size, memory_order_relaxed);
  if (a->native) c->ops->release_allocation(a->native);
  datamunge_free(a->data);
  datamunge_free(a);
  datamunge_compute_Context_release(c);
}

datamunge_status datamunge_compute_Buffer_device(datamunge_compute_Buffer buffer, datamunge_compute_Device* out) {
  if (!buffer.allocation) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "undefined compute buffer");
  *out = buffer.allocation->context->device;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_compute_Buffer_slice(datamunge_compute_Buffer buffer, size_t offset, size_t size,
                                                datamunge_compute_Buffer* out) {
  if (!buffer.allocation) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "undefined compute buffer");
  if (offset > buffer.size || size > buffer.size - offset)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "compute buffer view bounds");
  out->allocation = buffer.allocation;
  out->offset = buffer.offset + offset;
  out->size = size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_compute_Buffer_host_data(datamunge_compute_Buffer buffer, uint8_t** out) {
  datamunge_compute_Device device;
  DATAMUNGE_TRY(datamunge_compute_Buffer_device(buffer, &device));
  if (device.backend != DATAMUNGE_COMPUTE_CPU)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "GPU buffer has no host pointer");
  *out = buffer.allocation->data + buffer.offset;
  return DATAMUNGE_OK;
}

static int owned(const datamunge_compute_Context* c, datamunge_compute_Buffer b) {
  return b.allocation && b.allocation->context == c;
}

static datamunge_compute_GpuArgument argument(datamunge_compute_Buffer b) {
  datamunge_compute_GpuArgument a;
  a.allocation = b.allocation->native;
  a.offset = b.offset;
  a.size = b.size;
  return a;
}

/* Runs a GPU operation under the submission lock. */
#define SUBMIT(c, call)                          \
  do {                                           \
    datamunge_mutex_lock((c)->submission);       \
    const datamunge_status submit_s_ = (call);   \
    datamunge_mutex_unlock((c)->submission);     \
    return submit_s_;                            \
  } while (0)

datamunge_status datamunge_compute_copy(datamunge_compute_Context* c, datamunge_compute_Buffer destination,
                                        datamunge_compute_Buffer source, size_t bytes) {
  if (!owned(c, destination) || !owned(c, source))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "compute copy requires buffers from this context");
  if (bytes > destination.size || bytes > source.size)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "compute copy bounds");
  if (!c->ops) {
    memmove(destination.allocation->data + destination.offset, source.allocation->data + source.offset, bytes);
    return DATAMUNGE_OK;
  }
  SUBMIT(c, c->ops->copy(c->gpu, argument(destination), argument(source), bytes));
}

datamunge_status datamunge_compute_fill(datamunge_compute_Context* c, datamunge_compute_Buffer buffer, uint8_t value) {
  if (!owned(c, buffer))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "compute fill requires a buffer from this context");
  if (!c->ops) {
    memset(buffer.allocation->data + buffer.offset, value, buffer.size);
    return DATAMUNGE_OK;
  }
  SUBMIT(c, c->ops->fill(c->gpu, argument(buffer), value));
}

datamunge_status datamunge_compute_upload(datamunge_compute_Context* c, datamunge_compute_Buffer destination,
                                          const void* source, size_t bytes) {
  if (!owned(c, destination) || (!source && bytes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid upload ownership/source");
  if (bytes > destination.size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "upload bounds");
  if (!bytes) return DATAMUNGE_OK;
  if (!c->ops) {
    memmove(destination.allocation->data + destination.offset, source, bytes);
    return DATAMUNGE_OK;
  }
  SUBMIT(c, c->ops->upload(c->gpu, argument(destination), source, bytes));
}

datamunge_status datamunge_compute_download(datamunge_compute_Context* c, void* destination,
                                            datamunge_compute_Buffer source, size_t bytes) {
  if (!owned(c, source) || (!destination && bytes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid download ownership/destination");
  if (bytes > source.size) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "download bounds");
  if (!bytes) return DATAMUNGE_OK;
  if (!c->ops) {
    memmove(destination, source.allocation->data + source.offset, bytes);
    return DATAMUNGE_OK;
  }
  SUBMIT(c, c->ops->download(c->gpu, destination, argument(source), bytes));
}

/* ------------------------------------------------------------------ native matrix product */

static datamunge_status product_bytes(size_t x, size_t y, size_t scalar, size_t* out) {
  if (y && x > SIZE_MAX / scalar / y)
    return datamunge_error(DATAMUNGE_OVERFLOW, "native matrix byte count overflow");
  *out = x * y * scalar;
  return DATAMUNGE_OK;
}

static datamunge_status check_matrix_buffer(const datamunge_compute_Context* c, datamunge_compute_Buffer b,
                                            size_t scalar, size_t required) {
  if (!owned(c, b) || b.offset % scalar)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "native matrix buffers must be aligned and owned by this context");
  if (b.size < required) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "native matrix buffer too small");
  return DATAMUNGE_OK;
}

static int overlaps(datamunge_compute_Buffer destination, size_t nc, datamunge_compute_Buffer input, size_t count) {
  if (!nc || !count || input.allocation != destination.allocation) return 0;
  const size_t d = destination.offset, s = input.offset;
  return d <= s ? s - d < nc : d - s < count;
}

datamunge_status datamunge_compute_matmul(datamunge_compute_Context* c, datamunge_compute_Buffer destination,
                                          datamunge_compute_Buffer a, datamunge_compute_Buffer b,
                                          const datamunge_compute_MatrixProduct* p) {
  if (!datamunge_compute_Context_supports_matmul(c))
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "native matrix adapter unavailable; enable CUDA and cuBLAS");
  if (p->type != DATAMUNGE_COMPUTE_FLOAT32 && p->type != DATAMUNGE_COMPUTE_FLOAT64)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid native matrix precision");
  if (p->rows > (size_t)INT_MAX || p->columns > (size_t)INT_MAX || p->inner > (size_t)INT_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "native matrix dimensions exceed INT_MAX");
  const size_t scalar = p->type == DATAMUNGE_COMPUTE_FLOAT32 ? sizeof(float) : sizeof(double);
  size_t na = 0, nb = 0, nc = 0;
  DATAMUNGE_TRY(product_bytes(p->rows, p->inner, scalar, &na));
  DATAMUNGE_TRY(product_bytes(p->inner, p->columns, scalar, &nb));
  DATAMUNGE_TRY(product_bytes(p->rows, p->columns, scalar, &nc));
  DATAMUNGE_TRY(check_matrix_buffer(c, a, scalar, na));
  DATAMUNGE_TRY(check_matrix_buffer(c, b, scalar, nb));
  DATAMUNGE_TRY(check_matrix_buffer(c, destination, scalar, nc));
  if (overlaps(destination, nc, a, na) || overlaps(destination, nc, b, nb))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "native matrix output overlaps an input");
  SUBMIT(c, c->ops->matmul(c->gpu, argument(destination), argument(a), argument(b), p));
}

/* ------------------------------------------------------------------ programs */

datamunge_status datamunge_compute_program(datamunge_compute_Context* c, const datamunge_compute_KernelSource* source,
                                           datamunge_compute_Program** out) {
  if (!c->ops) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "CPU context has no native GPU program compiler");
  if (!source || !source->entry)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid native program layout");
  uint64_t lanes = 1;
  for (int i = 0; i < 3; ++i) {
    const uint32_t n = source->local_size[i];
    if (!n || n > 1024) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid kernel local size");
    lanes *= n;
  }
  if (lanes > 1024 || source->buffers > 32 || source->parameter_bytes > 4096 || source->entry_size == 0 ||
      memchr(source->entry, '\0', source->entry_size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid native program layout");
  datamunge_compute_Program* program = (datamunge_compute_Program*)datamunge_alloc(sizeof *program);
  if (!program) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  datamunge_mutex_lock(c->submission);
  const datamunge_status status = c->ops->program(c->gpu, source, &program->native);
  datamunge_mutex_unlock(c->submission);
  if (status != DATAMUNGE_OK) {
    datamunge_free(program);
    return status;
  }
  atomic_init(&program->refs, 1);
  program->context = c;
  program->buffers = source->buffers;
  program->parameter_bytes = source->parameter_bytes;
  datamunge_compute_Context_retain(c);
  *out = program;
  return DATAMUNGE_OK;
}

void datamunge_compute_Program_retain(datamunge_compute_Program* program) {
  atomic_fetch_add_explicit(&program->refs, 1, memory_order_relaxed);
}

void datamunge_compute_Program_release(datamunge_compute_Program* program) {
  if (!program || atomic_fetch_sub_explicit(&program->refs, 1, memory_order_acq_rel) != 1) return;
  datamunge_compute_Context* c = program->context;
  c->ops->release_program(program->native);
  datamunge_free(program);
  datamunge_compute_Context_release(c);
}

datamunge_status datamunge_compute_dispatch(datamunge_compute_Context* c, const datamunge_compute_Program* program,
                                            const datamunge_compute_Buffer* buffers, size_t count,
                                            const void* parameters, size_t parameter_bytes, const uint32_t groups[3]) {
  if (!program || program->context != c || count != program->buffers || parameter_bytes != program->parameter_bytes ||
      (!parameters && parameter_bytes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid native program/arguments");
  for (int i = 0; i < 3; ++i)
    if (!groups[i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel group dimensions must be positive");
  datamunge_compute_GpuArgument* arguments =
      (datamunge_compute_GpuArgument*)datamunge_alloc((count ? count : 1) * sizeof *arguments);
  if (!arguments) return datamunge_error(DATAMUNGE_NO_MEMORY, "out of memory");
  for (size_t i = 0; i < count; ++i) {
    if (!owned(c, buffers[i]) || !buffers[i].size) {
      datamunge_free(arguments);
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "kernel buffers must be nonempty and owned by this context");
    }
    arguments[i] = argument(buffers[i]);
  }
  datamunge_mutex_lock(c->submission);
  const datamunge_status status =
      c->ops->dispatch(c->gpu, program->native, arguments, count, parameters, parameter_bytes, groups);
  datamunge_mutex_unlock(c->submission);
  datamunge_free(arguments);
  return status;
}

/* ------------------------------------------------------------------ execution */

datamunge_status datamunge_compute_parallel_for(datamunge_compute_Context* c, size_t count,
                                                datamunge_compute_IndexFn function, void* user) {
  if (c->ops)
    return datamunge_error(DATAMUNGE_LOGIC_ERROR, "GPU execution requires a native program, not a host callback");
  if (!function) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "empty compute callback");
  if (executing(c)) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "compute context callback reentry");
  if (!count) return DATAMUNGE_OK;
  datamunge_mutex_lock(c->submission);
  datamunge_mutex_lock(c->mutex);
  c->function = function;
  c->user = user;
  c->count = count;
  atomic_store(&c->next, 0);
  atomic_store(&c->cancel, false);
  c->error = DATAMUNGE_OK;
  c->remaining = c->nthreads;
  ++c->generation;
  datamunge_mutex_unlock(c->mutex);
  datamunge_cond_broadcast(c->ready);
  execute(c);
  datamunge_mutex_lock(c->mutex);
  while (c->remaining != 0) datamunge_cond_wait(c->finished, c->mutex);
  c->function = NULL;
  const datamunge_status error = c->error;
  char* message = c->error_message;
  c->error_message = NULL;
  datamunge_mutex_unlock(c->mutex);
  datamunge_mutex_unlock(c->submission);
  datamunge_status status = DATAMUNGE_OK;
  if (error != DATAMUNGE_OK) status = datamunge_error(error, "%s", message ? message : "");
  datamunge_free(message);
  return status;
}

datamunge_status datamunge_compute_synchronize(datamunge_compute_Context* c) {
  if (executing(c)) return datamunge_error(DATAMUNGE_LOGIC_ERROR, "compute context callback reentry");
  if (!c->ops) {
    /* serialize with running jobs, as the C++ API did */
    datamunge_mutex_lock(c->submission);
    datamunge_mutex_unlock(c->submission);
    return DATAMUNGE_OK;
  }
  SUBMIT(c, c->ops->synchronize(c->gpu));
}
