/** @file profiler.c
 *  @brief Process-wide recording registry, snapshots and reports for NN intervals. */
#include <datamunge/algorithms/fnv_hash.h>
#include <datamunge/base/alloc.h>
#include <datamunge/nn/memory.h>
#include <datamunge/nn/profiler.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>

#include "../base/platform/clock.h"
#include "../base/platform/thread.h"
#include "../base/text_impl.h"

/** @brief Registry mutex published by the first recorder construction. */
static DATAMUNGE_ATOMIC(datamunge_mutex*) registry;
/** @brief Current recorder, readable without locking for the inactive fast path. */
static DATAMUNGE_ATOMIC(datamunge_nn_Profiler*) active;
/** @brief Current session under the registry lock. Zero is reserved for inactive scopes. */
static uint64_t generation;
/** @brief Next process-wide thread identity. */
static atomic_uint_fast64_t thread_sequence;
/** @brief Unique thread identity, assigned on the first recorded event. */
/** @brief Identity and nesting depth of one recording thread. */
typedef struct ProfilerThread {
  uint64_t identity; /**< Process-local identifier assigned on first event. */
  int depth; /**< Number of open scopes on the thread. */
} ProfilerThread;

DATAMUNGE_THREAD_STORAGE(ProfilerThread, profiler_storage, {0})
/** @brief Number of active scopes on this thread. */


/** @brief Mutable recorder state, serialized by the registry mutex. */
struct datamunge_nn_Profiler {
  datamunge_nn_ProfileClock  clock;          /**< Optional monotonic clock adapter. */
  void*                      clock_user;     /**< Borrowed clock state. */
  int64_t                    origin;         /**< Session start, in nanoseconds. */
  int64_t                    stopped;        /**< Last explicit stop time, in nanoseconds. */
  datamunge_nn_ProfileEvent* events;         /**< Completed events owning their strings. */
  size_t                     event_count;    /**< Number of live events. */
  size_t                     event_capacity; /**< Allocated event slots. */
  uint64_t*                  threads;        /**< Thread identities in order of first appearance. */
  size_t                     thread_count;   /**< Number of thread identities. */
  size_t                     thread_capacity; /**< Allocated thread slots. */
};

/** @brief Lock the initialized registry. */
static datamunge_mutex* lock_registry(void) {
  datamunge_mutex* mutex = atomic_load_explicit(&registry, memory_order_acquire);
  datamunge_mutex_lock(mutex);
  return mutex;
}

/** @brief Read the recorder's monotonic time base. */
static int64_t now(const datamunge_nn_Profiler* profiler) {
  return profiler->clock ? profiler->clock(profiler->clock_user)
                         : (int64_t)datamunge_clock_monotonic_ns();
}

/** @brief Convert a signed elapsed interval without losing precision in the absolute times. */
static double micros(int64_t begin, int64_t end) {
  return end >= begin ? (double)((uint64_t)end - (uint64_t)begin) / 1000.0
                      : -(double)((uint64_t)begin - (uint64_t)end) / 1000.0;
}

/** @brief Reset the event list, retaining its capacity. */
static void clear_events(datamunge_nn_Profiler* profiler) {
  for (size_t i = 0; i < profiler->event_count; ++i)
    datamunge_free((void*)profiler->events[i].name.data);
  profiler->event_count = 0;
}

datamunge_status datamunge_nn_Profiler_create(
    datamunge_nn_ProfileClock clock,
    void*                     user,
    datamunge_nn_Profiler**   out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing recorder destination");
  datamunge_nn_Profiler* profiler = datamunge_calloc(1, sizeof(*profiler));
  if (!profiler)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating recorder");
  datamunge_mutex* expected = atomic_load_explicit(&registry, memory_order_acquire);
  if (!expected) {
    datamunge_mutex* mutex  = NULL;
    datamunge_status status = datamunge_mutex_create(&mutex);
    if (status != DATAMUNGE_OK) {
      datamunge_free(profiler);
      return status;
    }
    if (!atomic_compare_exchange_strong_explicit(
            &registry, &expected, mutex, memory_order_release, memory_order_relaxed))
      datamunge_mutex_free(mutex);
  }
  profiler->clock      = clock;
  profiler->clock_user = user;
  *out                 = profiler;
  return DATAMUNGE_OK;
}

void datamunge_nn_Profiler_free(datamunge_nn_Profiler* profiler) {
  if (!profiler)
    return;
  datamunge_nn_Profiler_stop(profiler);
  clear_events(profiler);
  datamunge_free(profiler->events);
  datamunge_free(profiler->threads);
  datamunge_free(profiler);
}

uint64_t datamunge_nn_Profiler_start(datamunge_nn_Profiler* profiler) {
  if (!profiler)
    return 0;
  datamunge_mutex* mutex = lock_registry();
  clear_events(profiler);
  profiler->thread_count = 0;
  profiler->origin       = now(profiler);
  if (++generation == 0)
    ++generation;
  const uint64_t ticket = generation;
  atomic_store_explicit(&active, profiler, memory_order_release);
  datamunge_mutex_unlock(mutex);
  return ticket;
}

void datamunge_nn_Profiler_stop(datamunge_nn_Profiler* profiler) {
  if (!profiler)
    return;
  datamunge_mutex* mutex = lock_registry();
  if (atomic_load_explicit(&active, memory_order_relaxed) == profiler) {
    profiler->stopped = now(profiler);
    if (++generation == 0)
      ++generation;
    atomic_store_explicit(&active, NULL, memory_order_release);
  }
  datamunge_mutex_unlock(mutex);
}

int datamunge_nn_Profiler_active(const datamunge_nn_Profiler* profiler) {
  return profiler && atomic_load_explicit(&active, memory_order_acquire) == profiler;
}

int datamunge_nn_profiling(void) {
  return atomic_load_explicit(&active, memory_order_relaxed) != NULL;
}

void datamunge_nn_Profiler_clear(datamunge_nn_Profiler* profiler) {
  if (!profiler)
    return;
  datamunge_mutex* mutex = lock_registry();
  clear_events(profiler);
  datamunge_mutex_unlock(mutex);
}

/** @brief Read elapsed time while holding the registry lock. */
static double wall_us(const datamunge_nn_Profiler* profiler) {
  const int64_t end = datamunge_nn_Profiler_active(profiler) ? now(profiler) : profiler->stopped;
  return end >= profiler->origin ? micros(profiler->origin, end) : 0;
}

double datamunge_nn_Profiler_wall_us(const datamunge_nn_Profiler* profiler) {
  if (!profiler)
    return 0;
  datamunge_mutex* mutex   = lock_registry();
  const double     elapsed = wall_us(profiler);
  datamunge_mutex_unlock(mutex);
  return elapsed;
}

/** @brief Reserve one more array slot without changing the original allocation on failure. */
static void* grow(void* data, size_t count, size_t* capacity, size_t width) {
  if (count < *capacity)
    return data;
  const size_t max = SIZE_MAX / width;
  if (count == max)
    return NULL;
  const size_t next     = !count ? 8 : count > max / 2 ? max : count * 2;
  void*        expanded = datamunge_realloc(data, next * width);
  if (expanded)
    *capacity = next;
  return expanded;
}

/** @brief Copy two views into one allocation owned by the first returned view. */
static datamunge_status
duplicate(datamunge_text name, datamunge_text category, datamunge_text* a, datamunge_text* b) {
  if ((!name.data && name.size) || (!category.data && category.size))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing event text");
  if (name.size == SIZE_MAX || category.size > SIZE_MAX - name.size - 1)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "profiler: event text too large");
  char* text = datamunge_alloc(name.size + category.size + 1);
  if (!text)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating event text");
  if (name.size)
    memcpy(text, name.data, name.size);
  if (category.size)
    memcpy(text + name.size, category.data, category.size);
  *a = (datamunge_text){text, name.size};
  *b = (datamunge_text){text + name.size, category.size};
  return DATAMUNGE_OK;
}

/** @brief Append an event under the lock, taking ownership of its text on success. */
static datamunge_status append(datamunge_nn_Profiler* profiler, datamunge_nn_ProfileEvent event) {
  ProfilerThread* thread = profiler_storage();
  if (!thread) return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating thread state");
  if (!thread->identity)
    thread->identity = atomic_fetch_add_explicit(&thread_sequence, 1, memory_order_relaxed) + 1;
  size_t index = 0;
  while (index < profiler->thread_count && profiler->threads[index] != thread->identity)
    ++index;
  if (index > INT_MAX)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "profiler: too many recording threads");
  datamunge_nn_ProfileEvent* events =
      grow(profiler->events, profiler->event_count, &profiler->event_capacity, sizeof(*events));
  if (!events)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: expanding event list");
  profiler->events = events;
  if (index == profiler->thread_count) {
    uint64_t* threads = grow(
        profiler->threads, profiler->thread_count, &profiler->thread_capacity, sizeof(*threads));
    if (!threads)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: expanding thread list");
    profiler->threads                           = threads;
    profiler->threads[profiler->thread_count++] = thread->identity;
  }
  event.thread                              = (int)index;
  profiler->events[profiler->event_count++] = event;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Profiler_record(
    datamunge_nn_Profiler* profiler,
    datamunge_text         name,
    datamunge_text         category,
    int                    event_depth,
    int64_t                begin_ns,
    int64_t                end_ns,
    uint64_t               ticket,
    int64_t                allocated_bytes,
    int64_t                live_delta_bytes) {
  if (!profiler)
    return DATAMUNGE_OK;
  datamunge_mutex* mutex  = lock_registry();
  datamunge_status status = DATAMUNGE_OK;
  if (ticket == generation && datamunge_nn_Profiler_active(profiler)) {
    datamunge_nn_ProfileEvent event = {
        .depth            = event_depth,
        .start_us         = micros(profiler->origin, begin_ns),
        .duration_us      = micros(begin_ns, end_ns),
        .allocated_bytes  = allocated_bytes,
        .live_delta_bytes = live_delta_bytes};
    status = duplicate(name, category, &event.name, &event.category);
    if (status == DATAMUNGE_OK)
      status = append(profiler, event);
    if (status != DATAMUNGE_OK)
      datamunge_free((void*)event.name.data);
  }
  datamunge_mutex_unlock(mutex);
  return status;
}

datamunge_status datamunge_nn_ProfileScope_begin(
    datamunge_nn_ProfileScope* scope,
    datamunge_text             name,
    datamunge_text             category) {
  if (!scope || scope->generation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: expected an inactive scope");
  if (!atomic_load_explicit(&active, memory_order_acquire))
    return DATAMUNGE_OK;
  datamunge_mutex*             mutex    = lock_registry();
  const datamunge_nn_Profiler* profiler = atomic_load_explicit(&active, memory_order_relaxed);
  datamunge_status             status   = DATAMUNGE_OK;
  if (profiler) {
    ProfilerThread* thread = profiler_storage();
    status = thread ? duplicate(name, category, &scope->name, &scope->category)
                    : datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating thread state");
    if (status == DATAMUNGE_OK) {
      scope->generation = generation;
      scope->depth      = thread->depth++;
      scope->allocated0 = datamunge_nn_total_allocated_bytes();
      scope->live0      = datamunge_nn_live_memory_bytes();
      scope->begin_ns   = now(profiler);
    }
  }
  datamunge_mutex_unlock(mutex);
  return status;
}

datamunge_status datamunge_nn_ProfileScope_end(datamunge_nn_ProfileScope* scope) {
  if (!scope || !scope->generation)
    return DATAMUNGE_OK;
  ProfilerThread* thread = datamunge_thread_require(profiler_storage());
  --thread->depth;
  datamunge_mutex*       mutex    = lock_registry();
  datamunge_nn_Profiler* profiler = atomic_load_explicit(&active, memory_order_relaxed);
  datamunge_status       status   = DATAMUNGE_OK;
  if (profiler && scope->generation == generation) {
    const int64_t                   end   = now(profiler);
    const datamunge_nn_ProfileEvent event = {
        .name             = scope->name,
        .category         = scope->category,
        .depth            = scope->depth,
        .start_us         = micros(profiler->origin, scope->begin_ns),
        .duration_us      = micros(scope->begin_ns, end),
        .allocated_bytes  = datamunge_nn_total_allocated_bytes() - scope->allocated0,
        .live_delta_bytes = datamunge_nn_live_memory_bytes() - scope->live0};
    status = append(profiler, event);
    if (status == DATAMUNGE_OK)
      scope->name.data = NULL;
  }
  datamunge_mutex_unlock(mutex);
  datamunge_free((void*)scope->name.data);
  *scope = (datamunge_nn_ProfileScope){0};
  return status;
}

/** @brief Measure and copy a snapshot into one allocation while event strings are stable. */
static datamunge_status snapshot_locked(
    const datamunge_nn_Profiler*  profiler,
    datamunge_nn_ProfileSnapshot* out) {
  const size_t count = profiler->event_count;
  size_t       bytes = count * sizeof(datamunge_nn_ProfileEvent);
  for (size_t i = 0; i < count; ++i) {
    const datamunge_nn_ProfileEvent* event = &profiler->events[i];
    if (event->name.size > SIZE_MAX - bytes ||
        event->category.size > SIZE_MAX - bytes - event->name.size)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "profiler: snapshot too large");
    bytes += event->name.size + event->category.size;
  }
  if (!count) {
    *out = (datamunge_nn_ProfileSnapshot){.wall_us = wall_us(profiler)};
    return DATAMUNGE_OK;
  }
  datamunge_nn_ProfileEvent* events = datamunge_alloc(bytes);
  if (!events)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating snapshot");
  char* text = (char*)(events + count);
  for (size_t i = 0; i < count; ++i) {
    events[i] = profiler->events[i];
    memcpy(text, events[i].name.data, events[i].name.size);
    events[i].name.data = text;
    text += events[i].name.size;
    memcpy(text, events[i].category.data, events[i].category.size);
    events[i].category.data = text;
    text += events[i].category.size;
  }
  *out = (datamunge_nn_ProfileSnapshot){events, count, wall_us(profiler)};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_Profiler_visit(
    const datamunge_nn_Profiler* profiler,
    datamunge_nn_ProfileVisitor  visitor,
    void*                        user) {
  if (!visitor)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing event visitor");
  if (!profiler)
    return visitor(user, NULL, 0);
  datamunge_mutex*       mutex  = lock_registry();
  const datamunge_status status = visitor(user, profiler->events, profiler->event_count);
  datamunge_mutex_unlock(mutex);
  return status;
}

datamunge_status datamunge_nn_Profiler_snapshot(
    const datamunge_nn_Profiler*  profiler,
    datamunge_nn_ProfileSnapshot* out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing snapshot destination");
  if (!profiler) {
    *out = (datamunge_nn_ProfileSnapshot){0};
    return DATAMUNGE_OK;
  }
  datamunge_mutex*       mutex  = lock_registry();
  const datamunge_status status = snapshot_locked(profiler, out);
  datamunge_mutex_unlock(mutex);
  return status;
}

void datamunge_nn_ProfileSnapshot_free(datamunge_nn_ProfileSnapshot* snapshot) {
  if (!snapshot)
    return;
  datamunge_free((void*)snapshot->events);
  *snapshot = (datamunge_nn_ProfileSnapshot){0};
}

/** @brief One event together with its original position and computed self metrics. */
typedef struct Item {
  const datamunge_nn_ProfileEvent* event;      /**< Borrowed event. */
  size_t                           index;      /**< Position in completion order. */
  double                           self_us;    /**< Duration excluding direct children. */
  double                           self_bytes; /**< Allocated bytes excluding direct children. */
} Item;

/** @brief Compare byte strings, including embedded NULs. */
static int compare_text(datamunge_text a, datamunge_text b) {
  const size_t size   = a.size < b.size ? a.size : b.size;
  const int    prefix = size ? memcmp(a.data, b.data, size) : 0;
  return prefix ? prefix : (a.size > b.size) - (a.size < b.size);
}

/** @brief Order by thread, start time, depth and then original position. */
static int nesting_order(const Item* a, const Item* b) {
  if (a->event->thread != b->event->thread)
    return (a->event->thread > b->event->thread) - (a->event->thread < b->event->thread);
  if (a->event->start_us != b->event->start_us)
    return (a->event->start_us > b->event->start_us) - (a->event->start_us < b->event->start_us);
  if (a->event->depth != b->event->depth)
    return (a->event->depth > b->event->depth) - (a->event->depth < b->event->depth);
  return (a->index > b->index) - (a->index < b->index);
}

/** @brief Compare pointers to events for sorting by nesting. */
static int compare_nesting(const void* lhs, const void* rhs) {
  return nesting_order(*(Item* const*)lhs, *(Item* const*)rhs);
}

/** @brief Rank by decreasing total time, preserving category and name order for ties. */
static int compare_rank(const void* lhs, const void* rhs) {
  const datamunge_nn_ProfileRow* a = lhs;
  const datamunge_nn_ProfileRow* b = rhs;
  if (a->total_us != b->total_us)
    return (b->total_us > a->total_us) - (b->total_us < a->total_us);
  const int category = compare_text(a->category, b->category);
  return category ? category : compare_text(a->name, b->name);
}

/** @brief Subtract the inclusive metrics of one event from its direct parent. */
static void subtract_children(Item** order, size_t count) {
  size_t used   = 0;
  int    thread = -1;
  for (size_t i = 0; i < count; ++i) {
    Item*                            item  = order[i];
    const datamunge_nn_ProfileEvent* event = item->event;
    if (event->thread != thread) {
      used   = 0;
      thread = event->thread;
    }
    while (used && order[used - 1]->event->depth >= event->depth)
      --used;
    if (used && order[used - 1]->event->depth + 1 == event->depth) {
      order[used - 1]->self_us -= item->self_us;
      order[used - 1]->self_bytes -= item->self_bytes;
    }
    order[used++] = item;
  }
}

/** @brief Sum 64-bit counters without overflow if a synthetic trace exceeds their range. */
static int64_t sum_bytes(int64_t a, int64_t b) {
  if (b > 0 && a > INT64_MAX - b)
    return INT64_MAX;
  if (b < 0 && a < INT64_MIN - b)
    return INT64_MIN;
  return a + b;
}

/** @brief Append an event's metrics to the matching summary row. */
static void aggregate(datamunge_nn_ProfileRow* row, const Item* item) {
  const datamunge_nn_ProfileEvent* event = item->event;
  if (!row->calls) {
    row->name     = event->name;
    row->category = event->category;
    row->min_us   = event->duration_us;
    row->max_us   = event->duration_us;
  }
  ++row->calls;
  row->total_us += event->duration_us;
  row->self_us += item->self_us;
  row->allocated_bytes      = sum_bytes(row->allocated_bytes, event->allocated_bytes);
  const int64_t bytes       = item->self_bytes >= 0x1p63    ? INT64_MAX
                              : item->self_bytes <= -0x1p63 ? INT64_MIN
                                                            : (int64_t)item->self_bytes;
  row->self_allocated_bytes = sum_bytes(row->self_allocated_bytes, bytes);
  if (event->duration_us < row->min_us)
    row->min_us = event->duration_us;
  if (event->duration_us > row->max_us)
    row->max_us = event->duration_us;
}

/** @brief Locate a group in an open-addressed table keyed by name and category. */
static size_t group_slot(
    const datamunge_nn_ProfileEvent* event,
    const datamunge_nn_ProfileRow*   rows,
    const size_t*                    groups,
    size_t                           mask) {
  const uint64_t category = datamunge_algorithms_fnv1a_64(event->category);
  const uint64_t name     = datamunge_algorithms_fnv1a_64(event->name);
  size_t         slot     = (size_t)(name + category * UINT64_C(0x9e3779b97f4a7c15)) & mask;
  while (groups[slot]) {
    const datamunge_nn_ProfileRow* row = &rows[groups[slot] - 1];
    if (!compare_text(row->name, event->name) && !compare_text(row->category, event->category))
      break;
    slot = (slot + 1) & mask;
  }
  return slot;
}

datamunge_status datamunge_nn_profile_summarize(
    const datamunge_nn_ProfileSnapshot* snapshot,
    datamunge_nn_ProfileRow**           rows,
    size_t*                             count) {
  if (!snapshot || !rows || !count || (snapshot->size && !snapshot->events))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing summary input or output");
  const size_t n = snapshot->size;
  if (!n) {
    *rows  = NULL;
    *count = 0;
    return DATAMUNGE_OK;
  }
  if (n > SIZE_MAX / sizeof(datamunge_nn_ProfileRow))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "profiler: too many summary events");
  size_t slots = 8;
  while (slots / 2 < n)
    slots *= 2;
  Item*                    items  = datamunge_alloc(n * sizeof(*items));
  Item**                   order  = datamunge_alloc(n * sizeof(*order));
  size_t*                  groups = datamunge_calloc(slots, sizeof(*groups));
  datamunge_nn_ProfileRow* result = datamunge_alloc(n * sizeof(*result));
  if (!items || !order || !groups || !result) {
    datamunge_free(result);
    datamunge_free(groups);
    datamunge_free(order);
    datamunge_free(items);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "profiler: allocating summary");
  }
  bool sorted = true;
  for (size_t i = 0; i < n; ++i) {
    const datamunge_nn_ProfileEvent* e = &snapshot->events[i];
    items[i]                           = (Item){e, i, e->duration_us, (double)e->allocated_bytes};
    order[i]                           = &items[i];
    if (i && sorted && nesting_order(order[i - 1], order[i]) > 0)
      sorted = false;
  }
  if (!sorted)
    qsort(order, n, sizeof(*order), compare_nesting);
  subtract_children(order, n);
  datamunge_free(order);
  size_t used = 0;
  for (size_t i = 0; i < n; ++i) {
    const size_t slot = group_slot(items[i].event, result, groups, slots - 1);
    if (!groups[slot]) {
      result[used++] = (datamunge_nn_ProfileRow){0};
      groups[slot]   = used;
    }
    aggregate(&result[groups[slot] - 1], &items[i]);
  }
  datamunge_free(groups);
  datamunge_free(items);
  for (size_t i = 0; i < used; ++i)
    result[i].mean_us = result[i].total_us / (double)result[i].calls;
  qsort(result, used, sizeof(*result), compare_rank);
  *rows  = result;
  *count = used;
  return DATAMUNGE_OK;
}

/** @brief Format a duration with the same precision and unit as the C++ table. */
static void format_time(char* buf, size_t size, double us) {
  if (us < 1000.0)
    datamunge_text_snprintf(buf, size, "%.1f us", us);
  else if (us < 1e6)
    datamunge_text_snprintf(buf, size, "%.2f ms", us / 1e3);
  else
    datamunge_text_snprintf(buf, size, "%.2f s", us / 1e6);
}

/** @brief Finish an owned textual export, retaining embedded NULs. */
static datamunge_status take_text(datamunge_text_buffer* buffer, datamunge_text* out) {
  const size_t size = buffer->size;
  char*        text = NULL;
  DATAMUNGE_TRY(datamunge_text_take(buffer, &text));
  *out = (datamunge_text){text, size};
  return DATAMUNGE_OK;
}

/** @brief Append a Markdown row without treating event names as C strings. */
static void
markdown_row(datamunge_text_buffer* buffer, const datamunge_nn_ProfileRow* row, double elapsed) {
  char total[32], self[32], mean[32], share[16];
  format_time(total, sizeof(total), row->total_us);
  format_time(self, sizeof(self), row->self_us);
  format_time(mean, sizeof(mean), row->mean_us);
  datamunge_text_snprintf(
      share, sizeof(share), "%.1f%%", elapsed > 0 ? 100.0 * row->self_us / elapsed : 0.0);
  datamunge_text_append(buffer, datamunge_text_of("| "));
  datamunge_text_append(buffer, row->name);
  datamunge_text_append(buffer, datamunge_text_of(" | "));
  datamunge_text_append(buffer, row->category);
  datamunge_text_appendf(
      buffer, " | %zu | %s | %s | %s | %s |\n", row->calls, total, self, mean, share);
}

datamunge_status datamunge_nn_Profiler_markdown(
    const datamunge_nn_Profiler* profiler,
    size_t                       max_rows,
    datamunge_text*              out) {
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "profiler: missing Markdown destination");
  datamunge_nn_ProfileSnapshot snapshot = {0};
  DATAMUNGE_TRY(datamunge_nn_Profiler_snapshot(profiler, &snapshot));
  datamunge_nn_ProfileRow* rows   = NULL;
  size_t                   count  = 0;
  datamunge_status         status = datamunge_nn_profile_summarize(&snapshot, &rows, &count);
  if (status == DATAMUNGE_OK) {
    datamunge_text_buffer buffer = {0};
    datamunge_text_append(
        &buffer,
        datamunge_text_of(
            "| name | category | calls | total | self | mean | self share |\n"
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |\n"));
    const size_t shown = max_rows && max_rows < count ? max_rows : count;
    for (size_t i = 0; i < shown; ++i)
      markdown_row(&buffer, &rows[i], snapshot.wall_us);
    if (shown < count) {
      datamunge_nn_ProfileRow other = {.name = datamunge_text_of("(other)")};
      for (size_t i = shown; i < count; ++i) {
        other.calls += rows[i].calls;
        other.total_us += rows[i].total_us;
        other.self_us += rows[i].self_us;
      }
      other.mean_us = other.total_us / (double)other.calls;
      markdown_row(&buffer, &other, snapshot.wall_us);
    }
    status = take_text(&buffer, out);
  }
  datamunge_free(rows);
  datamunge_nn_ProfileSnapshot_free(&snapshot);
  return status;
}

/** @brief Append bytes escaped as a JSON string body. */
static void json_escape(datamunge_text_buffer* buffer, datamunge_text text) {
  size_t start = 0;
  for (size_t i = 0; i < text.size; ++i) {
    const unsigned char ch = (unsigned char)text.data[i];
    if (ch >= 0x20 && ch != '"' && ch != '\\')
      continue;
    datamunge_text_append(buffer, datamunge_text_n(text.data + start, i - start));
    switch (ch) {
      case '"':
        datamunge_text_append(buffer, datamunge_text_of("\\\""));
        break;
      case '\\':
        datamunge_text_append(buffer, datamunge_text_of("\\\\"));
        break;
      case '\n':
        datamunge_text_append(buffer, datamunge_text_of("\\n"));
        break;
      case '\t':
        datamunge_text_append(buffer, datamunge_text_of("\\t"));
        break;
      default:
        datamunge_text_appendf(buffer, "\\u%04x", (unsigned)ch);
        break;
    }
    start = i + 1;
  }
  if (start < text.size)
    datamunge_text_append(buffer, datamunge_text_n(text.data + start, text.size - start));
}

/** @brief Append one classic-locale value at 17 significant digits. */
static void json_number(datamunge_text_buffer* buffer, double value) {
  char      text[40];
  const int length = snprintf(text, sizeof(text), "%.17g", value);
  if (length >= 0 && (size_t)length < sizeof(text))
    datamunge_text_append(
        buffer, datamunge_text_n(text, datamunge_classic_radix(text, (size_t)length)));
  else
    datamunge_text_appendf(buffer, "%.17g", value);
}

datamunge_status datamunge_nn_Profiler_chrome_trace(
    const datamunge_nn_Profiler* profiler,
    datamunge_text*              out) {
  if (!out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "profiler: missing Chrome trace destination");
  datamunge_nn_ProfileSnapshot snapshot = {0};
  DATAMUNGE_TRY(datamunge_nn_Profiler_snapshot(profiler, &snapshot));
  datamunge_text_buffer buffer = {0};
  datamunge_text_append(
      &buffer, datamunge_text_of("{\"displayTimeUnit\":\"ms\",\"traceEvents\":["));
  for (size_t i = 0; i < snapshot.size; ++i) {
    const datamunge_nn_ProfileEvent* e = &snapshot.events[i];
    if (i)
      datamunge_text_append(&buffer, datamunge_text_of(","));
    datamunge_text_append(&buffer, datamunge_text_of("\n{\"name\":\""));
    json_escape(&buffer, e->name);
    datamunge_text_append(&buffer, datamunge_text_of("\",\"cat\":\""));
    json_escape(&buffer, e->category);
    datamunge_text_appendf(&buffer, "\",\"ph\":\"X\",\"pid\":0,\"tid\":%d,\"ts\":", e->thread);
    json_number(&buffer, e->start_us);
    datamunge_text_append(&buffer, datamunge_text_of(",\"dur\":"));
    json_number(&buffer, e->duration_us);
    datamunge_text_append(&buffer, datamunge_text_of("}"));
  }
  datamunge_text_append(&buffer, datamunge_text_of("\n]}\n"));
  datamunge_nn_ProfileSnapshot_free(&snapshot);
  return take_text(&buffer, out);
}

/** @brief Temporary ordering entry for a visible bar. */
typedef struct BarItem {
  datamunge_nn_ProfileBar*         bar;   /**< Location in visible event order. */
  const datamunge_nn_ProfileEvent* event; /**< Borrowed event. */
  size_t                           name;  /**< Index of its name group. */
} BarItem;

/** @brief One lexically grouped name and its visible time. */
typedef struct LegendItem {
  datamunge_text name;  /**< Borrowed event name. */
  double         total; /**< Sum of clipped bar lengths. */
  size_t         group; /**< Original name group index. */
} LegendItem;

/** @brief Group bars by thread and depth. */
static int compare_lane(const void* lhs, const void* rhs) {
  const BarItem* a = lhs;
  const BarItem* b = rhs;
  if (a->event->thread != b->event->thread)
    return (a->event->thread > b->event->thread) - (a->event->thread < b->event->thread);
  return (a->event->depth > b->event->depth) - (a->event->depth < b->event->depth);
}

/** @brief Group bars by name, maintaining event order within each name. */
static int compare_bar_name(const void* lhs, const void* rhs) {
  const BarItem* a    = lhs;
  const BarItem* b    = rhs;
  const int      name = compare_text(a->event->name, b->event->name);
  return name ? name : (a->bar->event > b->bar->event) - (a->bar->event < b->bar->event);
}

/** @brief Rank legend names by visible time and then by name. */
static int compare_legend(const void* lhs, const void* rhs) {
  const LegendItem* a = lhs;
  const LegendItem* b = rhs;
  if (a->total != b->total)
    return (b->total > a->total) - (b->total < a->total);
  return compare_text(a->name, b->name);
}

/** @brief Assign a lane to every bar, in thread-major order. */
static void assign_lanes(BarItem* items, datamunge_nn_ProfileTimeline* layout) {
  qsort(items, layout->bar_count, sizeof(*items), compare_lane);
  for (size_t i = 0; i < layout->bar_count; ++i) {
    const datamunge_nn_ProfileEvent* event = items[i].event;
    if (!i || compare_lane(&items[i - 1], &items[i]))
      layout->lanes[layout->lane_count++] = (datamunge_nn_ProfileLane){event->thread, event->depth};
    items[i].bar->lane = layout->lane_count - 1;
  }
}

/** @brief Assign each bar the rank of its name's total visible duration. */
static void assign_names(
    BarItem*                      items,
    LegendItem*                   legend,
    size_t*                       rank,
    datamunge_nn_ProfileTimeline* layout) {
  qsort(items, layout->bar_count, sizeof(*items), compare_bar_name);
  for (size_t i = 0; i < layout->bar_count; ++i) {
    BarItem*             item = &items[i];
    const datamunge_text name = item->event->name;
    if (!i || compare_text(name, items[i - 1].event->name)) {
      const size_t group = layout->name_count++;
      legend[group]      = (LegendItem){name, 0, group};
    }
    item->name = layout->name_count - 1;
    legend[item->name].total += item->bar->x1 - item->bar->x0;
  }
  qsort(legend, layout->name_count, sizeof(*legend), compare_legend);
  for (size_t i = 0; i < layout->name_count; ++i) {
    rank[legend[i].group] = i;
    layout->names[i]      = legend[i].name;
  }
  for (size_t i = 0; i < layout->bar_count; ++i)
    items[i].bar->rank = rank[items[i].name];
}

/** @brief Check the overlap rule for one source event and the requested timeline window. */
static bool visible(const datamunge_nn_ProfileEvent* event, double from, double to) {
  return event->start_us < to && event->start_us + event->duration_us > from;
}

datamunge_status datamunge_nn_profile_timeline(
    const datamunge_nn_ProfileSnapshot* snapshot,
    double                              from_us,
    double                              to_us,
    datamunge_nn_ProfileTimeline*       out) {
  if (!snapshot || !out || (snapshot->size && !snapshot->events))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_timeline: missing snapshot or destination");
  if (!isfinite(to_us))
    to_us = snapshot->wall_us;
  if (!(to_us > from_us))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "plot_timeline: empty time window");

  size_t n = 0;
  for (size_t i = 0; i < snapshot->size; ++i)
    n += visible(&snapshot->events[i], from_us, to_us);
  if (!n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "plot_timeline: no events in the time window");

  datamunge_nn_ProfileTimeline layout = {
      .bars      = datamunge_calloc(n, sizeof(*layout.bars)),
      .bar_count = n,
      .lanes     = datamunge_calloc(n, sizeof(*layout.lanes)),
      .names     = datamunge_calloc(n, sizeof(*layout.names)),
      .end_us    = to_us};
  BarItem*    items     = datamunge_calloc(n, sizeof(*items));
  LegendItem* legend    = datamunge_calloc(n, sizeof(*legend));
  size_t*     rank      = datamunge_calloc(n, sizeof(*rank));
  const bool  allocated = items && legend && rank && layout.bars && layout.lanes && layout.names;
  if (allocated) {
    size_t used = 0;
    for (size_t i = 0; i < snapshot->size; ++i) {
      const datamunge_nn_ProfileEvent* event = &snapshot->events[i];
      if (visible(event, from_us, to_us)) {
        datamunge_nn_ProfileBar* bar = &layout.bars[used];
        const double             end = event->start_us + event->duration_us;
        *bar                         = (datamunge_nn_ProfileBar){
                                    .event = i, .x0 = fmax(event->start_us, from_us), .x1 = fmin(end, to_us)};
        items[used++] = (BarItem){bar, event, 0};
      }
    }
    assign_lanes(items, &layout);
    assign_names(items, legend, rank, &layout);
  }
  datamunge_free(rank);
  datamunge_free(legend);
  datamunge_free(items);
  if (!allocated) {
    datamunge_nn_ProfileTimeline_free(&layout);
    return datamunge_error(DATAMUNGE_NO_MEMORY, "plot_timeline: allocating timeline layout");
  }
  *out = layout;
  return DATAMUNGE_OK;
}

void datamunge_nn_ProfileTimeline_free(datamunge_nn_ProfileTimeline* layout) {
  if (!layout)
    return;
  datamunge_free(layout->names);
  datamunge_free(layout->lanes);
  datamunge_free(layout->bars);
  *layout = (datamunge_nn_ProfileTimeline){0};
}
