/** @file affinity.c
 *  @brief Discover Linux physical cores and last-level cache domains. */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif
#include "affinity.h"

#include <datamunge/base/alloc.h>
#include <stdbool.h>
#include <stddef.h>

#if defined(__linux__)
#include <limits.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct CoreKey {
  int package, core;
} CoreKey;

/** @brief Read one integer from a CPU topology file. */
static bool read_id(int cpu, const char* field, int* out) {
  char path[160];
  snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/%s", cpu, field);
  FILE* file = fopen(path, "r");
  if (!file)
    return false;
  const bool ok = fscanf(file, "%d", out) == 1;
  fclose(file);
  return ok;
}

static bool cpu_key(int cpu, CoreKey* key) {
  return read_id(cpu, "physical_package_id", &key->package) && read_id(cpu, "core_id", &key->core);
}

static bool same_core(CoreKey a, CoreKey b) {
  return a.package == b.package && a.core == b.core;
}

int datamunge_physical_cores(void) {
  CoreKey* keys = NULL;
  int      used = 0, capacity = 0;
  for (int cpu = 0; cpu < INT_MAX; ++cpu) {
    CoreKey key;
    if (!cpu_key(cpu, &key))
      break;
    int i = 0;
    while (i < used && !same_core(keys[i], key))
      ++i;
    if (i != used)
      continue;
    if (used == capacity) {
      if (capacity > INT_MAX / 2)
        break;
      const int next   = capacity ? capacity * 2 : 32;
      CoreKey*  larger = datamunge_realloc(keys, (size_t)next * sizeof *keys);
      if (!larger) {
        used = 0;
        break;
      }
      keys     = larger;
      capacity = next;
    }
    keys[used++] = key;
  }
  datamunge_free(keys);
  return used;
}

/** @brief Keep the CPUs of one cache domain and its identifier in topology order. */
typedef struct Domain {
  char*     list;
  cpu_set_t cpus;
} Domain;

/** @brief Record the domain and identity of each physical core encountered. */
typedef struct PhysicalCore {
  CoreKey key;
  int     domain;
} PhysicalCore;

struct datamunge_affinity {
  cpu_set_t  home, allowed;
  cpu_set_t* workers;
  int        participants;
};

/** @brief Read the highest available cache level's shared CPU list. */
static bool cache_list(int cpu, char* out, int capacity) {
  for (int index = 4; index >= 2; --index) {
    char path[160];
    snprintf(
        path,
        sizeof path,
        "/sys/devices/system/cpu/cpu%d/cache/index%d/shared_cpu_list",
        cpu,
        index);
    FILE* file = fopen(path, "r");
    if (!file)
      continue;
    const bool ok = fgets(out, capacity, file) != NULL;
    fclose(file);
    if (ok) {
      const size_t length = strcspn(out, "\n");
      if (length > 0 && length < (size_t)(capacity - 1)) {
        out[length] = '\0';
        return true;
      }
    }
  }
  return false;
}

datamunge_affinity* datamunge_affinity_create(int participants) {
  const char* env = getenv("DATAMUNGE_BIND_THREADS");
  if (participants <= 1 || (env && strcmp(env, "0") == 0))
    return NULL;
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  int here = sched_getcpu();
  if (here < 0 || sched_getaffinity(0, sizeof allowed, &allowed) != 0)
    return NULL;
  const int capacity = CPU_COUNT(&allowed);
  if (capacity <= 1)
    return NULL;

  Domain*             domains      = datamunge_calloc((size_t)capacity, sizeof *domains);
  PhysicalCore*       cores        = datamunge_calloc((size_t)capacity, sizeof *cores);
  datamunge_affinity* binding      = NULL;
  int                 domain_count = 0, core_count = 0, home = -1, caller_core = -1;
  if (!domains || !cores)
    goto done;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (!CPU_ISSET(cpu, &allowed))
      continue;
    char    list[4096];
    CoreKey key;
    if (!cache_list(cpu, list, sizeof list) || !cpu_key(cpu, &key))
      goto done;
    int d = 0;
    while (d < domain_count && strcmp(domains[d].list, list) != 0)
      ++d;
    if (d == domain_count) {
      const size_t length = strlen(list) + 1;
      domains[d].list     = datamunge_alloc(length);
      if (!domains[d].list)
        goto done;
      memcpy(domains[d].list, list, length);
      CPU_ZERO(&domains[d].cpus);
      ++domain_count;
    }
    CPU_SET(cpu, &domains[d].cpus);
    int c = 0;
    while (c < core_count && (cores[c].domain != d || !same_core(cores[c].key, key)))
      ++c;
    if (c == core_count)
      cores[core_count++] = (PhysicalCore){key, d};
    if (cpu == here) {
      home        = d;
      caller_core = c;
    }
  }
  if (domain_count < 2 || home < 0)
    goto done;
  binding = datamunge_alloc(sizeof *binding);
  if (!binding)
    goto done;
  binding->home         = domains[home].cpus;
  binding->allowed      = allowed;
  binding->participants = participants < core_count ? participants : core_count;
  binding->workers      = datamunge_calloc((size_t)binding->participants, sizeof *binding->workers);
  if (!binding->workers) {
    datamunge_free(binding);
    binding = NULL;
    goto done;
  }

  int part = 1;
  for (int order = -1; order < domain_count && part < binding->participants; ++order) {
    if (order == home)
      continue;
    const int d = order < 0 ? home : order;
    for (int c = 0; c < core_count && part < binding->participants; ++c)
      if (cores[c].domain == d && c != caller_core)
        binding->workers[part++] = domains[d].cpus;
  }

done:
  for (int d = 0; d < domain_count; ++d)
    datamunge_free(domains[d].list);
  datamunge_free(cores);
  datamunge_free(domains);
  return binding;
}

void datamunge_affinity_free(datamunge_affinity* binding) {
  if (!binding)
    return;
  datamunge_free(binding->workers);
  datamunge_free(binding);
}

void datamunge_affinity_bind_worker(const datamunge_affinity* binding, int participant) {
  if (binding && participant < binding->participants)
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &binding->workers[participant]);
}

void datamunge_affinity_bind_caller(const datamunge_affinity* binding) {
  cpu_set_t current;
  if (binding && pthread_getaffinity_np(pthread_self(), sizeof current, &current) == 0 &&
      CPU_EQUAL(&current, &binding->allowed))
    (void)pthread_setaffinity_np(pthread_self(), sizeof current, &binding->home);
}
#else
int datamunge_physical_cores(void) {
  return 0;
}
datamunge_affinity* datamunge_affinity_create(int participants) {
  (void)participants;
  return NULL;
}
void datamunge_affinity_free(datamunge_affinity* binding) {
  (void)binding;
}
void datamunge_affinity_bind_worker(const datamunge_affinity* binding, int participant) {
  (void)binding;
  (void)participant;
}
void datamunge_affinity_bind_caller(const datamunge_affinity* binding) {
  (void)binding;
}
#endif
