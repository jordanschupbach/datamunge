/** @file uci_sources.c
 *  @brief Native lookup and metadata for the pinned UCI CSV tables. */
#include "uci_sources.h"
#include <limits.h>
#include <stdbool.h>

/** @brief Pinned and licensed snapshots from data-raw/datasets/uci_catalog.tsv. */
static const datamunge_datasets_UciSource sources[] = {
#include "uci_catalog.inc"
};

const datamunge_datasets_UciSource* datamunge_datasets_uci_sources(size_t* count) {
  if (count) *count = sizeof sources / sizeof sources[0];
  return sources;
}

/** @brief Resolve a decimal ID without allocation or locale-dependent parsing. */
static const datamunge_datasets_UciSource* find_id(unsigned id) {
  size_t lo = 0;
  size_t hi = sizeof sources / sizeof sources[0];
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (sources[mid].id < id) lo = mid + 1;
    else hi = mid;
  }
  return lo < sizeof sources / sizeof sources[0] && sources[lo].id == id ? &sources[lo] : NULL;
}

const datamunge_datasets_UciSource* datamunge_datasets_find_uci(datamunge_text name) {
  if (!name.data || name.size <= 4 || memcmp(name.data, "uci_", 4) != 0) return NULL;
  name.data += 4;
  name.size -= 4;
  unsigned id = 0;
  bool overflow = false;
  size_t i = 0;
  for (; i < name.size; ++i) {
    const char ch = name.data[i];
    if (ch < '0' || ch > '9') break;
    const unsigned digit = (unsigned)(ch - '0');
    if (id > (UINT_MAX - digit) / 10) overflow = true;
    if (!overflow) id = id * 10 + digit;
  }
  if (i == name.size) return overflow ? NULL : find_id(id);
  for (i = 0; i < sizeof sources / sizeof sources[0]; ++i) {
    const char* slug = sources[i].slug;
    if (name.size == strlen(slug) && memcmp(name.data, slug, name.size) == 0) return &sources[i];
  }
  return NULL;
}
