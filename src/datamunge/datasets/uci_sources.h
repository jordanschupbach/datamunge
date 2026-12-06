/** @file uci_sources.h
 *  @brief Internal C registry of pinned UCI single-table snapshots. */
#ifndef DATAMUNGE_DATASETS_UCI_SOURCES_H
#define DATAMUNGE_DATASETS_UCI_SOURCES_H

#include <datamunge/base/text.h>

DATAMUNGE_C_BEGIN

/** @brief Immutable UCI snapshot metadata and attribution. */
typedef struct datamunge_datasets_UciSource {
  unsigned id;          /**< Stable repository identifier. */
  const char* slug;     /**< Alias without its uci_ prefix. */
  const char* title;    /**< Original dataset title. */
  size_t rows;          /**< Verified data rows. */
  size_t columns;       /**< Verified column count. */
  size_t bytes;         /**< Exact download size in bytes. */
  const char* sha256;   /**< Expected digest of the original CSV. */
  const char* missing;  /**< UCI missing-value marker, or empty. */
  const char* license;  /**< License from the pinned manifest. */
  const char* doi;      /**< Original dataset DOI, or empty. */
  const char* creators; /**< Credited people or organizations. */
  const char* name;     /**< Canonical cache name, such as uci_53. */
  const char* alias;    /**< Prefixed alternative name, such as uci_iris. */
  const char* url;      /**< Original CSV download URL. */
} datamunge_datasets_UciSource;

/** @brief Borrow the immutable registry in numerical ID order.
 *  @param count Receives the number of entries when non-NULL.
 *  @return Static entries valid for the lifetime of the library. */
DATAMUNGE_C_API const datamunge_datasets_UciSource* datamunge_datasets_uci_sources(size_t* count);

/** @brief Find a pinned entry by prefixed ID or exact alias.
 *  @param name Dataset name, such as uci_53 or uci_iris.
 *  @return Static entry, or NULL for an unknown or malformed name. */
DATAMUNGE_C_API const datamunge_datasets_UciSource* datamunge_datasets_find_uci(datamunge_text name);

DATAMUNGE_C_END
#endif
