/** @file rebot_sources.h
 *  @brief Pinned DevArm source asset metadata shared by the native libraries. */
#ifndef DATAMUNGE_DATASETS_REBOT_SOURCES_H
#define DATAMUNGE_DATASETS_REBOT_SOURCES_H

#include <datamunge/base/export.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One immutable source fingerprint from the DevArm asset manifest. */
typedef struct datamunge_datasets_RebotSource {
  const char* path;   /**< Repository-relative path, also the local cache layout. */
  uint64_t    size;   /**< Exact byte length before SHA-256 verification. */
  const char* sha256; /**< Expected lowercase SHA-256 digest. */
} datamunge_datasets_RebotSource;

/** @brief Pinned revision and associated files in manifest order. */
typedef struct datamunge_datasets_RebotManifest {
  const char* revision;                        /**< Upstream commit identifier. */
  const datamunge_datasets_RebotSource* files; /**< Borrowed, immutable fingerprints. */
  size_t count;                                /**< Number of file entries. */
} datamunge_datasets_RebotManifest;

/** @brief Get the pinned metadata for the example's assets.
 *  @return Borrowed immutable metadata valid for the lifetime of the library. */
DATAMUNGE_C_API const datamunge_datasets_RebotManifest* datamunge_datasets_rebot_manifest(void);

DATAMUNGE_C_END
#endif
