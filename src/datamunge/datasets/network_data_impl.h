/** @file network_data_impl.h
 *  @brief Internal metadata for the original karate-club archive and members. */
#ifndef DATAMUNGE_DATASETS_NETWORK_DATA_INTERNAL_H
#define DATAMUNGE_DATASETS_NETWORK_DATA_INTERNAL_H

#include <datamunge/datasets/network_data.h>

DATAMUNGE_C_BEGIN

/** @brief Pinned karate-club cache metadata used by the acquisition adapter. */
typedef struct datamunge_datasets_KarateSource {
  const char* url;          /**< URL of the original archive. */
  const char* archive_name; /**< Cached archive filename. */
  const char* archive_sha;  /**< Archive SHA-256 digest. */
  size_t archive_bytes;    /**< Original archive size. */
  const char* graph_name;   /**< Name of the graph member. */
  const char* graph_sha;    /**< Graph member SHA-256 digest. */
  const char* readme_name;  /**< Name of the README member. */
  const char* readme_sha;   /**< README member SHA-256 digest. */
  size_t unpacked_limit;    /**< Maximum extracted byte count. */
} datamunge_datasets_KarateSource;

/** @brief Borrow the pinned karate-club manifest.
 *  @return Immutable metadata valid for the lifetime of the library. */
DATAMUNGE_C_API const datamunge_datasets_KarateSource* datamunge_datasets_karate_source(void);

/** @brief Cache services supplied by the shared dataset acquisition layer. */
typedef struct datamunge_datasets_KarateCacheOps {
  /** @brief Obtain and verify the original archive. */
  datamunge_status (*fetch)(void* context, const datamunge_datasets_KarateSource* source);
  /** @brief Check an optional cached member. A present member with a wrong digest is an error. */
  datamunge_status (*member)(void* context, const char* name, const char* sha, bool* exists);
  /** @brief Extract the two pinned members under the manifest's byte limit. */
  datamunge_status (*extract)(void* context, const datamunge_datasets_KarateSource* source);
} datamunge_datasets_KarateCacheOps;

/** @brief Verify the archive and the existing members before extracting any missing members.
 *
 *  Verify again before returning. A corrupt existing member stops acquisition
 *  before extraction, so that member remains available for inspection.
 *  @param ops Cache callbacks for the caller's directory.
 *  @param context Borrowed state passed through to each callback.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for missing callbacks,
 *          DATAMUNGE_RUNTIME_ERROR for absent members after extraction, or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_karate_prepare(
    const datamunge_datasets_KarateCacheOps* ops, void* context);

DATAMUNGE_C_END
#endif
