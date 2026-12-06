/** @file staging.h
 *  @brief Private native staging directory with scoped cleanup. */
#ifndef DATAMUNGE_DATASETS_STAGING_H
#define DATAMUNGE_DATASETS_STAGING_H

#include <datamunge/nn/binary.h>

DATAMUNGE_C_BEGIN

/** @brief An owned temporary directory created for one dataset operation. */
typedef struct datamunge_datasets_Staging datamunge_datasets_Staging;

/** @brief Preserve the existing staging name prefixes for each caller. */
typedef enum datamunge_datasets_StagingKind {
  DATAMUNGE_DATASETS_STAGE_NATIVE,  /**< .native- prefix for asset preparation. */
  DATAMUNGE_DATASETS_STAGE_PREPARE  /**< .prepare- prefix for downloads. */
} datamunge_datasets_StagingKind;

/** @brief Create a unique staging directory inside an existing parent.
 *  @param parent Native directory path. An empty path uses the current directory.
 *  @param kind Filename prefix convention.
 *  @param native_error Optional destination for errno or a Win32 error on I/O failure.
 *  @param out Receives an owning handle on success and NULL on failure.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_NO_MEMORY, DATAMUNGE_IO_ERROR,
 *          or DATAMUNGE_RUNTIME_ERROR if all candidate names were taken. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_Staging_create(
    const datamunge_nn_PathChar* parent, datamunge_datasets_StagingKind kind, int* native_error,
    datamunge_datasets_Staging** out);

/** @brief Borrow the path of the temporary directory.
 *  @param stage Live staging handle, or NULL.
 *  @return Immutable native path until release, or NULL for a null handle. */
DATAMUNGE_C_API const datamunge_nn_PathChar* datamunge_datasets_Staging_path(
    const datamunge_datasets_Staging* stage);

/** @brief Remove remaining staged contents and release the handle.
 *  Cleanup is best effort and removes links themselves without following them.
 *  A directory published by moving it out of the staging location is left in place.
 *  @param stage Owned staging handle, or NULL. */
DATAMUNGE_C_API void datamunge_datasets_Staging_free(datamunge_datasets_Staging* stage);

DATAMUNGE_C_END
#endif
