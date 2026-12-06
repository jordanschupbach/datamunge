/** @file preparation_impl.h
 *  @brief Native preparation entry points called by the C++ report adapters. */
#ifndef DATAMUNGE_DATASETS_PREPARATION_IMPL_H
#define DATAMUNGE_DATASETS_PREPARATION_IMPL_H

#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Convert time-series samples and aligned labels into a prepared NPZ.
 *  @param root Directory containing config.tsv and raw_signals.tsv.
 *  @param output Output archive basename or absolute path.
 *  @return DATAMUNGE_OK or a metadata, extent, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_signals(const char* root, const char* output);

/** @brief Decode, resize and pack prepared action-video frames and metadata.
 *  @param root Directory containing clip_rows.tsv and its referenced images.
 *  @return DATAMUNGE_OK or a metadata, image, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_video(const char* root);

/** @brief Select balanced distinct CT cubes from the pinned NoduleMNIST3D array splits.
 *  @param root Directory containing nodulemnist3d.npz. Receives medical_volume.npz
 *              and selected_rows.tsv after all source rows have been validated.
 *  @return DATAMUNGE_OK or a source, dtype, extent, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_medical(const char* root);

/** @brief Decode and quantize source-disjoint speech windows and held-out prompts.
 *  @param root Directory containing source_files.tsv and its referenced recordings.
 *  @return DATAMUNGE_OK or a metadata, WAV, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_audio(const char* root);

/** @brief Resize the balanced Flowers102 source rows and publish flowers.npz.
 *  @param root Directory containing prepared_rows.tsv and the original jpg files.
 *  @return DATAMUNGE_OK or a metadata, image, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_flowers(const char* root);

/** @brief Publish the COCO128 original RGB and independent presence labels.
 *  @param root Directory containing prepared_rows.tsv and coco128/images/train2017.
 *  @return DATAMUNGE_OK or a source, split, image, allocation or I/O error. */
DATAMUNGE_C_API datamunge_status datamunge_datasets_prepare_multilabel(const char* root);

DATAMUNGE_C_END
#endif
