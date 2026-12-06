/** @file video.c
 *  @brief Native action-video frame decoding, resizing and prepared archive writing. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/image/read_image.h>
#include <datamunge/nn/parallel.h>
#include <stdlib.h>

/** @brief Dataset clip geometry and number of scalar metadata fields. */
enum {
  CLIP_FRAMES = 16, /**< Number of frames per source clip. */
  FRAME_SIZE = 32,  /**< Output height and width. */
  FIELD_COUNT = 4,  /**< Label, person, video ID and segment. */
  MEMBER_COUNT = 5  /**< Four scalar fields plus the resized frames. */
};

/** @brief One borrowed metadata record with its original row position. */
typedef struct VideoClip {
  const char* split;                /**< Split key borrowed from the parsed metadata. */
  size_t order;                     /**< Original row position for stable ordering. */
  int32_t values[FIELD_COUNT];      /**< Label, person, video ID and segment in input order. */
  const char* frames[CLIP_FRAMES];   /**< One path per frame, borrowed from the metadata. */
} VideoClip;

/** @brief Owned arrays and NPZ metadata for one split. */
typedef struct VideoPart {
  float* pixels;                   /**< Packed [clips,frames,height,width,channels] data. */
  int32_t* fields;                 /**< Four contiguous columns of clip metadata. */
  int64_t shape[5];                 /**< Shape of pixels and leading dimension of each field. */
  char* names[MEMBER_COUNT];        /**< Allocated split-prefixed NPZ keys. */
} VideoPart;

/** @brief Parse a sequence of fixed-width clip records in whitespace-delimited order. */
static datamunge_status read_clips(char* text, VideoClip** out, size_t* count) {
  size_t capacity = 0;
  const char* split;
  while ((split = datamunge_datasets_prepare_token(&text)) != NULL) {
    VideoClip clip = {.split = split, .order = *count};
    for (size_t i = 0; i < FIELD_COUNT; ++i)
      if (!datamunge_datasets_prepare_int32(&text, &clip.values[i]))
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "video clip metadata required");
    for (size_t i = 0; i < CLIP_FRAMES; ++i) {
      clip.frames[i] = datamunge_datasets_prepare_token(&text);
      if (!clip.frames[i]) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sixteen source frames required");
    }
    if (*count == capacity) {
      if (capacity > SIZE_MAX / 2 / sizeof clip)
        return datamunge_error(DATAMUNGE_LENGTH_ERROR, "video clip capacity exceeded");
      const size_t next = capacity ? capacity * 2 : 16;
      VideoClip* items = datamunge_realloc(*out, next * sizeof *items);
      if (!items) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate video clips");
      *out = items;
      capacity = next;
    }
    (*out)[(*count)++] = clip;
  }
  return DATAMUNGE_OK;
}

/** @brief Sort by split while preserving input order for matching split keys. */
static int compare_clips(const void* first, const void* second) {
  const VideoClip* a = first;
  const VideoClip* b = second;
  const int key = strcmp(a->split, b->split);
  return key ? key : (a->order > b->order) - (a->order < b->order);
}

/** @brief Find the end of a consecutive run with the same split key. */
static size_t split_end(const VideoClip* clips, size_t first, size_t count) {
  size_t end = first + 1;
  while (end < count && strcmp(clips[first].split, clips[end].split) == 0) ++end;
  return end;
}

/** @brief Reserve packed output after determining the split channel count from the first frame. */
static datamunge_status allocate_pixels(VideoPart* part, int channels) {
  const size_t per_clip = CLIP_FRAMES * FRAME_SIZE * FRAME_SIZE * (size_t)channels;
  size_t bytes;
  DATAMUNGE_TRY(datamunge_nn_binary_product((size_t)part->shape[0], per_clip * sizeof(float), &bytes));
  part->pixels = datamunge_alloc(bytes);
  if (!part->pixels) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate prepared video frames");
  part->shape[4] = channels;
  return DATAMUNGE_OK;
}

/** @brief Read and normalize one frame into its final position inside the split. */
static datamunge_status prepare_frame(const char* root, const char* name, VideoPart* part, size_t index) {
  char* path = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_path(root, name, &path));
  uint8_t* pixels = NULL;
  int width, height, channels;
  datamunge_status status = datamunge_image_read_image(path, &pixels, &width, &height, &channels);
  datamunge_free(path);
  if (status == DATAMUNGE_OK) {
    if (channels < 1 || channels > 4 || width <= 0 || height <= 0) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid video frame dimensions");
    } else if (!part->pixels) {
      status = allocate_pixels(part, channels);
    } else if (channels != part->shape[4]) {
      status = datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "video frames must have equal channel counts per split");
    }
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_resize(pixels, width, height, channels, FRAME_SIZE, false,
        part->pixels + index * FRAME_SIZE * FRAME_SIZE * (size_t)channels);
  datamunge_free(pixels);
  return status;
}

/** @brief Materialize one split with the original member ordering and integer metadata. */
static datamunge_status prepare_part(const char* root, const VideoClip* clips, size_t count,
                                     VideoPart* part, datamunge_nn_NpyArray arrays[MEMBER_COUNT]) {
  if (count > INT64_MAX || count > SIZE_MAX / FIELD_COUNT / sizeof(int32_t))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "video split capacity exceeded");
  part->shape[0] = (int64_t)count;
  part->shape[1] = CLIP_FRAMES;
  part->shape[2] = part->shape[3] = FRAME_SIZE;
  part->fields = datamunge_alloc(count * FIELD_COUNT * sizeof *part->fields);
  if (!part->fields) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate video clip labels");
  for (size_t i = 0; i < count; ++i) {
    for (size_t f = 0; f < FIELD_COUNT; ++f) part->fields[f * count + i] = clips[i].values[f];
    for (size_t f = 0; f < CLIP_FRAMES; ++f)
      DATAMUNGE_TRY(prepare_frame(root, clips[i].frames[f], part, i * CLIP_FRAMES + f));
  }
  static const char* const suffixes[MEMBER_COUNT] = {"label", "person", "rgb", "segment", "video_id"};
  static const size_t columns[MEMBER_COUNT] = {0, 1, 0, 3, 2};
  for (size_t i = 0; i < MEMBER_COUNT; ++i) {
    datamunge_text_buffer name = {0};
    datamunge_text_appendf(&name, "%s_%s", clips[0].split, suffixes[i]);
    DATAMUNGE_TRY(datamunge_text_take(&name, &part->names[i]));
    const bool rgb = i == 2;
    const void* storage = rgb ? (void*)part->pixels : (void*)(part->fields + columns[i] * count);
    const size_t bytes = rgb ? count * CLIP_FRAMES * FRAME_SIZE * FRAME_SIZE * (size_t)part->shape[4] * sizeof(float)
                             : count * sizeof(int32_t);
    arrays[i] = (datamunge_nn_NpyArray){datamunge_text_of(part->names[i]), storage,
        {part->shape, NULL, rgb ? 5u : 1u, 0, bytes, rgb ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_INT32}};
  }
  return DATAMUNGE_OK;
}

/** @brief Release all split storage, including a partially constructed split. */
static void free_parts(VideoPart* parts, size_t count) {
  if (!parts) return;
  for (size_t i = 0; i < count; ++i) {
    datamunge_free(parts[i].pixels);
    datamunge_free(parts[i].fields);
    for (size_t f = 0; f < MEMBER_COUNT; ++f) datamunge_free(parts[i].names[f]);
  }
  datamunge_free(parts);
}

/** @brief Materialize sorted splits and publish a complete action-video archive. */
static datamunge_status write_video(const char* root, VideoClip* clips, size_t count) {
  size_t groups = 0;
  if (count) qsort(clips, count, sizeof *clips, compare_clips);
  for (size_t i = 0; i < count; i = split_end(clips, i, count)) ++groups;
  if (!groups) return datamunge_datasets_prepare_npz(root, "action_video.npz", NULL, 0);
  if (groups > UINT16_MAX / MEMBER_COUNT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "video split capacity exceeded");
  VideoPart* parts = datamunge_calloc(groups, sizeof *parts);
  datamunge_nn_NpyArray* arrays = parts ? datamunge_calloc(groups * MEMBER_COUNT, sizeof *arrays) : NULL;
  datamunge_status status = arrays ? DATAMUNGE_OK
      : datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate video splits");
  size_t first = 0;
  for (size_t i = 0; status == DATAMUNGE_OK && i < groups; ++i) {
    const size_t end = split_end(clips, first, count);
    status = prepare_part(root, clips + first, end - first, &parts[i], arrays + i * MEMBER_COUNT);
    first = end;
  }
  if (status == DATAMUNGE_OK)
    status = datamunge_datasets_prepare_npz(root, "action_video.npz", arrays, groups * MEMBER_COUNT);
  datamunge_free(arrays);
  free_parts(parts, groups);
  return status;
}

datamunge_status datamunge_datasets_prepare_video(const char* root) {
  DATAMUNGE_TRY(datamunge_nn_set_num_threads(2));
  if (!root) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected action-video metadata root");
  char* text = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_text(root, "clip_rows.tsv", &text));
  VideoClip* clips = NULL;
  size_t count = 0;
  datamunge_status status = read_clips(text, &clips, &count);
  if (status == DATAMUNGE_OK) status = write_video(root, clips, count);
  if (status == DATAMUNGE_OK)
    printf("Tensor RGB ingress/32x32bilinear/scaling saved for%zuoriginal clips.\n", count);
  datamunge_free(clips);
  datamunge_free(text);
  return status;
}
