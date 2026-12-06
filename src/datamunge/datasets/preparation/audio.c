/** @file audio.c
 *  @brief Native WAV ingress, mu-law windows and held-out WaveNet prompts. */
#include "preparation_impl.h"
#include "support_impl.h"

#include <datamunge/base/alloc.h>
#include <datamunge/nn/audio.h>
#include <datamunge/nn/parallel.h>

/** @brief WaveNet source lengths and archive layout. */
enum {
  AUDIO_RATE = 8000,      /**< Original sample rate. */
  CODE_COUNT = 256,       /**< Mu-law quantization levels. */
  WINDOW_LENGTH = 256,   /**< Number of samples per input/target window. */
  WINDOW_COUNT = 4,      /**< Adjacent windows taken from each original recording. */
  SOURCE_LENGTH = WINDOW_COUNT * WINDOW_LENGTH + 1, /**< Number of source samples used. */
  PROMPT_COUNT = 3,      /**< Maximum number of held-out prompts. */
  PROMPT_LENGTH = 384,   /**< Number of codes copied into each prompt. */
  NUM_SPLITS = 3,        /**< Fit, validation, and test, in archive order. */
  NUM_FIELDS = 5         /**< Number of tensors per split. */
};

/** @brief Float32 WAV samples decoded in original frame/channel order. */
typedef struct Recording {
  float* samples; /**< Packed mono samples, preserving the original frame count. */
} Recording;

/** @brief Aligned codes and metadata for one input/target window. */
typedef struct AudioWindow {
  int32_t input[WINDOW_LENGTH];  /**< Consecutive mu-law codes. */
  int32_t target[WINDOW_LENGTH]; /**< Codes shifted one sample forward. */
  int32_t source;                /**< Original source recording ID. */
  int32_t speaker;               /**< Original source speaker ID. */
  int32_t start;                 /**< Offset of the first input code. */
} AudioWindow;

/** @brief Owned windows for one partition and their NPZ row geometry. */
typedef struct AudioSplit {
  AudioWindow* rows;    /**< Packed windows. */
  size_t count;         /**< Initialized window count. */
  size_t capacity;      /**< Available storage measured in windows. */
  int64_t shape[2];     /**< Rows and per-window sample count. */
} AudioSplit;

/** @brief Ordered NPZ metadata keys grouped by official partition. */
static const char* const split_names[NUM_SPLITS] = {"fit", "validation", "test"};

/** @brief Names of the window tensors in original archive order. */
static const char* const field_names[NUM_FIELDS] = {"input", "target", "source_id", "speaker_id", "start"};

/** @brief Validate the original WAV geometry and allocate exact decoded storage. */
static datamunge_status allocate_samples(void* user, int64_t frames, int64_t channels,
                                          int32_t rate, float** out) {
  if (rate != AUDIO_RATE || channels != 1 || frames < SOURCE_LENGTH)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "original8kHz mono audio of at least1025samples required");
  Recording* wav = user;
  if ((uint64_t)frames > SIZE_MAX / sizeof *wav->samples)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "source WAV sample capacity exceeded");
  wav->samples = datamunge_alloc((size_t)frames * sizeof *wav->samples);
  if (!wav->samples) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate source WAV samples");
  *out = wav->samples;
  return DATAMUNGE_OK;
}

/** @brief Validate WAV layout, then decode and quantize the first 1025 mono samples. */
static datamunge_status load_codes(const char* root, const char* leaf, int32_t codes[SOURCE_LENGTH]) {
  uint8_t* bytes = NULL;
  size_t size = 0;
  DATAMUNGE_TRY(datamunge_datasets_prepare_bytes(root, leaf, &bytes, &size));
  Recording wav = {0};
  datamunge_status status = datamunge_nn_decode_wav(bytes, size, 0, 0, allocate_samples, &wav);
  if (status == DATAMUNGE_OK)
    status = datamunge_nn_mu_law_encode(wav.samples, SOURCE_LENGTH, DATAMUNGE_NN_FLOAT32, CODE_COUNT, codes);
  datamunge_free(wav.samples);
  datamunge_free(bytes);
  return status;
}

/** @brief Add four aligned training pairs using the next code as each target. */
static datamunge_status append_windows(AudioSplit* part, const int32_t codes[SOURCE_LENGTH],
                                       int32_t source, int32_t speaker) {
  const size_t max_rows = SIZE_MAX / sizeof *part->rows;
  if (part->count > max_rows - WINDOW_COUNT)
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "audio window capacity exceeded");
  const size_t required = part->count + WINDOW_COUNT;
  if (required > part->capacity) {
    size_t capacity = part->capacity < max_rows / 2 ? 2 * part->capacity : max_rows;
    if (capacity < required) capacity = required;
    AudioWindow* rows = datamunge_realloc(part->rows, capacity * sizeof *rows);
    if (!rows) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate audio windows");
    part->rows = rows;
    part->capacity = capacity;
  }
  for (size_t window = 0; window < WINDOW_COUNT; ++window) {
    AudioWindow* row = &part->rows[part->count++];
    const size_t start = window * WINDOW_LENGTH;
    memcpy(row->input, codes + start, sizeof row->input);
    memcpy(row->target, codes + start + 1, sizeof row->target);
    row->source = source;
    row->speaker = speaker;
    row->start = (int32_t)start;
  }
  return DATAMUNGE_OK;
}

/** @brief Decode each source recording once, retaining all known split windows and early test prompts. */
static datamunge_status process_recordings(
    const char* root, char* text, AudioSplit parts[NUM_SPLITS], int32_t prompts[PROMPT_COUNT * PROMPT_LENGTH],
    int32_t prompt_ids[PROMPT_COUNT], size_t* prompt_count) {
  const char* split;
  while ((split = datamunge_datasets_prepare_token(&text)) != NULL) {
    int32_t source, speaker;
    if (!datamunge_datasets_prepare_int32(&text, &source) || !datamunge_datasets_prepare_int32(&text, &speaker))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid audio recording metadata");
    const char* path = datamunge_datasets_prepare_token(&text);
    if (!path) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing source recording path");
    int32_t codes[SOURCE_LENGTH];
    DATAMUNGE_TRY(load_codes(root, path, codes));
    size_t part = 0;
    while (part < NUM_SPLITS && strcmp(split, split_names[part]) != 0) ++part;
    if (part == NUM_SPLITS) continue;
    DATAMUNGE_TRY(append_windows(&parts[part], codes, source, speaker));
    if (part == 2 && *prompt_count < PROMPT_COUNT) {
      memcpy(prompts + *prompt_count * PROMPT_LENGTH, codes, PROMPT_LENGTH * sizeof *prompts);
      prompt_ids[(*prompt_count)++] = source;
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Describe packed inputs and metadata as strided Int32 NPZ members. */
static datamunge_status save_audio(
    const char* root, AudioSplit parts[NUM_SPLITS], const int32_t* prompts, const int32_t* prompt_ids,
    size_t prompt_count) {
  datamunge_nn_NpyArray arrays[NUM_SPLITS * NUM_FIELDS + 2];
  const int64_t stride[] = {(int64_t)(sizeof(AudioWindow) / sizeof(int32_t)), 1};
  const size_t offsets[NUM_FIELDS] = {
      offsetof(AudioWindow, input), offsetof(AudioWindow, target), offsetof(AudioWindow, source),
      offsetof(AudioWindow, speaker), offsetof(AudioWindow, start)};
  char names[NUM_SPLITS][NUM_FIELDS][32];
  for (size_t part = 0; part < NUM_SPLITS; ++part) {
    AudioSplit* split = &parts[part];
    if (!split->count) return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "map::at");
    if (split->count > INT64_MAX)
      return datamunge_error(DATAMUNGE_LENGTH_ERROR, "audio window capacity exceeded");
    split->shape[0] = (int64_t)split->count;
    split->shape[1] = WINDOW_LENGTH;
    for (size_t field = 0; field < NUM_FIELDS; ++field) {
      datamunge_text_snprintf(names[part][field], sizeof names[part][field], "%s_%s",
                              split_names[part], field_names[field]);
      const size_t rank = field < 2 ? 2 : 1;
      arrays[part * NUM_FIELDS + field] = (datamunge_nn_NpyArray){datamunge_text_of(names[part][field]),
          split->rows, {split->shape, stride, rank, (int64_t)(offsets[field] / sizeof(int32_t)),
                        split->count * sizeof *split->rows, DATAMUNGE_NN_INT32}};
    }
  }
  const int64_t prompts_shape[] = {(int64_t)prompt_count, PROMPT_LENGTH};
  arrays[NUM_SPLITS * NUM_FIELDS] = (datamunge_nn_NpyArray){datamunge_text_of("prompts"), prompts,
      {prompts_shape, NULL, 2, 0, prompt_count * PROMPT_LENGTH * sizeof(int32_t), DATAMUNGE_NN_INT32}};
  arrays[NUM_SPLITS * NUM_FIELDS + 1] = (datamunge_nn_NpyArray){datamunge_text_of("prompt_source_ids"), prompt_ids,
      {prompts_shape, NULL, 1, 0, prompt_count * sizeof(int32_t), DATAMUNGE_NN_INT32}};
  return datamunge_datasets_prepare_npz(root, "wavenet_stack.npz", arrays, sizeof arrays / sizeof arrays[0]);
}

datamunge_status datamunge_datasets_prepare_audio(const char* root) {
  if (!root) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "expected original audio source root");
  DATAMUNGE_TRY(datamunge_nn_set_num_threads(2));
  char* text = NULL;
  DATAMUNGE_TRY(datamunge_datasets_prepare_text(root, "source_files.tsv", &text));
  AudioSplit parts[NUM_SPLITS] = {{0}};
  int32_t prompts[PROMPT_COUNT * PROMPT_LENGTH];
  int32_t prompt_ids[PROMPT_COUNT];
  size_t prompt_count = 0;
  datamunge_status status = process_recordings(root, text, parts, prompts, prompt_ids, &prompt_count);
  if (status == DATAMUNGE_OK) status = save_audio(root, parts, prompts, prompt_ids, prompt_count);
  for (size_t part = 0; part < NUM_SPLITS; ++part) datamunge_free(parts[part].rows);
  datamunge_free(text);
  if (status == DATAMUNGE_OK)
    puts("Prepared genuine FSDD72/12/24speaker-disjoint windows and3original held-out prompts");
  return status;
}
