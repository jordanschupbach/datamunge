/** @file image_loader.c
 *  @brief Native IDX and CIFAR split metadata and image reads. */
#if !defined(_WIN32)
/** @brief Request the POSIX file seeking declarations. */
#define _POSIX_C_SOURCE 200809L
/** @brief Use 64-bit file offsets on POSIX systems with a 32-bit default. */
#define _FILE_OFFSET_BITS 64
#endif

#include <datamunge/datasets/image_loader.h>
#include <datamunge/base/alloc.h>
#include <datamunge/random/random.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/stat.h>

#if defined(_WIN32)
/** @brief Seek to a 64-bit byte offset on Windows. */
#define seek_file _fseeki64
/** @brief Return the 64-bit byte offset on Windows. */
#define tell_file _ftelli64
#else
/** @brief Seek to a 64-bit byte offset on POSIX. */
#define seek_file fseeko
/** @brief Return the 64-bit byte offset on POSIX. */
#define tell_file ftello
#endif

/** @brief Maximum number of image files in one split (CIFAR-10 training). */
enum { MAX_IMAGE_FILES = 5 /**< Number of CIFAR-10 training batch files. */ };

/** @brief Immutable paths and metadata for a split. */
struct datamunge_datasets_ImageSource {
  datamunge_datasets_ImageDataset dataset; /**< Source format. */
  datamunge_datasets_ImageInfo info;       /**< Dimensions and row count. */
  size_t file_count;                       /**< Active entries in the file tables. */
  char* paths[MAX_IMAGE_FILES];           /**< Image paths owned by the descriptor. */
  int file_rows[MAX_IMAGE_FILES];         /**< Rows in each file. */
  unsigned char* labels;                  /**< Cached IDX labels, or NULL for CIFAR. */
  int header_bytes;                        /**< Bytes before the first row. */
  int label_bytes;                         /**< Label bytes within each CIFAR record. */
};

/** @brief Fashion-MNIST label names, by label. */
static const char* const fashion_names[] = {"T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                                                "Sandal",      "Shirt",   "Sneaker",  "Bag",   "Ankle boot"};

/** @brief CIFAR-10 label names, by label (batches.meta.txt). */
static const char* const cifar10_names[] = {"airplane", "automobile", "bird",  "cat",  "deer",
                                                "dog",      "frog",       "horse", "ship", "truck"};

/** @brief CIFAR-100 fine label names, by label (fine_label_names.txt). */
static const char* const cifar100_fine[] = {
    "apple",        "aquarium_fish", "baby",       "bear",         "beaver",      "bed",        "bee",
    "beetle",       "bicycle",       "bottle",     "bowl",         "boy",         "bridge",     "bus",
    "butterfly",    "camel",         "can",        "castle",       "caterpillar", "cattle",     "chair",
    "chimpanzee",   "clock",         "cloud",      "cockroach",    "couch",       "crab",       "crocodile",
    "cup",          "dinosaur",      "dolphin",    "elephant",     "flatfish",    "forest",     "fox",
    "girl",         "hamster",       "house",      "kangaroo",     "keyboard",    "lamp",       "lawn_mower",
    "leopard",      "lion",          "lizard",     "lobster",      "man",         "maple_tree", "motorcycle",
    "mountain",     "mouse",         "mushroom",   "oak_tree",     "orange",      "orchid",     "otter",
    "palm_tree",    "pear",          "pickup_truck", "pine_tree",  "plain",       "plate",      "poppy",
    "porcupine",    "possum",        "rabbit",     "raccoon",      "ray",         "road",       "rocket",
    "rose",         "sea",           "seal",       "shark",        "shrew",       "skunk",      "skyscraper",
    "snail",        "snake",         "spider",     "squirrel",     "streetcar",   "sunflower",  "sweet_pepper",
    "table",        "tank",          "telephone",  "television",   "tiger",       "tractor",    "train",
    "trout",        "tulip",         "turtle",     "wardrobe",     "whale",       "willow_tree", "wolf",
    "woman",        "worm"};

/** @brief CIFAR-100 coarse (superclass) label names, by label (coarse_label_names.txt). */
static const char* const cifar100_coarse[] = {
    "aquatic_mammals",       "fish",
    "flowers",               "food_containers",
    "fruit_and_vegetables",  "household_electrical_devices",
    "household_furniture",   "insects",
    "large_carnivores",      "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes", "large_omnivores_and_herbivores",
    "medium_mammals",        "non-insect_invertebrates",
    "people",                "reptiles",
    "small_mammals",         "trees",
    "vehicles_1",            "vehicles_2"};

/** @brief Names used by the digit labels, in order. */
static const char* const digit_names[] = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"};

/** @brief Compare a borrowed option with an exact spelling. */
static bool matches(datamunge_text name, const char* value) {
  return name.data && name.size == strlen(value) && memcmp(name.data, value, name.size) == 0;
}

/** @brief Clamp a borrowed name's length for a printf precision. */
static int precision(datamunge_text name) {
  return name.size > INT_MAX ? INT_MAX : (int)name.size;
}

datamunge_status datamunge_datasets_image_source_select(
    datamunge_text dataset, datamunge_text split, datamunge_datasets_ImageDataset* out_dataset, bool* train) {
  if (!out_dataset || !train)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader selector output");
  const bool is_train = matches(split, "train");
  if (!is_train && !matches(split, "test"))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ImageLoader split must be \"train\" or \"test\", got \"%.*s\"",
                           precision(split), split.data ? split.data : "");
  datamunge_datasets_ImageDataset format;
  if (matches(dataset, "mnist")) format = DATAMUNGE_DATASETS_MNIST;
  else if (matches(dataset, "fashion_mnist")) format = DATAMUNGE_DATASETS_FASHION_MNIST;
  else if (matches(dataset, "cifar10")) format = DATAMUNGE_DATASETS_CIFAR10;
  else if (matches(dataset, "cifar100")) format = DATAMUNGE_DATASETS_CIFAR100;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ImageLoader dataset must be mnist, fashion_mnist, cifar10 or cifar100, got \"%.*s\"",
                           precision(dataset), dataset.data ? dataset.data : "");
  *out_dataset = format;
  *train = is_train;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_image_layout(datamunge_text name, datamunge_datasets_ImageLayout* out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader layout output");
  if (matches(name, "nhwc")) *out = DATAMUNGE_DATASETS_IMAGE_NHWC;
  else if (matches(name, "nchw")) *out = DATAMUNGE_DATASETS_IMAGE_NCHW;
  else if (matches(name, "flat")) *out = DATAMUNGE_DATASETS_IMAGE_FLAT;
  else
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
                           "ImageLoader layout must be \"nhwc\", \"nchw\" or \"flat\", got \"%.*s\"",
                           precision(name), name.data ? name.data : "");
  return DATAMUNGE_OK;
}

/** @brief Join a directory and an image filename into an owned narrow path. */
static char* image_path(const char* directory, const char* name) {
  const size_t dir_size = strlen(directory), name_size = strlen(name);
  bool separator = dir_size && directory[dir_size - 1] != '/';
#ifdef _WIN32
  const char slash = '\\';
  if (separator && (directory[dir_size - 1] == '\\' || (dir_size == 2 && directory[1] == ':')))
    separator = false;
#else
  const char slash = '/';
#endif
  if (dir_size > SIZE_MAX - name_size - 2) return NULL;
  char* path = (char*)datamunge_alloc(dir_size + (size_t)separator + name_size + 1);
  if (path) {
    memcpy(path, directory, dir_size);
    if (separator) path[dir_size] = slash;
    memcpy(path + dir_size + (size_t)separator, name, name_size + 1);
  }
  return path;
}

/** @brief Measure an opened file in bytes without narrowing to long. */
static datamunge_status file_size(FILE* file, const char* path, uint64_t* out) {
  const int64_t end = seek_file(file, 0, SEEK_END) == 0 ? tell_file(file) : -1;
  if (end < 0) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot measure dataset file %s", path);
  *out = (uint64_t)end;
  return DATAMUNGE_OK;
}

/** @brief Measure a cached CIFAR batch without opening the image stream. */
static datamunge_status path_size(const char* path, uint64_t* out) {
#ifdef _WIN32
  struct _stat64 info;
  const bool regular = _stat64(path, &info) == 0 && (info.st_mode & _S_IFMT) == _S_IFREG;
#else
  struct stat info;
  const bool regular = stat(path, &info) == 0 && S_ISREG(info.st_mode);
#endif
  if (!regular || info.st_size < 0)
    return datamunge_error(DATAMUNGE_IO_ERROR, "cannot measure dataset file %s", path);
  *out = (uint64_t)info.st_size;
  return DATAMUNGE_OK;
}

/** @brief Decode a big-endian 32-bit IDX field. */
static datamunge_status read_be32(FILE* file, uint32_t* out) {
  unsigned char bytes[4];
  if (fread(bytes, 1, sizeof bytes, file) != sizeof bytes)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated IDX header");
  *out = ((uint32_t)bytes[0] << 24) | ((uint32_t)bytes[1] << 16) | ((uint32_t)bytes[2] << 8) | bytes[3];
  return DATAMUNGE_OK;
}

/** @brief Read and validate an IDX image header and its file length. */
static datamunge_status idx_images(FILE* file, const char* path, datamunge_datasets_ImageInfo* out) {
  uint32_t magic = 0, rows = 0, height = 0, width = 0;
  DATAMUNGE_TRY(read_be32(file, &magic));
  if (magic != 0x00000803)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s is not an IDX image file", path);
  DATAMUNGE_TRY(read_be32(file, &rows));
  DATAMUNGE_TRY(read_be32(file, &height));
  DATAMUNGE_TRY(read_be32(file, &width));
  const uint64_t features = (uint64_t)height * width;
  uint64_t bytes = 0;
  DATAMUNGE_TRY(file_size(file, path, &bytes));
  if (rows > INT_MAX || height > INT_MAX || width > INT_MAX || features > INT_MAX || bytes != 16 + rows * features)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s has the wrong size for its header", path);
  *out = (datamunge_datasets_ImageInfo){(int)rows, (int)height, (int)width, 1, (int)features};
  return DATAMUNGE_OK;
}

/** @brief Read the IDX label header and cache exactly one byte per row. */
static datamunge_status idx_labels(FILE* file, const char* path, datamunge_datasets_ImageSource* source) {
  uint32_t magic = 0, rows = 0;
  DATAMUNGE_TRY(read_be32(file, &magic));
  if (magic != 0x00000801)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s is not an IDX label file", path);
  DATAMUNGE_TRY(read_be32(file, &rows));
  if (rows != (uint32_t)source->info.rows)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s and %s disagree on the number of examples",
                          path, source->paths[0]);
  source->labels = (unsigned char*)datamunge_alloc(rows);
  if (!source->labels) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate IDX labels");
  if (fread(source->labels, 1, rows, file) != rows)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "truncated IDX label file %s", path);
  return DATAMUNGE_OK;
}

/** @brief Load IDX dimensions and labels from the two corresponding files. */
static datamunge_status open_idx(datamunge_datasets_ImageSource* source, bool train, const char* directory) {
  source->paths[0] = image_path(directory, train ? "train-images-idx3-ubyte" : "t10k-images-idx3-ubyte");
  if (!source->paths[0]) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate IDX image path");
  FILE* file = fopen(source->paths[0], "rb");
  if (!file) return datamunge_error(DATAMUNGE_IO_ERROR, "cannot open dataset file %s", source->paths[0]);
  datamunge_status status = idx_images(file, source->paths[0], &source->info);
  fclose(file);
  if (status != DATAMUNGE_OK) return status;

  char* labels = image_path(directory, train ? "train-labels-idx1-ubyte" : "t10k-labels-idx1-ubyte");
  if (!labels) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate IDX label path");
  file = fopen(labels, "rb");
  if (file) {
    status = idx_labels(file, labels, source);
    fclose(file);
  } else {
    status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot open dataset file %s", labels);
  }
  datamunge_free(labels);
  source->file_count = 1;
  source->file_rows[0] = source->info.rows;
  source->header_bytes = 16;
  return status;
}

/** @brief Build the CIFAR split index from the sizes of its fixed-width files. */
static datamunge_status open_cifar(datamunge_datasets_ImageSource* source, bool train, const char* directory) {
  const bool c100 = source->dataset == DATAMUNGE_DATASETS_CIFAR100;
  const char* const cifar10_train[] = {
      "data_batch_1.bin", "data_batch_2.bin", "data_batch_3.bin", "data_batch_4.bin", "data_batch_5.bin",
  };
  source->info = (datamunge_datasets_ImageInfo){0, 32, 32, 3, 3072};
  source->label_bytes = c100 ? 2 : 1;
  source->file_count = !c100 && train ? MAX_IMAGE_FILES : 1;
  const uint64_t record_bytes = (uint64_t)(source->label_bytes + source->info.features);
  for (size_t i = 0; i < source->file_count; ++i) {
    const char* name = c100 ? (train ? "train.bin" : "test.bin") : (train ? cifar10_train[i] : "test_batch.bin");
    char* path = image_path(directory, name);
    if (!path) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate CIFAR batch path");
    source->paths[i] = path;
    uint64_t bytes = 0;
    DATAMUNGE_TRY(path_size(path, &bytes));
    if (!bytes || bytes % record_bytes || bytes / record_bytes > (uint64_t)(INT_MAX - source->info.rows))
      return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "%s is not a CIFAR binary batch file", path);
    source->file_rows[i] = (int)(bytes / record_bytes);
    source->info.rows += source->file_rows[i];
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ImageSource_open(
    datamunge_datasets_ImageDataset dataset, bool train, const char* directory, datamunge_datasets_ImageSource** out) {
  if (!out) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader source output");
  *out = NULL;
  if (!directory || (unsigned)dataset > DATAMUNGE_DATASETS_CIFAR100)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing image source path or invalid format");
  datamunge_datasets_ImageSource* source = (datamunge_datasets_ImageSource*)datamunge_calloc(1, sizeof *source);
  if (!source) return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate ImageLoader source");
  source->dataset = dataset;
  const datamunge_status status = dataset <= DATAMUNGE_DATASETS_FASHION_MNIST
                                      ? open_idx(source, train, directory)
                                      : open_cifar(source, train, directory);
  if (status == DATAMUNGE_OK) *out = source;
  else datamunge_datasets_ImageSource_free(source);
  return status;
}

void datamunge_datasets_ImageSource_free(datamunge_datasets_ImageSource* source) {
  if (!source) return;
  for (size_t i = 0; i < MAX_IMAGE_FILES; ++i) datamunge_free(source->paths[i]);
  datamunge_free(source->labels);
  datamunge_free(source);
}

datamunge_datasets_ImageInfo datamunge_datasets_ImageSource_info(const datamunge_datasets_ImageSource* source) {
  return source ? source->info : (datamunge_datasets_ImageInfo){0};
}

const char* const* datamunge_datasets_ImageSource_class_names(
    const datamunge_datasets_ImageSource* source, bool coarse, size_t* count) {
  const char* const* names = NULL;
  size_t size = 0;
  if (source) {
    switch (source->dataset) {
      case DATAMUNGE_DATASETS_MNIST: names = digit_names; size = 10; break;
      case DATAMUNGE_DATASETS_FASHION_MNIST: names = fashion_names; size = 10; break;
      case DATAMUNGE_DATASETS_CIFAR10: names = cifar10_names; size = 10; break;
      case DATAMUNGE_DATASETS_CIFAR100:
        names = coarse ? cifar100_coarse : cifar100_fine;
        size = coarse ? 20 : 100;
        break;
    }
  }
  if (count) *count = size;
  return names;
}

/** @brief Convert on-disk channel planes to the requested layout. */
static void decode_pixels(const unsigned char* bytes, double* out, datamunge_datasets_ImageInfo info,
                          datamunge_datasets_ImageReadOptions options) {
  const int plane = info.height * info.width;
  const double scale = options.normalize ? 1.0 / 255.0 : 1.0;
  for (int channel = 0; channel < info.channels; ++channel)
    for (int pixel = 0; pixel < plane; ++pixel) {
      const int from = channel * plane + pixel;
      const int to = options.layout == DATAMUNGE_DATASETS_IMAGE_NCHW ? from : pixel * info.channels + channel;
      out[to] = bytes[from] * scale;
    }
}

/** @brief Seek and decode a batch, preserving the requested row order. */
static datamunge_status read_batch(const datamunge_datasets_ImageSource* source, FILE* const* files,
                                   datamunge_datasets_ImageReadOptions options, const int* indices, size_t count,
                                   unsigned char* record, size_t length, int* labels, double* pixels) {
  const int available = options.limit && options.limit < source->info.rows ? options.limit : source->info.rows;
  for (size_t i = 0; i < count; ++i) {
    const int index = indices[i];
    if (index < 0 || index >= available)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ImageLoader::take: index out of range");
    size_t file = 0;
    int local = index;
    while (local >= source->file_rows[file]) local -= source->file_rows[file++];
    const int64_t offset = source->header_bytes + (int64_t)local * (int64_t)length;
    if (seek_file(files[file], offset, SEEK_SET) != 0 || fread(record, 1, length, files[file]) != length)
      return datamunge_error(DATAMUNGE_IO_ERROR, "truncated dataset file %s", source->paths[file]);
    labels[i] = source->labels ? source->labels[index] : record[source->label_bytes == 2 && !options.coarse ? 1 : 0];
    if (source->info.features)
      decode_pixels(record + source->label_bytes, pixels + i * (size_t)source->info.features, source->info, options);
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ImageSource_read(
    const datamunge_datasets_ImageSource* source, datamunge_datasets_ImageReadOptions options,
    const int* indices, size_t count, int* labels, double* pixels) {
  if (!source || options.limit < 0 || (unsigned)options.layout > DATAMUNGE_DATASETS_IMAGE_FLAT ||
      (count && (!indices || !labels || (source->info.features && !pixels))))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid ImageLoader input or output storage");
  const size_t features = (size_t)source->info.features;
  if (count > INT_MAX || (features && count > SIZE_MAX / sizeof *pixels / features))
    return datamunge_error(DATAMUNGE_LENGTH_ERROR, "ImageLoader batch is too large");
  FILE* files[MAX_IMAGE_FILES] = {0};
  datamunge_status status = DATAMUNGE_OK;
  for (size_t i = 0; i < source->file_count; ++i) {
    files[i] = fopen(source->paths[i], "rb");
    if (!files[i]) {
      status = datamunge_error(DATAMUNGE_IO_ERROR, "cannot open dataset file %s", source->paths[i]);
      break;
    }
  }
  if (status == DATAMUNGE_OK && count) {
    const size_t length = features + (size_t)source->label_bytes;
    unsigned char* record = (unsigned char*)datamunge_alloc(length);
    if (record) {
      status = read_batch(source, files, options, indices, count, record, length, labels, pixels);
      datamunge_free(record);
    } else {
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate dataset record");
    }
  }
  for (size_t i = 0; i < source->file_count; ++i)
    if (files[i]) fclose(files[i]);
  return status;
}

datamunge_datasets_ImageCursor datamunge_datasets_ImageCursor_create(
    const datamunge_datasets_ImageSource* source) {
  return (datamunge_datasets_ImageCursor){.rows = source ? source->info.rows : 0, .batch_size = 32};
}

int datamunge_datasets_ImageCursor_size(datamunge_datasets_ImageCursor cursor) {
  return cursor.limit > 0 && cursor.limit < cursor.rows ? cursor.limit : cursor.rows;
}

int datamunge_datasets_ImageCursor_num_batches(datamunge_datasets_ImageCursor cursor) {
  const int rows = datamunge_datasets_ImageCursor_size(cursor);
  if (rows <= 0 || cursor.batch_size <= 0) return 0;
  return rows / cursor.batch_size + (!cursor.drop_last && rows % cursor.batch_size != 0);
}

datamunge_status datamunge_datasets_ImageCursor_order(
    datamunge_datasets_ImageCursor cursor, int* order, datamunge_datasets_ImageShuffle shuffle) {
  const int size = datamunge_datasets_ImageCursor_size(cursor);
  if (size <= 0) return DATAMUNGE_OK;
  if (!order) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader epoch order");
  for (int i = 0; i < size; ++i) order[i] = i;
  if (!cursor.shuffle) return DATAMUNGE_OK;
  if (shuffle) return shuffle(order, (size_t)size, cursor.seed, cursor.epoch);
  datamunge_random_MersenneTwister64 rng;
  const uint64_t seed = ((uint64_t)(uint32_t)cursor.seed << 32) | (uint32_t)cursor.epoch;
  datamunge_random_MersenneTwister64_seed(&rng, seed);
  datamunge_random_Source source = datamunge_random_MersenneTwister64_source(&rng);
  for (int i = size - 1; i > 0; --i) {
    uint64_t j;
    DATAMUNGE_TRY(datamunge_random_uniform_u64(&source, 0, (uint64_t)i, &j));
    const int value = order[i];
    order[i] = order[j];
    order[j] = value;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ImageCursor_range(
    datamunge_datasets_ImageCursor cursor, int batch, size_t* begin, size_t* end) {
  if (!begin || !end) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader batch range output");
  if (batch < 0 || batch >= datamunge_datasets_ImageCursor_num_batches(cursor))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ImageLoader::batch: index out of range");
  *begin = (size_t)batch * (size_t)cursor.batch_size;
  const size_t size = (size_t)datamunge_datasets_ImageCursor_size(cursor);
  *end = *begin + (size_t)cursor.batch_size < size ? *begin + (size_t)cursor.batch_size : size;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_datasets_ImageCursor_next(datamunge_datasets_ImageCursor* cursor, int* batch) {
  if (!cursor || !batch) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing ImageLoader cursor or output");
  if (cursor->position < 0 || cursor->position >= datamunge_datasets_ImageCursor_num_batches(*cursor))
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "ImageLoader::next: epoch finished; call reset() to start the next one");
  *batch = cursor->position++;
  return DATAMUNGE_OK;
}

void datamunge_datasets_ImageCursor_reset(datamunge_datasets_ImageCursor* cursor) {
  if (!cursor) return;
  cursor->epoch = cursor->epoch == INT_MAX ? 0 : cursor->epoch + 1;
  cursor->position = 0;
}
