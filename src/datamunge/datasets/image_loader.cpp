/// @file image_loader.cpp
/// @brief ImageLoader: IDX/CIFAR file layout, epoch ordering, and per-batch disk reads.

#include <datamunge/base/bridge.hpp>
#include <datamunge/datasets/download.hpp>
#include <datamunge/datasets/image_loader.hpp>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::datasets {

int ImageBatch::size() const noexcept { return shape.empty() ? 0 : shape[0]; }

int ImageBatch::features() const noexcept {
  int n = 1;
  for (std::size_t i = 1; i < shape.size(); ++i) n *= shape[i];
  return shape.empty() ? 0 : n;
}

std::vector<double> ImageBatch::image(int i) const {
  if (i < 0 || i >= size()) throw std::out_of_range("ImageBatch::image: index out of range");
  const auto f = static_cast<std::size_t>(features());
  return {pixels.begin() + static_cast<std::ptrdiff_t>(f * i), pixels.begin() + static_cast<std::ptrdiff_t>(f * (i + 1))};
}

ImageLoader::ImageLoader(const std::string& dataset, const std::string& split, const std::string& directory)
    : dataset_(dataset), split_(split) {
  datamunge_datasets_ImageDataset format;
  bool train;
  base::check(datamunge_datasets_image_source_select(base::text(dataset), base::text(split), &format, &train));
  directory_ = fetch(dataset, directory);
  datamunge_datasets_ImageSource* source = nullptr;
  base::check(datamunge_datasets_ImageSource_open(format, train, directory_.c_str(), &source));
  source_ = std::shared_ptr<datamunge_datasets_ImageSource>(source, datamunge_datasets_ImageSource_free);
  cursor_ = datamunge_datasets_ImageCursor_create(source_.get());
  reorder();
}

ImageLoader& ImageLoader::set_batch_size(int size) {
  if (size <= 0) throw std::invalid_argument("ImageLoader batch size must be positive");
  cursor_.batch_size = size;
  cursor_.position = 0;
  return *this;
}

ImageLoader& ImageLoader::set_shuffle(bool shuffle) {
  cursor_.shuffle = shuffle;
  reorder();
  return *this;
}

ImageLoader& ImageLoader::set_seed(int seed) {
  cursor_.seed = seed;
  reorder();
  return *this;
}

ImageLoader& ImageLoader::set_drop_last(bool drop_last) {
  cursor_.drop_last = drop_last;
  cursor_.position = 0;
  return *this;
}

ImageLoader& ImageLoader::set_normalize(bool normalize) {
  read_options_.normalize = normalize;
  cursor_.position = 0;
  return *this;
}

ImageLoader& ImageLoader::set_layout(const std::string& layout) {
  datamunge_datasets_ImageLayout parsed;
  base::check(datamunge_datasets_image_layout(base::text(layout), &parsed));
  layout_ = layout;
  read_options_.layout = parsed;
  cursor_.position = 0;
  return *this;
}

ImageLoader& ImageLoader::set_limit(int count) {
  if (count < 0) throw std::invalid_argument("ImageLoader limit must not be negative");
  cursor_.limit = count;
  reorder();
  return *this;
}

ImageLoader& ImageLoader::set_coarse_labels(bool coarse) {
  read_options_.coarse = coarse;
  cursor_.position = 0;
  return *this;
}

const std::string& ImageLoader::dataset() const noexcept { return dataset_; }
const std::string& ImageLoader::split() const noexcept { return split_; }
const std::string& ImageLoader::directory() const noexcept { return directory_; }
int ImageLoader::batch_size() const noexcept { return cursor_.batch_size; }
bool ImageLoader::shuffle() const noexcept { return cursor_.shuffle; }
int ImageLoader::seed() const noexcept { return cursor_.seed; }
bool ImageLoader::drop_last() const noexcept { return cursor_.drop_last; }
bool ImageLoader::normalize() const noexcept { return read_options_.normalize; }
const std::string& ImageLoader::layout() const noexcept { return layout_; }
bool ImageLoader::coarse_labels() const noexcept { return read_options_.coarse; }

int ImageLoader::size() const noexcept { return datamunge_datasets_ImageCursor_size(cursor_); }
int ImageLoader::split_size() const noexcept { return datamunge_datasets_ImageSource_info(source_.get()).rows; }

int ImageLoader::num_batches() const noexcept {
  return datamunge_datasets_ImageCursor_num_batches(cursor_);
}

int ImageLoader::height() const noexcept { return datamunge_datasets_ImageSource_info(source_.get()).height; }
int ImageLoader::width() const noexcept { return datamunge_datasets_ImageSource_info(source_.get()).width; }
int ImageLoader::channels() const noexcept { return datamunge_datasets_ImageSource_info(source_.get()).channels; }

int ImageLoader::num_classes() const noexcept {
  std::size_t count;
  datamunge_datasets_ImageSource_class_names(source_.get(), read_options_.coarse, &count);
  return static_cast<int>(count);
}

std::vector<std::string> ImageLoader::class_names() const {
  std::size_t count;
  const auto names = datamunge_datasets_ImageSource_class_names(source_.get(), read_options_.coarse, &count);
  return count ? std::vector<std::string>(names, names + count) : std::vector<std::string>{};
}

int ImageLoader::epoch() const noexcept { return cursor_.epoch; }
int ImageLoader::position() const noexcept { return cursor_.position; }

bool ImageLoader::has_next() const noexcept { return cursor_.position < num_batches(); }

ImageBatch ImageLoader::next() {
  int index;
  base::check(datamunge_datasets_ImageCursor_next(&cursor_, &index));
  return batch(index);
}

void ImageLoader::reset() {
  datamunge_datasets_ImageCursor_reset(&cursor_);
  reorder();
}

void ImageLoader::reorder() {
  cursor_.position = 0;
  order_.resize(static_cast<std::size_t>(size()));
  // The standard library controls the historical C++ permutation for a given seed.
  base::check(datamunge_datasets_ImageCursor_order(cursor_, order_.data(),
      [](int* order, std::size_t count, int seed, int epoch) {
        return base::guard([&] {
          std::seed_seq seq{static_cast<std::uint32_t>(seed), static_cast<std::uint32_t>(epoch)};
          std::mt19937_64 rng(seq);
          std::shuffle(order, order + count, rng);
        });
      }));
}

ImageBatch ImageLoader::batch(int index) const {
  std::size_t begin, end;
  base::check(datamunge_datasets_ImageCursor_range(cursor_, index, &begin, &end));
  return take(std::vector<int>(order_.begin() + static_cast<std::ptrdiff_t>(begin),
                               order_.begin() + static_cast<std::ptrdiff_t>(end)));
}

ImageBatch ImageLoader::load_all() const {
  auto split_order = cursor_;
  split_order.shuffle = false;
  std::vector<int> all(static_cast<std::size_t>(size()));
  base::check(datamunge_datasets_ImageCursor_order(split_order, all.data(), nullptr));
  return take(all);
}

ImageBatch ImageLoader::take(const std::vector<int>& indices) const {
  const auto info = datamunge_datasets_ImageSource_info(source_.get());
  const auto features = static_cast<std::size_t>(info.features);
  if (indices.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
      (features && indices.size() > std::vector<double>().max_size() / features))
    throw std::length_error("ImageLoader batch is too large");

  const auto layout = read_options_.layout;
  const int n = static_cast<int>(indices.size());
  ImageBatch out;
  out.indices = indices;
  out.labels.resize(indices.size());
  out.pixels.resize(indices.size() * features);
  if (layout == DATAMUNGE_DATASETS_IMAGE_NHWC)
    out.shape = {n, info.height, info.width, info.channels};
  else if (layout == DATAMUNGE_DATASETS_IMAGE_NCHW)
    out.shape = {n, info.channels, info.height, info.width};
  else
    out.shape = {n, info.features};
  auto options = read_options_;
  options.limit = cursor_.limit;
  base::check(datamunge_datasets_ImageSource_read(
      source_.get(), options, indices.data(), indices.size(), out.labels.data(), out.pixels.data()));
  return out;
}

} // namespace datamunge::datasets
