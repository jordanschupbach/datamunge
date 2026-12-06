// Index ops: gather/scatter families, one_hot, top_k, argsort.

#include <datamunge/base/bridge.hpp>
#include <datamunge/nn/index.h>
#include <datamunge/nn/shape.h>

#include "detail.hpp"

namespace datamunge::nn {

using detail::nograd;

namespace {

using Grads = std::vector<Tensor>;

/// How out-of-range indices are treated. Strict: negatives wrap, others
/// throw (TF Gather on CPU). Drop: anything outside [0, n) is ignored, and
/// gathers read 0 there (TF UnsortedSegmentSum).
enum class IndexMode { Strict, Drop };

/// Read CPU indices in the exact signed representation consumed by the C kernels.
Tensor index_values(const Tensor& indices, const char* what) {
  if (!is_integral(indices.dtype()))
    throw std::invalid_argument(std::string(what) + ": indices must be int32 or int64, got " +
                                dtype_name(indices.dtype()));
  if (indices.device().backend != compute::Backend::CPU)
    throw std::logic_error("to_vector: transfer GPU tensors to an explicit CPU context first");
  return detail::cast_raw(indices, DType::Int64).contiguous();
}

/// Translate one batch of indices while retaining the operation's error text.
std::vector<std::int64_t> resolve(const Tensor& indices, std::int64_t extent, IndexMode mode, const char* what) {
  std::vector<std::int64_t> resolved(static_cast<std::size_t>(indices.numel()));
  const auto status = datamunge_nn_resolve_indices(
      indices.data_ptr<std::int64_t>(), resolved.data(), resolved.size(), extent, mode == IndexMode::Drop, what);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return resolved;
}

/// Compute the product of a contiguous range of dimensions.
std::size_t extent_product(const std::int64_t* dims, std::size_t rank) {
  std::int64_t count;
  const auto status = datamunge_nn_shape_numel(dims, rank, &count);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return static_cast<std::size_t>(count);
}

struct AxisSplit {
  std::size_t outer, extent, inner;
};

AxisSplit split_at(const Shape& shape, std::size_t axis, std::size_t removed, std::size_t extent) {
  return {extent_product(shape.data(), axis), extent,
          extent_product(axis + removed ? shape.data() + axis + removed : shape.data(), shape.size() - axis - removed)};
}

Tensor scatter_add_axis(const Tensor& updates, const Tensor& indices, std::int64_t axis, std::int64_t n,
                        IndexMode mode);

/// out = x.shape[:axis] + indices.shape + x.shape[axis+1:]
Tensor gather_axis(const Tensor& x, const Tensor& indices, std::int64_t axis, IndexMode mode) {
  const auto idx = index_values(indices, "gather");
  const auto n = x.shape()[static_cast<std::size_t>(axis)];
  const auto split = split_at(x.shape(), static_cast<std::size_t>(axis), 1, static_cast<std::size_t>(n));
  Shape shape(x.shape().begin(), x.shape().begin() + axis);
  shape.insert(shape.end(), indices.shape().begin(), indices.shape().end());
  shape.insert(shape.end(), x.shape().begin() + axis + 1, x.shape().end());
  const auto resolved = resolve(idx, n, mode, "gather");
  Tensor out = empty(shape, x.dtype());
  {
    NoGradGuard guard;
    const Tensor packed = nograd(x).contiguous();
    const auto* input = packed.impl()->storage->bytes.host_data();
    auto* output = out.impl()->storage->bytes.host_data();
    const std::size_t width = dtype_size(x.dtype());
    const auto status = datamunge_nn_gather_blocks(
        input + static_cast<std::size_t>(packed.offset()) * width, output,
        split.outer, split.extent, split.inner, resolved.data(), resolved.size(), width);
    if (status != DATAMUNGE_OK)
      base::check(status);
  }
  record("GatherV2", {x}, {out}, [indices, axis, n, mode](const Grads& g, const Grads&) {
    return Grads{scatter_add_axis(g[0], indices, axis, n, mode)};
  });
  return out;
}

/// Inverse of gather_axis: sums `updates` (shape pre + indices.shape + post)
/// into zeros of shape pre + [n] + post.
Tensor scatter_add_axis(const Tensor& updates, const Tensor& indices, std::int64_t axis, std::int64_t n,
                        IndexMode mode) {
  const auto   idx  = index_values(indices, "scatter");
  const auto   irank = static_cast<std::int64_t>(indices.dim());
  const Shape& us   = updates.shape();
  if (static_cast<std::int64_t>(us.size()) < axis + irank)
    throw std::invalid_argument("scatter: updates shape " + shape_str(us) + " too small for indices " +
                                shape_str(indices.shape()));
  for (std::int64_t i = 0; i < irank; ++i)
    if (us[static_cast<std::size_t>(axis + i)] != indices.shape()[static_cast<std::size_t>(i)])
      throw std::invalid_argument("scatter: updates shape " + shape_str(us) + " does not match indices shape " +
                                  shape_str(indices.shape()) + " at axis " + std::to_string(axis));
  Shape shape(us.begin(), us.begin() + axis);
  shape.push_back(n);
  shape.insert(shape.end(), us.begin() + axis + irank, us.end());
  const auto resolved = resolve(idx, n, mode, "scatter");
  Tensor out = zeros(shape, updates.dtype());
  const auto split = split_at(us, static_cast<std::size_t>(axis), static_cast<std::size_t>(irank), static_cast<std::size_t>(n));
  {
    NoGradGuard guard;
    const Tensor packed = nograd(updates).contiguous();
    const auto* input = packed.impl()->storage->bytes.host_data();
    auto* output = out.impl()->storage->bytes.host_data();
    const auto status = datamunge_nn_scatter_blocks(
        input + static_cast<std::size_t>(packed.offset()) * dtype_size(updates.dtype()), output,
        split.outer, split.extent, split.inner, resolved.data(), resolved.size(), static_cast<int>(updates.dtype()));
    if (status != DATAMUNGE_OK)
      base::check(status);
  }
  record("ScatterAdd", {updates}, {out}, [indices, axis, mode](const Grads& g, const Grads&) {
    return Grads{gather_axis(g[0], indices, axis, mode)};
  });
  return out;
}

/// Row-major flat positions (over the first k axes of `shape`) addressed by
/// the last axis of `indices`. Validates the range.
Tensor flatten_nd_indices(const Tensor& indices, const Shape& shape, const char* what) {
  if (indices.dim() < 1) throw std::invalid_argument(std::string(what) + ": indices need rank >= 1");
  const std::int64_t k = indices.shape().back();
  if (k > static_cast<std::int64_t>(shape.size()))
    throw std::invalid_argument(std::string(what) + ": index depth " + std::to_string(k) + " exceeds rank of " +
                                shape_str(shape));
  const auto idx = index_values(indices, what);
  Shape out_shape(indices.shape().begin(), indices.shape().end() - 1);
  Tensor flat = empty(out_shape, DType::Int64);
  const auto status = datamunge_nn_flatten_indices(
      idx.data_ptr<std::int64_t>(), shape.data(), static_cast<std::size_t>(flat.numel()),
      static_cast<std::size_t>(k), flat.data_ptr<std::int64_t>(), what);
  if (status != DATAMUNGE_OK)
    base::check(status);
  return flat;
}

}  // namespace

Tensor gather(const Tensor& x, const Tensor& indices, std::int64_t axis) {
  return gather_axis(x, indices, detail::normalize_axis(axis, x.dim(), "gather"), IndexMode::Strict);
}

Tensor gather_nd(const Tensor& x, const Tensor& indices) {
  const Tensor flat = flatten_nd_indices(indices, x.shape(), "gather_nd");
  const std::int64_t k = indices.shape().back();
  Shape              lead(x.shape().begin(), x.shape().begin() + k);
  Shape              flat_shape{shape_numel(lead)};
  flat_shape.insert(flat_shape.end(), x.shape().begin() + k, x.shape().end());
  return gather_axis(reshape(x, flat_shape), flat, 0, IndexMode::Strict);
}

Tensor scatter_nd(const Tensor& indices, const Tensor& updates, const Shape& shape) {
  const std::int64_t k = indices.shape().empty() ? 0 : indices.shape().back();
  const Tensor       flat = flatten_nd_indices(indices, shape, "scatter_nd");
  Shape              lead(shape.begin(), shape.begin() + k);
  Tensor             summed = scatter_add_axis(updates, flat, 0, shape_numel(lead), IndexMode::Strict);
  return reshape(summed, shape);
}

Tensor scatter_nd_add(const Tensor& x, const Tensor& indices, const Tensor& updates) {
  return add(x, scatter_nd(indices, cast(updates, x.dtype()), x.shape()));
}

Tensor index_add(const Tensor& x, std::int64_t axis_in, const Tensor& index, const Tensor& src) {
  const std::int64_t axis = detail::normalize_axis(axis_in, x.dim(), "index_add");
  if (index.dim() != 1) throw std::invalid_argument("index_add: index must be 1-D");
  return add(x, scatter_add_axis(cast(src, x.dtype()), index, axis, x.shape()[static_cast<std::size_t>(axis)],
                                 IndexMode::Strict));
}

Tensor unsorted_segment_sum(const Tensor& data, const Tensor& segment_ids, std::int64_t num_segments) {
  const Shape& ds = data.shape();
  const Shape& is = segment_ids.shape();
  if (is.size() > ds.size() || !std::equal(is.begin(), is.end(), ds.begin()))
    throw std::invalid_argument("unsorted_segment_sum: segment_ids shape " + shape_str(is) +
                                " must be a prefix of data shape " + shape_str(ds));
  return scatter_add_axis(data, segment_ids, 0, num_segments, IndexMode::Drop);
}

Tensor unsorted_segment_mean(const Tensor& data, const Tensor& segment_ids, std::int64_t num_segments) {
  Tensor dataf  = cast(data, to_floating(data.dtype()));
  Tensor sums   = unsorted_segment_sum(dataf, segment_ids, num_segments);
  Tensor counts = unsorted_segment_sum(ones(segment_ids.shape(), dataf.dtype()), segment_ids, num_segments);
  Shape  cshape{num_segments};
  for (std::size_t i = 1; i < sums.shape().size(); ++i) cshape.push_back(1);
  return div(sums, reshape(maximum(counts, ones({}, dataf.dtype())), cshape));
}

Tensor one_hot(const Tensor& indices, std::int64_t depth, double on, double off, DType dtype) {
  const auto idx   = index_values(indices, "one_hot");
  Shape      shape = indices.shape();
  shape.push_back(depth);
  Tensor out = full(shape, off, dtype);
  const auto status = datamunge_nn_write_one_hot(
      idx.data_ptr<std::int64_t>(), static_cast<std::size_t>(idx.numel()), static_cast<std::size_t>(depth),
      on, static_cast<int>(dtype), out.impl()->storage->bytes.host_data());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

namespace {

/// Stable ordering of each last-axis row.
Tensor sort_indices(const Tensor& x, bool descending, std::int64_t keep) {
  if (x.dim() < 1) throw std::invalid_argument("sort: need rank >= 1");
  const std::int64_t n    = x.shape().back();
  const std::int64_t rows = n ? x.numel() / n : 0;
  Shape              shape = x.shape();
  shape.back()             = keep;
  Tensor out = empty(shape, DType::Int64);
  NoGradGuard  guard;
  const Tensor xc = nograd(x).contiguous();
  const auto* input = xc.impl()->storage->bytes.host_data();
  const auto status = datamunge_nn_sort_indices(
      input + static_cast<std::size_t>(xc.offset()) * dtype_size(x.dtype()),
      static_cast<std::size_t>(rows), static_cast<std::size_t>(n), static_cast<std::size_t>(keep),
      static_cast<int>(x.dtype()), descending, out.data_ptr<std::int64_t>());
  if (status != DATAMUNGE_OK)
    base::check(status);
  return out;
}

}  // namespace

std::pair<Tensor, Tensor> top_k(const Tensor& x, std::int64_t k) {
  if (x.dim() < 1) throw std::invalid_argument("top_k: need rank >= 1");
  const std::int64_t n = x.shape().back();
  if (k < 0 || k > n) throw std::invalid_argument("top_k: k = " + std::to_string(k) + " for a last axis of " + std::to_string(n));
  Tensor indices = sort_indices(x, true, k);
  // Values via a differentiable gather on the flattened tensor.
  const std::int64_t rows = n ? x.numel() / n : 0;
  Tensor flat = empty({rows * k}, DType::Int64);
  const auto status = datamunge_nn_rebase_indices(
      indices.data_ptr<std::int64_t>(), static_cast<std::size_t>(rows), static_cast<std::size_t>(n),
      static_cast<std::size_t>(k), flat.data_ptr<std::int64_t>());
  if (status != DATAMUNGE_OK)
    base::check(status);
  Tensor values = reshape(gather(reshape(x, {-1}), flat), indices.shape());
  return {values, indices};
}

Tensor argsort(const Tensor& x, bool descending) { return sort_indices(x, descending, x.dim() ? x.shape().back() : 0); }

}  // namespace datamunge::nn
