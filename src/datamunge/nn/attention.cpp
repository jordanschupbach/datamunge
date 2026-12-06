// Attention building blocks: masks, scaled dot-product attention (plain and
// fused), multi-head attention with a KV cache, additive attention and
// positional encodings.

#include "datamunge/nn/attention.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <type_traits>

#include <datamunge/base/bridge.hpp>

#include "datamunge/nn/layers.hpp"
#include "attention_impl.h"
#include "detail.hpp"
#include "gemm.hpp"

namespace datamunge::nn {

using detail::as_dtype;
using detail::dispatch_float;
using detail::nograd;

namespace {

using I64   = std::int64_t;
using Grads = std::vector<Tensor>;

/// @brief Borrow the shape for synchronous native validation.
datamunge_nn_ShapeSpan attention_shape(const Tensor& tensor) {
  const Shape& shape = tensor.shape();
  return {shape.data(), shape.size()};
}

Shape lead_shape(const Tensor& t) { return Shape(t.shape().begin(), t.shape().end() - 2); }

/// Bool keep mask of `mask` (bool, or integer read as nonzero), undefined for float masks.
Tensor keep_part(const Tensor& mask) {
  if (!mask.defined() || is_floating(mask.dtype())) return Tensor();
  return mask.dtype() == DType::Bool ? mask : not_equal(mask, 0.0);
}

/// @brief Implement the pair swap using recorded Tensor views and negation.
Tensor rotate_pairs(const Tensor& x, bool half_split);

/// @brief Tensor operands and results used by the native recorded attention formulas.
struct AttentionWorkspace {
  std::array<Tensor, DATAMUNGE_NN_ATTN_SLOTS> slots{}; ///< Operand, temporary and result handles.
  Generator*                     generator{}; ///< Optional caller-owned dropout stream.

  DType mask_dtype{DType::Float32}; ///< Numeric dtype for an additive-mask selection.

  /// @brief Evaluate a native primitive through the device-aware Tensor API.
  Tensor evaluate(
      datamunge_nn_AttentionOp   op,
      datamunge_nn_AttentionSlot lhs,
      datamunge_nn_AttentionSlot rhs,
      double                     number) const {
    const auto& a = slots[lhs];
    const auto& b = slots[rhs];
    switch (op) {
      case DATAMUNGE_NN_ATTN_CAUSAL_MASK:
        return causal_keep_mask(a.size(-2), b.size(-2));
      case DATAMUNGE_NN_ATTN_AND:
        return logical_and(a, b);
      case DATAMUNGE_NN_ATTN_ADD:
        return add(a, b);
      case DATAMUNGE_NN_ATTN_SUB:
        return sub(a, b);
      case DATAMUNGE_NN_ATTN_MUL:
        return mul(a, b);
      case DATAMUNGE_NN_ATTN_SCALE:
        return mul(a, number);
      case DATAMUNGE_NN_ATTN_MATMUL:
        return matmul(a, b);
      case DATAMUNGE_NN_ATTN_MATMUL_TN:
        return matmul(a, b, true, false);
      case DATAMUNGE_NN_ATTN_MATMUL_NT:
        return matmul(a, b, false, true);
      case DATAMUNGE_NN_ATTN_EXCLUDE:
        return where(b, a, number);
      case DATAMUNGE_NN_ATTN_SOFTMAX:
        return softmax(a, -1);
      case DATAMUNGE_NN_ATTN_ANY:
        return any(a, {-1}, true);
      case DATAMUNGE_NN_ATTN_KEEP_ROWS:
        return mul(a, cast(b, a.dtype()));
      case DATAMUNGE_NN_ATTN_SUM_LAST:
        return sum(a, {-1}, true);
      case DATAMUNGE_NN_ATTN_SUM_TO:
        return sum_to(a, b.shape());
      case DATAMUNGE_NN_ATTN_DROPOUT:
        return dropout(a, number, true, generator ? *generator : default_generator());
      case DATAMUNGE_NN_ATTN_FLOATING:
        return cast(a, to_floating(b.dtype()));
      case DATAMUNGE_NN_ATTN_AS_FLOATING:
        return as_dtype(a, to_floating(b.dtype()));
      case DATAMUNGE_NN_ATTN_DOUBLE:
        return cast(a, DType::Float64);
      case DATAMUNGE_NN_ATTN_EXPAND_LAST:
        return expand_dims(a, -1);
      case DATAMUNGE_NN_ATTN_EXPAND_HEAD:
        return expand_dims(a, 1);
      case DATAMUNGE_NN_ATTN_COS:
        return cos(a);
      case DATAMUNGE_NN_ATTN_SIN:
        return sin(a);
      case DATAMUNGE_NN_ATTN_ROTATE_HALF:
        return rotate_pairs(a, true);
      case DATAMUNGE_NN_ATTN_ROTATE_PAIR:
        return rotate_pairs(a, false);
      case DATAMUNGE_NN_ATTN_KEEP_INPUT:
        return keep_part(a);
      case DATAMUNGE_NN_ATTN_ADDITIVE_SELECT:
        return where(a, zeros({}, mask_dtype), full({}, number, mask_dtype));
    }
    throw std::logic_error("attention: unexpected Tensor primitive");
  }

  /// @brief Evaluate and assign a primitive without throwing through C.
  static datamunge_status apply(
      void*                      user,
      datamunge_nn_AttentionOp   op,
      datamunge_nn_AttentionSlot dest,
      datamunge_nn_AttentionSlot lhs,
      datamunge_nn_AttentionSlot rhs,
      double                     number) {
    return base::guard([&] {
      auto& work       = *static_cast<AttentionWorkspace*>(user);
      work.slots[dest] = work.evaluate(op, lhs, rhs, number);
    });
  }

  /// @brief Read the only scalar predicate required by the recorded formula.
  static datamunge_status all_rows(void* user, datamunge_nn_AttentionSlot source, bool* result) {
    return base::guard(
        [&] { *result = all(static_cast<AttentionWorkspace*>(user)->slots[source]).item<bool>(); });
  }

  /// @brief Borrow the workspace for a synchronous native formula.
  datamunge_nn_AttentionBackend backend() { return {this, apply, all_rows}; }
};

/// @brief Require the optional mask to broadcast exactly to the full score shape.
void check_mask_shape(const Tensor& mask, const Shape& full, const char* what) {
  if (mask.defined())
    base::check(
        datamunge_nn_attention_mask_shape(attention_shape(mask), {full.data(), full.size()}, what));
}

// ---- fused kernel ------------------------------------------------------------------------------

/// @brief Keep the native mask offsets alive while a packed CPU problem executes.
struct FusedOperands {
  datamunge_nn_AttentionProblem problem{};    ///< Dense operands and borrowed strided readers.
  std::vector<I64>              bias_offsets; ///< Batch offsets for additive bias.
  std::vector<I64>              keep_offsets; ///< Batch offsets for a Boolean keep mask.
};

/// @brief Broadcast mask strides and ask C to flatten the leading-axis offsets.
template<typename T>
datamunge_nn_AttentionRead mask_reader(
    const Tensor&     mask,
    const Shape&      lead,
    I64               queries,
    I64               keys,
    I64               batches,
    std::vector<I64>& offsets) {
  if (!mask.defined())
    return {};
  Shape full = lead;
  full.push_back(queries);
  full.push_back(keys);
  const Shape strides = detail::broadcast_strides(mask, full);
  offsets.resize(static_cast<std::size_t>(batches));
  base::check(datamunge_nn_attention_batch_offsets(
      {lead.data(), lead.size()}, strides.data(), mask.offset(), offsets.data()));
  return {detail::raw_data<T>(mask), offsets.data(), strides[full.size() - 2], strides.back()};
}

/// @brief Borrow packed Tensor storage and prepare the native broadcast readers.
template<typename T>
FusedOperands make_problem(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& bias,
    const Tensor& keep,
    bool          causal,
    double        scale) {
  FusedOperands operands;
  auto&         problem = operands.problem;
  const Shape   lead    = lead_shape(q);
  problem.batches       = shape_numel(lead);
  problem.queries       = q.size(-2);
  problem.keys          = k.size(-2);
  problem.key_width     = q.size(-1);
  problem.value_width   = v.size(-1);
  problem.dtype         = std::is_same_v<T, float> ? DATAMUNGE_NN_FLOAT32 : DATAMUNGE_NN_FLOAT64;
  problem.scale         = scale;
  problem.causal        = causal;
  problem.query         = q.data_ptr<T>();
  problem.key           = k.data_ptr<T>();
  problem.value         = v.data_ptr<T>();
  problem.bias          = mask_reader<T>(
      bias, lead, problem.queries, problem.keys, problem.batches, operands.bias_offsets);
  problem.keep = mask_reader<bool>(
      keep, lead, problem.queries, problem.keys, problem.batches, operands.keep_offsets);
  return operands;
}

/// Gradients of the attention output with recorded ops (create_graph, or a bias that needs a gradient).
Grads composite_backward(
    const Tensor& Q,
    const Tensor& K,
    const Tensor& V,
    const Tensor& bias,
    const Tensor& keep,
    bool          causal,
    double        scale,
    const Tensor& dO,
    bool          need_q,
    bool          need_k,
    bool          need_v,
    bool          need_b) {
  AttentionWorkspace work{{Q, K, V, bias, keep, dO}};
  const auto         backend = work.backend();
  base::check(datamunge_nn_attention_backward_formula(
      &backend, bias.defined(), keep.defined(), causal, scale, need_q, need_k, need_v, need_b));
  return Grads{
      std::move(work.slots[DATAMUNGE_NN_ATTN_DQ]),
      std::move(work.slots[DATAMUNGE_NN_ATTN_DK]),
      std::move(work.slots[DATAMUNGE_NN_ATTN_DV]),
      std::move(work.slots[DATAMUNGE_NN_ATTN_DB])};
}

/// The fused primitive on q, k, v with equal leading axes; bias float (or undefined), keep bool (or undefined).
Tensor fused_attention(const Tensor& q_in, const Tensor& k_in, const Tensor& v_in, const Tensor& bias,
                       const Tensor& keep, bool causal, double scale) {
  const Tensor q = q_in.contiguous(), k = k_in.contiguous(), v = v_in.contiguous();
  Shape        out_shape = q.shape();
  out_shape.back()       = v.size(-1);
  Tensor out             = empty(out_shape, q.dtype());
  Shape  lse_shape       = lead_shape(q);
  lse_shape.push_back(q.size(-2));
  Tensor lse = empty(lse_shape, q.dtype());
  {
    NoGradGuard  guard;
    const Tensor qk = nograd(q), kk = nograd(k), vk = nograd(v), bk = nograd(bias);
    dispatch_float(q.dtype(), "scaled_dot_product_attention", [&](auto tag) {
      using T = typename decltype(tag)::type;
      const auto packed = make_problem<T>(qk, kk, vk, bk, keep, causal, scale);
      base::check(datamunge_nn_attention_forward_work(
          &packed.problem, out.data_ptr<T>(), lse.data_ptr<T>(), detail::gemm_workspace()));
    });
  }
  const SavedTensor sq(q), sk(k), sv(v), sb(bias);
  const bool need_q = q.requires_grad(), need_k = k.requires_grad(), need_v = v.requires_grad();
  const bool need_b = bias.defined() && bias.requires_grad();
  record(
      "FusedAttention", {q, k, v, bias}, {out},
      [sq, sk, sv, sb, keep, lse, causal, scale, need_q, need_k, need_v, need_b](const Grads& g, const Grads& outs) {
        const Tensor &Q = sq.get(), &K = sk.get(), &V = sv.get(), &B = sb.get();
        if (is_grad_enabled() || need_b)
          return composite_backward(Q, K, V, B, keep, causal, scale, g[0], need_q, need_k, need_v, need_b);
        Tensor       dq = empty(Q.shape(), Q.dtype()), dk = empty(K.shape(), K.dtype()), dv = empty(V.shape(), V.dtype());
        const Tensor go = g[0].contiguous(), o = outs[0].contiguous();
        dispatch_float(Q.dtype(), "scaled_dot_product_attention backward", [&](auto tag) {
          using T = typename decltype(tag)::type;
          const auto packed = make_problem<T>(Q, K, V, B, keep, causal, scale);
          base::check(datamunge_nn_attention_backward_work(
              &packed.problem,
              o.data_ptr<T>(),
              lse.data_ptr<T>(),
              go.data_ptr<T>(),
              dq.data_ptr<T>(),
              dk.data_ptr<T>(),
              dv.data_ptr<T>(),
              detail::gemm_workspace()));
        });
        return Grads{need_q ? dq : Tensor(), need_k ? dk : Tensor(), need_v ? dv : Tensor(), Tensor()};
      },
      true);
  return out;
}

}  // namespace

// ---- masks ------------------------------------------------------------------------------------------

Tensor causal_keep_mask(I64 Tq, I64 Tk) {
  if (Tq < 0)
    base::check(datamunge_nn_attention_mask_extent(Tq, true, &Tq));
  if (Tk < 0)
    base::check(datamunge_nn_attention_mask_extent(Tk, false, &Tk));
  Tensor output = empty({Tq, Tk}, DType::Bool);
  base::check(datamunge_nn_causal_keep_mask(Tq, Tk, output.data_ptr<bool>()));
  return output;
}
Tensor causal_keep_mask(I64 T) {
  return causal_keep_mask(T, T);
}

Tensor causal_mask(I64 Tq, I64 Tk, DType dtype, double value) {
  return additive_mask(causal_keep_mask(Tq, Tk), dtype, value);
}
Tensor causal_mask(I64 T, DType dtype, double value) {
  return causal_mask(T, T, dtype, value);
}

Tensor padding_keep_mask(const Tensor& lengths, I64 T) {
  if (lengths.dim() != 1)
    throw std::invalid_argument("padding_keep_mask: lengths must be [N]");
  if (T < 0 || lengths.device().backend != compute::Backend::CPU) {
    const Tensor pos = reshape(arange(0, static_cast<double>(T), 1, DType::Int64), {1, T});
    const Tensor len = reshape(cast(lengths, DType::Int64), {-1, 1});
    return reshape(less(pos, len), {lengths.size(0), 1, 1, T});
  }
  const Tensor len    = cast(lengths, DType::Int64);
  Tensor       output = empty({len.size(0), 1, 1, T}, DType::Bool);
  base::check(datamunge_nn_padding_keep_mask(
      len.size(0), T, len.data_ptr<I64>(), len.strides().front(), output.data_ptr<bool>()));
  return output;
}

Tensor causal_padding_keep_mask(const Tensor& lengths, I64 T) {
  if (T <= 0 || !lengths.defined() || lengths.dim() != 1 || lengths.size(0) == 0 ||
      !is_integral(lengths.dtype()) || lengths.device().backend != compute::Backend::CPU)
    throw std::invalid_argument(
        "causal_padding_keep_mask: expected a nonempty CPU integer vector and positive T");
  const Tensor len = cast(lengths, DType::Int64);
  const I64    n = len.size(0), stride = len.strides().front();
  const I64*   data = len.data_ptr<I64>();
  base::check(datamunge_nn_causal_padding_lengths(n, T, data, stride));
  Tensor output = empty({n, 1, T, T}, DType::Bool);
  base::check(datamunge_nn_causal_padding_keep_mask(n, T, data, stride, output.data_ptr<bool>()));
  return output;
}

Tensor padding_keep_mask_from_ids(const Tensor& ids, I64 pad_id) {
  Shape  shape(4);
  double compare = 0;
  base::check(datamunge_nn_token_mask_plan(attention_shape(ids), pad_id, shape.data(), &compare));
  return reshape(not_equal(ids, compare), shape);
}

Tensor additive_mask(const Tensor& keep, DType dtype, double value) {
  AttentionWorkspace work;
  work.slots[DATAMUNGE_NN_ATTN_KEEP] = keep;
  work.mask_dtype                    = dtype;
  const auto backend                 = work.backend();
  base::check(datamunge_nn_additive_mask_formula(&backend, value));
  return std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
}

// ---- scaled dot-product attention -----------------------------------------------------------------

namespace {

struct Prepared {
  Tensor q, k, v, bias, keep;
  DType  dt;
  double scale;
};

Prepared prepare(const Tensor& q, const Tensor& k, const Tensor& v, const AttentionOptions& o) {
  Prepared p;
  base::check(datamunge_nn_attention_parameters(
      attention_shape(q), attention_shape(k), attention_shape(v), o.scale, &p.scale));
  p.dt = promote_types(promote_types(q.dtype(), k.dtype()), v.dtype());
  if (!is_floating(p.dt)) p.dt = DType::Float32;
  p.q     = as_dtype(q, p.dt);
  p.k     = as_dtype(k, p.dt);
  p.v     = as_dtype(v, p.dt);
  Shape full = broadcast_shapes(broadcast_shapes(lead_shape(q), lead_shape(k)), lead_shape(v));
  full.push_back(q.size(-2));
  full.push_back(k.size(-2));
  check_mask_shape(o.mask, full, "scaled_dot_product_attention");
  if (o.mask.defined()) {
    if (is_floating(o.mask.dtype()))
      p.bias = as_dtype(o.mask, p.dt);
    else
      p.keep = keep_part(o.mask);
  }
  return p;
}

/// @brief Ask the native dispatcher to select an attention implementation.
bool fuse(const Prepared& p, const AttentionOptions& o) {
  static_assert(static_cast<int>(AttentionImpl::Auto) == DATAMUNGE_NN_ATTENTION_AUTO);
  static_assert(static_cast<int>(AttentionImpl::Plain) == DATAMUNGE_NN_ATTENTION_PLAIN);
  static_assert(static_cast<int>(AttentionImpl::Fused) == DATAMUNGE_NN_ATTENTION_FUSED);
  const bool bias_grad = p.bias.defined() && p.bias.requires_grad() && is_grad_enabled();
  bool       selected  = false;
  base::check(datamunge_nn_attention_use_fused(
      static_cast<int>(o.impl),
      p.q.size(-2),
      p.k.size(-2),
      o.need_weights,
      o.dropout,
      bias_grad,
      &selected));
  return selected;
}

}  // namespace

bool attention_would_fuse(const Shape& q_shape, const Shape& k_shape, const AttentionOptions& o) {
  if (o.impl != AttentionImpl::Auto) return o.impl == AttentionImpl::Fused;
  if (o.need_weights || o.dropout > 0 || q_shape.size() < 2 || k_shape.size() < 2) return false;
  if (o.mask.defined() && is_floating(o.mask.dtype()) && o.mask.requires_grad() && is_grad_enabled()) return false;
  return datamunge_nn_attention_auto_fuse(
      q_shape[q_shape.size() - 2], k_shape[k_shape.size() - 2], o.need_weights, o.dropout, false);
}

Attended scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v, const AttentionOptions& o) {
  base::check(datamunge_nn_attention_dropout(o.dropout));
  const Prepared p = prepare(q, k, v, o);
  Attended       a;
  if (fuse(p, o)) {
    // Broadcast the leading axes (copies only when they differ) so the kernel sees equal batches.
    Shape lead = broadcast_shapes(broadcast_shapes(lead_shape(p.q), lead_shape(p.k)), lead_shape(p.v));
    auto  full = [&](const Tensor& t) {
      Shape s = lead;
      s.push_back(t.size(-2));
      s.push_back(t.size(-1));
      return t.shape() == s ? t : broadcast_to(t, s);
    };
    a.output = fused_attention(full(p.q), full(p.k), full(p.v), p.bias, p.keep, o.causal, p.scale);
    return a;
  }
  AttentionWorkspace work{{p.q, p.k, p.v, p.bias, p.keep}, o.generator};
  const auto         backend = work.backend();
  base::check(datamunge_nn_attention_plain_formula(
      &backend, p.bias.defined(), p.keep.defined(), o.causal, p.scale, o.dropout));
  a.output = std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
  if (o.need_weights)
    a.weights = std::move(work.slots[DATAMUNGE_NN_ATTN_WEIGHTS]);
  return a;
}

Attended scaled_dot_product_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& mask) {
  AttentionOptions o;
  o.mask         = mask;
  o.need_weights = true;
  o.impl         = AttentionImpl::Plain;
  return scaled_dot_product_attention(q, k, v, o);
}

// ---- KV cache ----------------------------------------------------------------------------------------

std::pair<Tensor, Tensor> KvCache::append(const Tensor& k_new, const Tensor& v_new) {
  const auto                         key_shape = attention_shape(k_new);
  const datamunge_nn_AttentionLayout key{key_shape, static_cast<int>(k_new.dtype())};
  const datamunge_nn_AttentionLayout value =
      key_shape.rank == 4
          ? datamunge_nn_AttentionLayout{attention_shape(v_new), static_cast<int>(v_new.dtype())}
          : datamunge_nn_AttentionLayout{};
  const auto layout = [](const Tensor& t) {
    return t.defined()
               ? datamunge_nn_AttentionLayout{attention_shape(t), static_cast<int>(t.dtype())}
               : datamunge_nn_AttentionLayout{};
  };
  const datamunge_nn_KvCacheState state{length_, buffered_, layout(k_buf_), layout(v_buf_)};
  datamunge_nn_KvCachePlan        plan{};
  base::check(datamunge_nn_kv_cache_plan(key, value, &state, is_grad_enabled(), &plan));

  Tensor kb, vb;
  switch (plan.action) {
    case DATAMUNGE_NN_KV_REPLACE:
      kb = k_new;
      vb = v_new;
      break;
    case DATAMUNGE_NN_KV_CONCAT:
      kb = concat({keys(), k_new}, 2);
      vb = concat({values(), v_new}, 2);
      break;
    case DATAMUNGE_NN_KV_GROW:
      kb = zeros({k_new.size(0), k_new.size(1), plan.capacity, k_new.size(3)}, k_new.dtype());
      vb = zeros({v_new.size(0), v_new.size(1), plan.capacity, v_new.size(3)}, v_new.dtype());
      if (length_ > 0) {
        slice_axis(kb, 2, 0, length_).copy_(keys());
        slice_axis(vb, 2, 0, length_).copy_(values());
      }
      break;
    case DATAMUNGE_NN_KV_WRITE:
      kb = k_buf_;
      vb = v_buf_;
      break;
  }
  const bool buffered = plan.action == DATAMUNGE_NN_KV_GROW || plan.action == DATAMUNGE_NN_KV_WRITE;
  if (buffered) {
    slice_axis(kb, 2, length_, plan.length).copy_(k_new);
    slice_axis(vb, 2, length_, plan.length).copy_(v_new);
  }
  std::pair<Tensor, Tensor> result;
  if (!buffered)
    result = {kb, vb};
  else if (plan.length)
    result = {slice_axis(kb, 2, 0, plan.length), slice_axis(vb, 2, 0, plan.length)};
  k_buf_    = std::move(kb);
  v_buf_    = std::move(vb);
  buffered_ = buffered;
  length_   = plan.length;
  return result;
}

Tensor KvCache::keys() const {
  if (length_ == 0) return Tensor();
  return buffered_ ? slice_axis(k_buf_, 2, 0, length_) : k_buf_;
}
Tensor KvCache::values() const {
  if (length_ == 0) return Tensor();
  return buffered_ ? slice_axis(v_buf_, 2, 0, length_) : v_buf_;
}

void KvCache::reset() {
  k_buf_    = Tensor();
  v_buf_    = Tensor();
  length_   = 0;
  buffered_ = false;
}

// ---- multi-head attention ----------------------------------------------------------------------------

Tensor split_heads(const Tensor& x, I64 heads) {
  Shape shape(4);
  base::check(datamunge_nn_split_heads_shape(attention_shape(x), heads, shape.data()));
  return transpose(reshape(x, shape), {0, 2, 1, 3});
}

Tensor merge_heads(const Tensor& x) {
  Shape shape(3);
  base::check(datamunge_nn_merge_heads_shape(attention_shape(x), shape.data()));
  return reshape(transpose(x, {0, 2, 1, 3}), shape);
}

namespace {

/// @brief Borrow input metadata and let C preserve the rank checks' short-circuit order.
datamunge_nn_ShapeSpan layer_shape(const Tensor& tensor) {
  return tensor.defined() ? attention_shape(tensor) : datamunge_nn_ShapeSpan{nullptr, SIZE_MAX};
}

/// @brief Tensor and parameter-store adapter for the native learned formulas.
struct AttentionLayerWorkspace : AttentionWorkspace {
  ParameterStore&         store;     ///< Parameter storage supplied by the caller.
  const std::string&      prefix;    ///< Layer name shared by the requested parameters.
  const MultiHeadOptions* options{}; ///< Optional projections, cache and dropout settings.

  /// @brief Borrow the store and name for the duration of one layer call.
  AttentionLayerWorkspace(ParameterStore& parameters, const std::string& name)
      : store(parameters), prefix(name) {}

  /// @brief Fetch a named parameter and retain caller-owned initializer state.
  Tensor parameter(const datamunge_nn_AttentionLayerStep& step) {
    const std::string name = prefix + step.suffix;
    const Shape       shape(step.shape.dims, step.shape.dims + step.shape.rank);
    switch (static_cast<datamunge_nn_AttentionLayerInit>(step.index)) {
      case DATAMUNGE_NN_ATTN_LAYER_PROJECTION:
        return store.get(name, shape, options->init);
      case DATAMUNGE_NN_ATTN_LAYER_ZEROS:
        return store.get(name, shape, init::zeros());
      case DATAMUNGE_NN_ATTN_LAYER_GLOROT:
        return store.get(name, shape, init::glorot_uniform());
      case DATAMUNGE_NN_ATTN_LAYER_NORMAL:
        return store.get(name, shape, init::normal(step.number));
    }
    throw std::logic_error("attention: unexpected parameter initializer");
  }

  /// @brief Execute a shape or storage operation selected by C.
  Tensor evaluate(const datamunge_nn_AttentionLayerStep& step) {
    const auto& a = slots[step.a];
    const auto& b = slots[step.b];
    switch (step.op) {
      case DATAMUNGE_NN_ATTN_LAYER_PARAMETER:
        return parameter(step);
      case DATAMUNGE_NN_ATTN_LAYER_RESHAPE:
        return reshape(a, Shape(step.shape.dims, step.shape.dims + step.shape.rank));
      case DATAMUNGE_NN_ATTN_LAYER_EXPAND:
        return expand_dims(a, step.index);
      case DATAMUNGE_NN_ATTN_LAYER_BIAS_ADD:
        return bias_add(a, b);
      case DATAMUNGE_NN_ATTN_LAYER_SPLIT:
        return split_heads(a, step.index);
      case DATAMUNGE_NN_ATTN_LAYER_MERGE:
        return merge_heads(a);
      case DATAMUNGE_NN_ATTN_LAYER_ROTATE:
        return apply_rotary(a, step.index, options->rotary_base, options->rotary_layout);
      case DATAMUNGE_NN_ATTN_LAYER_APPEND: {
        auto cached   = options->cache->append(a, b);
        slots[step.b] = std::move(cached.second);
        return std::move(cached.first);
      }
      case DATAMUNGE_NN_ATTN_LAYER_REPEAT:
        return repeat(a, step.index, 1);
      case DATAMUNGE_NN_ATTN_LAYER_ATTEND: {
        const AttentionOptions o{
            .mask         = options->mask,
            .causal       = options->causal,
            .dropout      = step.number,
            .generator    = options->generator,
            .need_weights = options->need_weights,
            .impl         = options->impl};
        auto out = scaled_dot_product_attention(
            slots[DATAMUNGE_NN_ATTN_Q], slots[DATAMUNGE_NN_ATTN_K], slots[DATAMUNGE_NN_ATTN_V], o);
        slots[DATAMUNGE_NN_ATTN_WEIGHTS] = std::move(out.weights);
        return std::move(out.output);
      }
      case DATAMUNGE_NN_ATTN_LAYER_TANH:
        return tanh(a);
      case DATAMUNGE_NN_ATTN_LAYER_MASK:
        return step.index ? as_dtype(a, b.dtype()) : keep_part(a);
      case DATAMUNGE_NN_ATTN_LAYER_BUCKETS:
        return relative_position_buckets(
            step.shape.dims[0],
            step.shape.dims[1],
            step.index != 0,
            step.shape.dims[2],
            step.shape.dims[3]);
      case DATAMUNGE_NN_ATTN_LAYER_GATHER:
        return gather(a, b, 0);
      case DATAMUNGE_NN_ATTN_LAYER_HEADS_FIRST:
        return transpose(a, {2, 0, 1});
    }
    throw std::logic_error("attention: unexpected layer primitive");
  }

  /// @brief Restore the derived workspace from the pointer shared with Tensor primitives.
  static AttentionLayerWorkspace& from_user(void* user) {
    return *static_cast<AttentionLayerWorkspace*>(static_cast<AttentionWorkspace*>(user));
  }

  /// @brief Execute a layer step without unwinding through the native formula.
  static datamunge_status apply_layer(void* user, const datamunge_nn_AttentionLayerStep* step) {
    return base::guard([&] {
      auto& work             = from_user(user);
      work.slots[step->dest] = work.evaluate(*step);
    });
  }

  /// @brief Borrow shape dimensions that remain live until the next slot update.
  static datamunge_nn_ShapeSpan result_shape(void* user, datamunge_nn_AttentionSlot slot) noexcept {
    return layer_shape(from_user(user).slots[slot]);
  }

  /// @brief Read the cache after the projection initializers have executed.
  static I64 cache_length(void* user) noexcept { return from_user(user).options->cache->length(); }

  /// @brief Borrow the Tensor math callbacks and layer storage operations.
  datamunge_nn_AttentionLayerBackend layer_backend() {
    return {AttentionWorkspace::backend(), apply_layer, result_shape, cache_length};
  }

  /// @brief Move the layer's final output and requested weights into the public result.
  Attended attended() {
    return {std::move(slots[DATAMUNGE_NN_ATTN_OUT]), std::move(slots[DATAMUNGE_NN_ATTN_WEIGHTS])};
  }
};

} // namespace

Attended multi_head_attention(ParameterStore& store, const std::string& name, const Tensor& x_q, const Tensor& x_kv,
                              I64 heads, const MultiHeadOptions& options) {
  return multi_head_attention(store, name, x_q, x_kv, x_kv, heads, options);
}

Attended multi_head_attention(ParameterStore& store, const std::string& name, const Tensor& x_q, const Tensor& x_k,
                              const Tensor& x_v, I64 heads, const MultiHeadOptions& o) {
  AttentionLayerWorkspace work(store, name);
  work.options                    = &o;
  work.slots[DATAMUNGE_NN_ATTN_Q] = x_q;
  work.slots[DATAMUNGE_NN_ATTN_K] = x_k;
  work.slots[DATAMUNGE_NN_ATTN_V] = x_v;
  const datamunge_nn_AttentionLayerOptions options{
      heads, o.kv_heads, o.dropout, o.bias, o.rotary, o.cache != nullptr, o.training};
  const auto backend = work.layer_backend();
  base::check(datamunge_nn_multi_head_formula(
      &backend, layer_shape(x_q), layer_shape(x_k), layer_shape(x_v), options));
  return work.attended();
}

Attended additive_attention(ParameterStore& store, const std::string& name, const Tensor& q, const Tensor& k,
                            const Tensor& v, I64 units, const Tensor& mask) {
  AttentionLayerWorkspace work(store, name);
  work.slots[DATAMUNGE_NN_ATTN_Q]    = q;
  work.slots[DATAMUNGE_NN_ATTN_K]    = k;
  work.slots[DATAMUNGE_NN_ATTN_V]    = v;
  work.slots[DATAMUNGE_NN_ATTN_KEEP] = mask;
  const auto backend                 = work.layer_backend();
  base::check(datamunge_nn_additive_attention_formula(
      &backend,
      layer_shape(q),
      layer_shape(k),
      layer_shape(v),
      units,
      mask.defined() ? static_cast<int>(mask.dtype()) : -1));
  return work.attended();
}

// ---- positional encodings -------------------------------------------------------------------------------

Tensor sinusoidal_encoding(I64 T, I64 d, double base, DType dtype, I64 offset) {
  base::check(datamunge_nn_sinusoidal_check(T, d, base, offset));
  Tensor table = empty({T, d}, DType::Float64);
  base::check(datamunge_nn_sinusoidal_encoding(T, d, base, offset, table.data_ptr<double>()));
  return cast(table, dtype);
}

Tensor learned_encoding(ParameterStore& store, const std::string& name, I64 max_len, I64 d, double stddev) {
  AttentionLayerWorkspace work(store, name);
  const auto              backend = work.layer_backend();
  base::check(datamunge_nn_learned_position_formula(&backend, max_len, d, stddev));
  return std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
}

namespace {

/// @brief Map the C++ layout to the native frequency and table pairing convention.
datamunge_nn_RotaryLayout rotary_layout(RotaryLayout layout) {
  return layout == RotaryLayout::Interleaved ? DATAMUNGE_NN_ROTARY_INTERLEAVED
                                            : DATAMUNGE_NN_ROTARY_HALF_SPLIT;
}

Tensor rotate_pairs(const Tensor& x, bool half_split) {
  const I64 d = x.size(-1);
  if (half_split) {
    const auto h = split(x, 2, -1);
    return concat({neg(h[1]), h[0]}, -1);
  }
  Shape pairs = x.shape();
  pairs.back() = d / 2;
  pairs.push_back(2);
  const auto parts = split(reshape(x, pairs), 2, -1);
  return reshape(concat({neg(parts[1]), parts[0]}, -1), x.shape());
}

}  // namespace

std::pair<Tensor, Tensor> rotary_tables(I64 T, I64 d, double base, DType dtype, I64 offset, RotaryLayout layout) {
  base::check(datamunge_nn_rotary_tables_check(T, d, base, offset));
  Tensor c = empty({T, d}, DType::Float64), s = empty({T, d}, DType::Float64);
  base::check(datamunge_nn_rotary_tables(
      T, d, base, offset, rotary_layout(layout), c.data_ptr<double>(), s.data_ptr<double>()));
  return {cast(c, dtype), cast(s, dtype)};
}

Tensor apply_rotary(const Tensor& x, I64 offset, double base, RotaryLayout layout) {
  base::check(datamunge_nn_apply_rotary_rank(static_cast<std::size_t>(x.dim())));
  auto tables = rotary_tables(x.size(-2), x.size(-1), base, to_floating(x.dtype()), offset, layout);
  AttentionWorkspace work{{x, std::move(tables.first), std::move(tables.second)}};
  const auto         backend = work.backend();
  base::check(
      datamunge_nn_apply_rotary_formula(&backend, layout == RotaryLayout::HalfSplit, false, false));
  return std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
}

Tensor apply_rotary(const Tensor& x, const Tensor& positions, double base, RotaryLayout layout) {
  base::check(datamunge_nn_apply_rotary_rank(static_cast<std::size_t>(x.dim())));
  const I64 d = x.size(-1);
  base::check(datamunge_nn_rotary_check(d, base));
  Tensor frequencies = empty({d}, DType::Float64);
  base::check(datamunge_nn_rotary_frequencies(
      d, base, rotary_layout(layout), frequencies.data_ptr<double>()));
  AttentionWorkspace work{{x, positions, std::move(frequencies)}};
  const auto         backend         = work.backend();
  const bool         broadcast_heads = positions.defined() && positions.dim() == 2 && x.dim() == 4;
  base::check(datamunge_nn_apply_rotary_formula(
      &backend, layout == RotaryLayout::HalfSplit, true, broadcast_heads));
  return std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
}

std::vector<double> alibi_slopes(I64 heads) {
  base::check(datamunge_nn_alibi_slopes_check(heads));
  std::vector<double> slopes(static_cast<std::size_t>(heads));
  base::check(datamunge_nn_alibi_slopes(heads, slopes.data()));
  return slopes;
}

Tensor alibi_bias(I64 heads, I64 T, bool causal, DType dtype) { return alibi_bias(heads, T, T, causal, dtype); }

Tensor alibi_bias(I64 heads, I64 Tq, I64 Tk, bool causal, DType dtype) {
  base::check(datamunge_nn_alibi_bias_check(heads, Tq, Tk));
  Tensor bias = empty({heads, Tq, Tk}, DType::Float64);
  base::check(datamunge_nn_alibi_bias(heads, Tq, Tk, causal, bias.data_ptr<double>()));
  return cast(bias, dtype);
}

Tensor relative_position_buckets(I64 Tq, I64 Tk, bool bidirectional, I64 num_buckets, I64 max_distance) {
  base::check(datamunge_nn_relative_position_check(Tq, Tk, bidirectional, num_buckets, max_distance));
  Tensor buckets = empty({Tq, Tk}, DType::Int64);
  base::check(datamunge_nn_relative_position_buckets(
      Tq, Tk, bidirectional, num_buckets, max_distance, buckets.data_ptr<I64>()));
  return buckets;
}

Tensor relative_position_bias(ParameterStore& store, const std::string& name, I64 heads, I64 Tq, I64 Tk,
                              bool bidirectional, I64 num_buckets, I64 max_distance) {
  AttentionLayerWorkspace work(store, name);
  const auto              backend = work.layer_backend();
  base::check(datamunge_nn_relative_bias_formula(
      &backend, Tq, Tk, num_buckets, heads, bidirectional, max_distance));
  return std::move(work.slots[DATAMUNGE_NN_ATTN_OUT]);
}

}  // namespace datamunge::nn
