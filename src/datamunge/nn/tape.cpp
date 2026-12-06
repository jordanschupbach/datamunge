/// @file tape.cpp
/// @brief Tensor, writable tape records, and RPlot adapters for the native tape.

#include "datamunge/nn/tape.hpp"

#include <algorithm>
#include <map>
#include <memory>
#include <stdexcept>
#include <string_view>

#include "datamunge/base/bridge.hpp"
#include "datamunge/nn/autograd.hpp"

namespace datamunge::nn {

/// @brief Adapters for borrowing data at the native tape boundary.
namespace {

/// @brief Borrow a string's bytes without treating embedded NULs as terminators.
datamunge_text bytes(std::string_view value) {
  return {value.data(), value.size()};
}

/// @brief Copy a native string with its full length.
std::string string(datamunge_text value) {
  return value.size ? std::string(value.data, value.size) : std::string{};
}

/// @brief Retain the graph and any leaf whose dimensions the C reader is inspecting.
struct Graph {
  std::vector<std::shared_ptr<Node>>            roots; ///< Own the outputs and their ancestry.
  std::map<const TensorImpl*, std::string_view> names; ///< Named leaves by tensor identity.
  std::shared_ptr<TensorImpl>                   leaf;  ///< Leaf metadata borrowed by the reader.

  /// @brief Construct callbacks over the retained graph.
  datamunge_nn_TapeReader reader() {
    return {
        .user = this,
        .root = [](void* user, std::size_t index) -> void* {
          return static_cast<Graph*>(user)->roots[index].get();
        },
        .input_count =
            [](void*, const void* node) {
              return static_cast<const Node*>(node)->next_edges().size();
            },
        .input = [](void*, const void* node, std::size_t index) -> void* {
          return static_cast<const Node*>(node)->next_edges()[index].node.get();
        },
        .sequence = [](void*,
                       const void* node) { return static_cast<const Node*>(node)->sequence_nr(); },
        .info =
            [](void* user, const void* identity, datamunge_nn_TapeInfo* out) {
              return base::guard([&] {
                auto&       graph  = *static_cast<Graph*>(user);
                const auto* node   = static_cast<const Node*>(identity);
                *out               = {};
                const Shape* shape = nullptr;
                if (const auto* accumulator = dynamic_cast<const AccumulateGrad*>(node)) {
                  out->leaf  = true;
                  graph.leaf = accumulator->variable();
                  if (graph.leaf) {
                    const auto name = graph.names.find(graph.leaf.get());
                    if (name != graph.names.end()) {
                      out->named     = true;
                      out->leaf_name = bytes(name->second);
                    }
                    shape = &graph.leaf->shape;
                  }
                } else {
                  out->op = bytes(node->name());
                  if (!node->output_meta().empty())
                    shape = &node->output_meta()[0].shape;
                }
                if (shape) {
                  out->shape = shape->data();
                  out->rank  = shape->size();
                }
              });
            }};
  }
};

/// @brief Collect borrowed native records directly into the public C++ containers.
datamunge_nn_TapeWriter writer(Tape& tape) {
  return {
      .user = &tape,
      .begin =
          [](void* user, std::size_t count, std::size_t) {
            return base::guard([&] { static_cast<Tape*>(user)->nodes.reserve(count); });
          },
      .node =
          [](void* user, const datamunge_nn_TapeNode* node, datamunge_text suffix) {
            return base::guard([&] {
              auto& dest = static_cast<Tape*>(user)->nodes.emplace_back();
              dest.id    = node->id;
              dest.op    = string(node->op);
              if (node->label.size > dest.label.max_size() - suffix.size)
                throw std::length_error("tape: label is too long");
              dest.label.reserve(node->label.size + suffix.size);
              if (node->label.size)
                dest.label.append(node->label.data, node->label.size);
              dest.label.append(suffix.data, suffix.size);
              dest.sequence_nr = node->sequence_nr;
              dest.leaf        = node->leaf;
              dest.depth       = node->depth;
              if (node->rank)
                dest.shape.assign(node->shape, node->shape + node->rank);
              dest.inputs.reserve(node->input_count);
              for (std::size_t j = 0; j < node->input_count; ++j) {
                const auto index = node->inputs[j];
                dest.inputs.push_back(index == SIZE_MAX ? std::nullopt : std::optional{index});
              }
            });
          }};
}

/// @brief Borrow a tape's writable C++ records as native arrays for synchronous use.
struct NativeView {
  std::vector<datamunge_nn_TapeNode> nodes;  ///< Borrowed labels and shapes for each node.
  std::vector<std::size_t>           inputs; ///< Contiguous indices for all input arrays.

  /// @brief Keep the native input pointers stable while copying the C++ optional indices.
  /// @param tape Source records.
  /// @param checked Validate indices with vector::at for Markdown's exception contract.
  explicit NativeView(const Tape& tape, bool checked = false) {
    std::size_t count = 0;
    for (const auto& node : tape.nodes) {
      if (node.inputs.size() > inputs.max_size() - count)
        throw std::length_error("tape: too many inputs");
      count += node.inputs.size();
    }
    nodes.reserve(tape.nodes.size());
    inputs.reserve(count);
    for (const auto& node : tape.nodes) {
      const std::size_t offset = inputs.size();
      for (const auto& index : node.inputs) {
        if (checked && index && *index >= tape.nodes.size())
          (void)tape.nodes.at(*index);
        inputs.push_back(index.value_or(SIZE_MAX));
      }
      nodes.push_back(
          {.id          = node.id,
           .sequence_nr = node.sequence_nr,
           .leaf        = node.leaf,
           .op          = bytes(node.op),
           .label       = bytes(node.label),
           .shape       = node.shape.data(),
           .rank        = node.shape.size(),
           .inputs      = node.inputs.empty() ? nullptr : inputs.data() + offset,
           .input_count = node.inputs.size(),
           .depth       = node.depth});
    }
  }
};

/// @brief Render a tape using the selected native byte representation.
std::string format(const Tape& tape, datamunge_nn_TapeFormat kind) {
  const NativeView view(tape, kind == DATAMUNGE_NN_TAPE_MARKDOWN);
  datamunge_text   result{};
  base::check(datamunge_nn_tape_format(view.nodes.data(), view.nodes.size(), kind, &result));
  const base::CBuffer<char> owner(const_cast<char*>(result.data));
  return string(result);
}

} // namespace

Tape tape(
    const std::vector<Tensor>&                         outputs,
    const std::vector<std::pair<Tensor, std::string>>& names) {
  Graph graph;
  for (const auto& [tensor, name] : names)
    if (tensor.defined())
      graph.names[tensor.impl()] = name;
  graph.roots.reserve(outputs.size());
  for (const auto& output : outputs)
    if (output.defined())
      if (auto node = gradient_edge(output).node)
        graph.roots.push_back(std::move(node));
  const auto reader = graph.reader();
  Tape       result;
  const auto destination = writer(result);
  base::check(datamunge_nn_tape_write(&reader, graph.roots.size(), &destination));
  return result;
}

std::size_t Tape::op_count() const {
  return static_cast<std::size_t>(
      std::count_if(nodes.begin(), nodes.end(), [](const auto& n) { return !n.leaf; }));
}

std::size_t Tape::leaf_count() const {
  return nodes.size() - op_count();
}

std::string Tape::to_text() const {
  return format(*this, DATAMUNGE_NN_TAPE_TEXT);
}
std::string Tape::to_markdown() const {
  return format(*this, DATAMUNGE_NN_TAPE_MARKDOWN);
}
std::string Tape::to_dot() const {
  return format(*this, DATAMUNGE_NN_TAPE_DOT);
}

graphics::RPlot plot_tape(const Tape& t, const std::string& title) {
  const NativeView        view(t, true);
  datamunge_nn_TapeLayout layout{};
  const std::unique_ptr<datamunge_nn_TapeLayout, decltype(&datamunge_nn_TapeLayout_free)> owner(
      &layout, datamunge_nn_TapeLayout_free);
  base::check(datamunge_nn_tape_layout(view.nodes.data(), view.nodes.size(), &layout));
  const auto* px = layout.x;
  const auto* py = layout.y;

  auto                plot = graphics::RPlot::create();
  std::vector<double> x0, y0, x1, y1;
  for (const auto& n : t.nodes)
    for (const auto& in : n.inputs)
      if (in) {
        x0.push_back(px[n.id]);
        y0.push_back(py[n.id]);
        x1.push_back(px[*in]);
        y1.push_back(py[*in]);
      }
  if (!x0.empty())
    plot.segments(x0, y0, x1, y1, graphics::RGB{148, 163, 184}, 1.5);
  std::vector<double> ox, oy, lx, ly;
  for (const auto& n : t.nodes) {
    (n.leaf ? lx : ox).push_back(px[n.id]);
    (n.leaf ? ly : oy).push_back(py[n.id]);
  }
  if (!ox.empty())
    plot.points(ox, oy, "op", graphics::RGB{17, 24, 39}, 10.0);
  if (!lx.empty())
    plot.points(lx, ly, "leaf", graphics::RGB{37, 99, 235}, 10.0);
  for (const auto& n : t.nodes)
    plot.text(px[n.id], py[n.id] + 0.28, n.label, graphics::RGB{17, 24, 39}, 13.0);
  const double depth = static_cast<double>(layout.depth);
  plot.x_limits(0.0, static_cast<double>(layout.width))
      .y_limits(-depth - 0.5, 1.2)
      .hide_axes()
      .title(title);
  plot.size(std::min<std::size_t>(1100, 200 + 140 * layout.width), 160 + 110 * (layout.depth + 1));
  return plot;
}

} // namespace datamunge::nn
