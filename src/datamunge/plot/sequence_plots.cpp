/// @file sequence_plots.cpp
/// @brief C++ adapters for native token and attention diagnostics.
#include <datamunge/plot/sequence_plots.hpp>

#include <datamunge/plot/sequence_plots.h>

#include "detail/builder.hpp"
#include "detail/diagram.hpp"

#include <algorithm>
#include <memory>
#include <stdexcept>

namespace datamunge::graphics {
/// @brief Adapts borrowed token texts to native sequence descriptors.
namespace {

/// @brief Borrows the token views from a C++ text adapter.
datamunge_plot_TokenList tokens(const detail::TextArray& text) {
  return {text.data(), text.size()};
}

/// @brief Holds token views for one sequence comparison.
struct ExampleViews {
  detail::TextArray input; ///< Input tokens.
  detail::TextArray target; ///< Expected tokens.
  detail::TextArray predicted; ///< Predicted tokens.
};

} // namespace

std::vector<double> token_losses(const std::vector<std::vector<double>>& logits, const std::vector<int>& targets) {
  const auto scores = detail::rows(logits);
  std::vector<double> out(targets.size());
  base::check(datamunge_plot_token_losses(scores.data(), scores.size(), targets.data(), targets.size(), out.data()));
  return out;
}

Diagram plot_token_comparison(const std::vector<TokenSequences>& examples, const std::string& title) {
  std::vector<ExampleViews> views;
  std::vector<datamunge_plot_TokenSequences> native;
  views.reserve(examples.size());
  native.reserve(examples.size());
  for (const auto& e : examples) {
    const auto& view = views.emplace_back(ExampleViews{detail::TextArray(e.input), detail::TextArray(e.target),
                                                     detail::TextArray(e.predicted)});
    native.push_back({tokens(view.input), tokens(view.target), tokens(view.predicted), base::text(e.label)});
  }
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_plot_token_comparison(native.data(), native.size(), base::text(title), &diagram));
  return DiagramAccess::adopt(diagram);
}

double alignment_on_expected(const std::vector<std::vector<double>>& weights, const std::vector<int>& expected) {
  const auto rows = detail::rows(weights);
  double out;
  base::check(datamunge_plot_alignment_on_expected(rows.data(), rows.size(), expected.data(), expected.size(), &out));
  return out;
}

RLayout plot_alignment_and_loss(const std::vector<std::vector<double>>& weights, const std::vector<std::string>& input,
                                const std::vector<std::string>& target, const std::vector<double>& losses,
                                const std::vector<bool>& correct, const std::vector<int>& expected,
                                const std::string& title) {
  if (losses.size() != target.size() || correct.size() != target.size())
    throw std::invalid_argument("plot_alignment_and_loss: sizes must match the target and input tokens");
  const auto rows = detail::rows(weights);
  const detail::TextArray in(input), out(target);
  const auto flags = std::make_unique_for_overwrite<bool[]>(correct.size());
  std::copy(correct.begin(), correct.end(), flags.get());
  auto left = RPlot::create(), right = RPlot::create();
  detail::Builder alignment(left), loss(right);
  base::check(datamunge_plot_alignment_and_loss(alignment.c(), loss.c(), rows.data(), rows.size(), tokens(in), tokens(out),
      losses.data(), flags.get(), expected.data(), expected.size()));
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right);
  if (!title.empty()) layout.title(title);
  return layout;
}

} // namespace datamunge::graphics
