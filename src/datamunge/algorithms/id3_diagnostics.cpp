/// @file id3_diagnostics.cpp
/// @brief Native ID3 diagnostics adapted to C++ DataFrames, queries, and plots.
#include <datamunge/algorithms/id3_diagnostics.h>

#include <array>
#include <datamunge/algorithms/id3_diagnostics.hpp>
#include <datamunge/plot/tree_diagram.hpp>
#include <limits>

#include "../plot/detail/builder.hpp"

namespace datamunge::algorithms {
namespace {
/// @brief Read finite numeric integer labels from a named response column.
/// @param frame Source frame, possibly empty.
/// @param name Numeric response column.
/// @return Owned integer class labels.
/// @throws std::invalid_argument Missing/wrong-type response or invalid cell.
std::vector<int> frame_labels(const dstruct::DataFrame& frame, const std::string& name) {
  using DF = dstruct::DataFrame;
  if (!frame.has_column(name) || frame.column_type(name) != DF::ColumnType::Numeric)
    throw std::invalid_argument("id3: numeric response required");
  std::vector<int> y;
  for (std::size_t i = 0; i < frame.nrows(); ++i) {
    if (frame.is_null(name, i))
      throw std::invalid_argument("id3: missing response");
    const double v = frame.double_at(name, i);
    if (!std::isfinite(v) || v != std::trunc(v) || v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max())
      throw std::invalid_argument("id3: response must fit int");
    y.push_back(static_cast<int>(v));
  }
  return y;
}
/// @brief Read one valid categorical cell, retaining its original storage type.
/// @param frame Source frame.
/// @param name Existing predictor name.
/// @param row Valid row index.
/// @return String or finite double variant; null is rejected.
/// @throws std::invalid_argument Null or nonfinite numeric value.
dstruct::DataFrame::cell_type
category(const dstruct::DataFrame& frame, const std::string& name, std::size_t row) {
  const auto v = frame.value(name, row);
  if (std::holds_alternative<dstruct::DataFrame::null_type>(v) ||
      (std::holds_alternative<double>(v) && !std::isfinite(std::get<double>(v))))
    throw std::invalid_argument("id3: complete finite categorical predictors required");
  return v;
}

/// @brief Borrow a typed native category from a checked DataFrame cell.
datamunge_algorithms_ID3Category category_view(const dstruct::DataFrame::cell_type& cell) {
  if (const auto* number = std::get_if<double>(&cell))
    return {true, *number, {}};
  return {false, 0, base::text(std::get<std::string>(cell))};
}

/// @brief Own the backing cells of a single input column and its borrowed native views.
class FrameColumn {
 public:
  FrameColumn(const dstruct::DataFrame& frame, const std::string& name) {
    cells.reserve(frame.nrows());
    values.reserve(frame.nrows());
    for (std::size_t i = 0; i < frame.nrows(); ++i)
      values.push_back(category_view(cells.emplace_back(category(frame, name, i))));
  }

  std::vector<dstruct::DataFrame::cell_type>    cells;
  std::vector<datamunge_algorithms_ID3Category> values;
};

/// @brief Borrow flat categorical storage from the existing tree-training matrix adapter.
datamunge_algorithms_ID3Samples samples(
    const dti_detail::Matrix<int>& matrix,
    const std::vector<int>&        labels) {
  return {matrix.layout, matrix.values.data(), labels.data(), labels.size()};
}

/// @brief Materialize the historical numeric DataFrame schema from owned native result records.
template<std::size_t N, class Read>
dstruct::DataFrame numeric_table(std::size_t rows, std::array<const char*, N> names, Read read) {
  std::array<std::vector<double>, N> columns;
  for (auto& column : columns)
    column.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) {
    const std::array<double, N> record = read(i);
    for (std::size_t j = 0; j < N; ++j)
      columns[j].push_back(record[j]);
  }
  dstruct::DataFrame frame;
  for (std::size_t j = 0; j < N; ++j)
    frame.add_column(names[j], std::move(columns[j]));
  return frame;
}
} // namespace

ID3Data id3_tennis() {
  const datamunge_text* names   = nullptr;
  const auto            fixture = datamunge_algorithms_id3_tennis(&names);
  ID3Data               data;
  const auto*           offsets = fixture.layout.offsets;
  for (std::size_t i = 0; i < fixture.layout.rows; ++i)
    data.features.emplace_back(fixture.values + offsets[i], fixture.values + offsets[i + 1]);
  data.labels.assign(fixture.labels, fixture.labels + fixture.label_count);
  for (std::size_t j = 0; j < offsets[1]; ++j)
    data.feature_names.emplace_back(names[j].data, names[j].size);
  return data;
}

dstruct::DataFrame id3_split_table(
    const std::vector<std::vector<int>>& x,
    const std::vector<int>&              y,
    const std::vector<std::string>&      names) {
  const dti_detail::Matrix<int>  matrix(x);
  datamunge_algorithms_ID3Split* rows = nullptr;
  std::size_t                    count{};
  base::check(
      datamunge_algorithms_id3_split_table(samples(matrix, y), names.size(), &rows, &count));
  const base::CBuffer<datamunge_algorithms_ID3Split> owner(rows);
  std::vector<double>                                feature, branches, entropy, conditional, gain;
  std::vector<std::string>                           labels;
  for (std::size_t i = 0; i < count; ++i) {
    feature.push_back(static_cast<double>(i));
    labels.push_back(names.empty() ? "f" + std::to_string(i) : names[i]);
    branches.push_back(static_cast<double>(rows[i].branches));
    entropy.push_back(rows[i].entropy);
    conditional.push_back(rows[i].conditional_entropy);
    gain.push_back(rows[i].gain);
  }
  dstruct::DataFrame out;
  out.add_column("feature", std::move(feature));
  out.add_column("name", std::move(labels));
  out.add_column("branches", std::move(branches));
  out.add_column("entropy", std::move(entropy));
  out.add_column("conditional_entropy", std::move(conditional));
  out.add_column("gain", std::move(gain));
  return out;
}

dstruct::DataFrame id3_branch_table(
    const std::vector<std::vector<int>>& x,
    const std::vector<int>&              y,
    std::size_t                          feature) {
  const dti_detail::Matrix<int>   matrix(x);
  datamunge_algorithms_ID3Branch* rows = nullptr;
  std::size_t                     count{};
  base::check(datamunge_algorithms_id3_branch_table(samples(matrix, y), feature, &rows, &count));
  const base::CBuffer<datamunge_algorithms_ID3Branch> owner(rows);
  return numeric_table(
      count,
      std::array{"value", "rows", "weight", "entropy", "weighted_entropy", "majority"},
      [&](std::size_t i) {
        const auto& r = rows[i];
        return std::array{
            static_cast<double>(r.value),
            static_cast<double>(r.rows),
            r.weight,
            r.entropy,
            r.weighted_entropy,
            static_cast<double>(r.majority)};
      });
}

dstruct::DataFrame id3_node_table(const DecisionTree& tree) {
  const dti_detail::TreeView native(tree);
  std::size_t*               depths = nullptr;
  base::check(datamunge_algorithms_id3_node_depths(&native.c, &depths));
  const base::CBuffer<std::size_t> owner(depths);
  return numeric_table(
      native.nodes.size(),
      std::array{"node", "depth", "leaf", "feature", "prediction", "branches"},
      [&](std::size_t i) {
        const auto& r = native.nodes[i];
        return std::array{
            static_cast<double>(i),
            static_cast<double>(depths[i]),
            static_cast<double>(r.leaf),
            r.leaf ? -1. : static_cast<double>(r.feature),
            static_cast<double>(r.prediction),
            static_cast<double>(r.child_count)};
      });
}

dstruct::DataFrame id3_trace(const DecisionTree& tree, const std::vector<int>& x) {
  const dti_detail::TreeView        native(tree);
  datamunge_algorithms_ID3TraceRow* rows = nullptr;
  std::size_t                       count{};
  base::check(datamunge_algorithms_id3_trace(&native.c, x.data(), x.size(), &rows, &count));
  const base::CBuffer<datamunge_algorithms_ID3TraceRow> owner(rows);
  return numeric_table(
      count,
      std::array{"node", "feature", "value", "prediction", "leaf", "unseen"},
      [&](std::size_t i) {
        const auto& r = rows[i];
        return std::array{
            static_cast<double>(r.node),
            r.leaf ? -1. : static_cast<double>(r.feature),
            static_cast<double>(r.value),
            static_cast<double>(r.prediction),
            static_cast<double>(r.leaf),
            static_cast<double>(r.unseen)};
      });
}

dstruct::DataFrame id3_evaluate(
    const DecisionTree&                  tree,
    const std::vector<std::vector<int>>& x,
    const std::vector<int>&              y) {
  const dti_detail::TreeView         native(tree);
  const dti_detail::Matrix<int>      matrix(x);
  datamunge_algorithms_ID3Evaluation result{};
  base::check(datamunge_algorithms_id3_evaluate(&native.c, samples(matrix, y), &result));
  return numeric_table(
      1,
      std::array{"rows", "correct", "accuracy", "fallbacks", "baseline_accuracy"},
      [&](std::size_t) {
        return std::array{
            static_cast<double>(result.rows),
            static_cast<double>(result.correct),
            result.accuracy,
            static_cast<double>(result.fallbacks),
            result.baseline_accuracy};
      });
}

graphics::RPlot plot_id3_tree(const DecisionTree& tree, const std::vector<std::string>& names) {
  const dti_detail::TreeView        native(tree);
  const graphics::detail::TextArray name_views(names);
  auto                              plot = graphics::RPlot::create();
  graphics::detail::Builder         builder(plot);
  base::check(datamunge_algorithms_plot_id3_tree(
      builder.c(), &native.c, name_views.data(), name_views.size()));
  return plot;
}

ID3FrameClassifier::ID3FrameClassifier(
    const dstruct::DataFrame&       frame,
    const std::vector<std::string>& predictors,
    const std::string&              response,
    std::size_t                     max_depth)
    : names_(predictors), response_(response) {
  if (frame.nrows() == 0 || predictors.empty() ||
      std::set<std::string>(predictors.begin(), predictors.end()).size() != predictors.size())
    throw std::invalid_argument("id3: nonempty training rows and distinct predictors required");
  const auto y = frame_labels(frame, response);
  levels_.resize(names_.size());
  std::vector<std::vector<int>> encoded(frame.nrows(), std::vector<int>(names_.size()));
  std::vector<int>              codes(frame.nrows());
  for (std::size_t j = 0; j < names_.size(); ++j) {
    const auto& name = names_[j];
    if (name == response || !frame.has_column(name))
      throw std::invalid_argument("id3: invalid predictor name");
    types_.push_back(frame.column_type(name));
    FrameColumn column(frame, name);
    base::check(datamunge_algorithms_id3_learn_levels(
        column.values.data(), column.values.size(), codes.data()));
    for (std::size_t i = 0; i < codes.size(); ++i) {
      levels_[j].emplace(std::move(column.cells[i]), codes[i]);
      encoded[i][j] = codes[i];
    }
  }
  tree_ = id3_train(encoded, y, max_depth);
}

std::vector<std::vector<int>> ID3FrameClassifier::encode(const dstruct::DataFrame& frame) const {
  for (std::size_t j = 0; j < names_.size(); ++j)
    if (!frame.has_column(names_[j]) || frame.column_type(names_[j]) != types_[j])
      throw std::invalid_argument("id3: predictor schema mismatch");
  std::vector<std::vector<int>> encoded(frame.nrows(), std::vector<int>(names_.size()));
  if (encoded.empty())
    return encoded;
  std::vector<int>                           codes(frame.nrows());
  std::vector<datamunge_algorithms_ID3Level> levels;
  for (std::size_t j = 0; j < names_.size(); ++j) {
    const FrameColumn column(frame, names_[j]);
    levels.clear();
    levels.reserve(levels_[j].size());
    for (const auto& [key, code] : levels_[j])
      levels.push_back({category_view(key), code});
    base::check(datamunge_algorithms_id3_encode_levels(
        levels.data(), levels.size(), column.values.data(), column.values.size(), codes.data()));
    for (std::size_t i = 0; i < codes.size(); ++i)
      encoded[i][j] = codes[i];
  }
  return encoded;
}
std::vector<int> ID3FrameClassifier::predict(const dstruct::DataFrame& f) const {
  const auto       x = encode(f);
  std::vector<int> out;
  out.reserve(x.size());
  const dti_detail::TreeView native(tree_);
  for (const auto& row : x) {
    int prediction;
    base::check(datamunge_algorithms_id3_predict(&native.c, row.data(), row.size(), &prediction));
    out.push_back(prediction);
  }
  return out;
}
std::vector<std::vector<std::string>> ID3FrameClassifier::level_names() const {
  std::vector<std::vector<std::string>> out(levels_.size());
  for (std::size_t j = 0; j < levels_.size(); ++j) {
    out[j].resize(levels_[j].size());
    for (const auto& [cell, code] : levels_[j])
      out[j][static_cast<std::size_t>(code)] =
          std::holds_alternative<std::string>(cell) ? std::get<std::string>(cell)
          : std::holds_alternative<double>(cell)
              ? graphics::tree_diagram_number(std::get<double>(cell))
              : std::string("NA");
  }
  return out;
}
graphics::Diagram ID3FrameClassifier::plot_tree(
    const dstruct::DataFrame&       f,
    const std::vector<std::string>& class_names,
    const std::string&              title) const {
  const auto                       labels = frame_labels(f, response_);
  std::vector<std::vector<double>> rows;
  for (const auto& row : encode(f))
    rows.emplace_back(row.begin(), row.end());
  return plot_decision_tree(
      tree_,
      {.feature_names = names_,
       .class_names   = class_names,
       .value_names   = level_names(),
       .rows          = std::move(rows),
       .labels        = labels,
       .title         = title});
}
dstruct::DataFrame ID3FrameClassifier::evaluate(const dstruct::DataFrame& f) const {
  return id3_evaluate(tree_, encode(f), frame_labels(f, response_));
}
} // namespace datamunge::algorithms
