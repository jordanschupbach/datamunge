/// @file winnow.cpp
/// @brief C++ ownership and DataFrame adapters for the native Winnow2 implementation.
#include <datamunge/algorithms/winnow.h>

#include <algorithm>
#include <datamunge/algorithms/winnow.hpp>
#include <datamunge/base/bridge.hpp>
#include <numeric>
#include <stdexcept>

namespace datamunge::algorithms {
namespace {

using Frame        = dstruct::DataFrame;
using Names        = std::vector<std::string>;
using Decoded      = datamunge_algorithms_WinnowDecoded;
using DecodedOwner = base::Handle<Decoded, datamunge_algorithms_WinnowDecoded_free>;
using NativeModel  = datamunge_algorithms_WinnowModel;

/// @brief Borrow the fitted weights in their original feature order.
datamunge_cvec_f64 weight_view(const WinnowModel& model) {
  return datamunge_cvec_f64_of(model.weights.data(), model.weights.size());
}

/// @brief Borrow numeric storage and validity, retaining Frame lookup semantics.
datamunge_dstruct_ColumnView numeric(const Frame& data, const std::string& name) {
  if (!data.has_column(name))
    throw std::invalid_argument("winnow: missing required column");
  const auto& col = data.get_column(name);
  return {0, col.size(), col.values().data(), nullptr, col.validity().data()};
}

/// @brief Borrow the bytes of a C++ name sequence for native matching.
std::vector<datamunge_text> name_views(const Names& names) {
  std::vector<datamunge_text> views;
  views.reserve(names.size());
  for (const auto& name : names)
    views.push_back(datamunge_text_n(name.data(), name.size()));
  return views;
}

/// @brief Resolve native feature indices while retaining the caller's display names.
std::vector<std::size_t> mapping(
    datamunge_algorithms_WinnowMapping mode,
    const Names&                       names,
    const Names&                       relevant,
    const std::string&                 response,
    double                             cutoff) {
  const auto               view    = name_views(names);
  const auto               targets = name_views(relevant);
  std::vector<std::size_t> ids(relevant.size());
  base::check(datamunge_algorithms_winnow_map_names(
      mode,
      view.data(),
      view.size(),
      targets.data(),
      targets.size(),
      datamunge_text_n(response.data(), response.size()),
      cutoff,
      ids.data()));
  return ids;
}

/// @brief Context for the decoder's on-demand column lookups.
struct FrameColumns {
  const Frame&       frame;
  const Names&       names;
  const std::string& response;
};

/// @brief Borrow one requested numeric column and carry lookup exceptions through C.
datamunge_status
read_column(void* context, std::size_t index, datamunge_dstruct_ColumnView* out) noexcept {
  return base::guard([&] {
    const auto& data = *static_cast<const FrameColumns*>(context);
    *out = numeric(data.frame, index == data.names.size() ? data.response : data.names[index]);
  });
}

/// @brief Validate fitted feature names and let C decode the Boolean data.
void decode(const Frame& frame, const Names& names, const std::string& response, Decoded& result) {
  mapping(DATAMUNGE_WINNOW_FIT_MAPPING, names, {}, response, 0);
  FrameColumns context{frame, names, response};
  base::check(datamunge_algorithms_winnow_decode(
      frame.nrows(), names.size(), read_column, &context, &result));
}

/// @brief Give one actual pass record C++ ownership.
datamunge_status observe_epoch(void* context, const datamunge_algorithms_WinnowEpoch* e) noexcept {
  return base::guard([&] {
    auto& history = *static_cast<std::vector<detail::WinnowEpoch>*>(context);
    history.push_back(
        {e->epoch,
         e->false_positives,
         e->false_negatives,
         e->cumulative_mistakes,
         e->accuracy,
         e->total_weight});
  });
}

/// @brief Train natively and copy the owned weights and counters into the C++ model.
WinnowModel train(
    datamunge_algorithms_WinnowData   data,
    double                            alpha,
    double                            threshold,
    std::size_t                       max_epochs,
    std::vector<detail::WinnowEpoch>* history) {
  NativeModel model{};
  base::check(datamunge_algorithms_winnow_train(
      data, alpha, threshold, max_epochs, history ? observe_epoch : nullptr, history, &model));
  const base::Handle<NativeModel, datamunge_algorithms_WinnowModel_free> owner(&model);
  WinnowModel                                                            result;
  if (model.dimension)
    result.weights.assign(model.weights, model.weights + model.dimension);
  result.threshold      = model.threshold;
  result.alpha          = model.alpha;
  result.epochs_run     = model.epochs_run;
  result.converged      = model.converged;
  result.total_mistakes = model.total_mistakes;
  return result;
}

} // namespace

namespace detail {

WinnowModel winnow_train_impl(
    const std::vector<std::vector<int>>& features,
    const std::vector<int>&              labels,
    double                               alpha,
    double                               threshold,
    std::size_t                          max_epochs,
    std::vector<WinnowEpoch>*            history) {
  if (history)
    history->clear();
  std::vector<datamunge_algorithms_WinnowRow> rows;
  rows.reserve(features.size());
  for (const auto& row : features)
    rows.push_back({row.data(), row.size()});
  const auto dimension = rows.empty() ? 0 : rows.front().size;
  return train(
      {rows.data(), rows.size(), dimension, {labels.data(), labels.size()}},
      alpha,
      threshold,
      max_epochs,
      history);
}

} // namespace detail

double winnow_score(const WinnowModel& model, const std::vector<int>& row) {
  double score{};
  base::check(datamunge_algorithms_winnow_score(
      weight_view(model), model.threshold, {row.data(), row.size()}, &score));
  return score;
}

int winnow_predict(const WinnowModel& model, const std::vector<int>& row) {
  bool prediction{};
  base::check(datamunge_algorithms_winnow_predict(
      weight_view(model), model.threshold, {row.data(), row.size()}, &prediction));
  return prediction;
}

Frame winnow_disjunction_data(
    const Frame&       data,
    const Names&       predictors,
    const Names&       relevant,
    double             cutoff,
    const std::string& response) {
  const auto ids =
      mapping(DATAMUNGE_WINNOW_DISJUNCTION_MAPPING, predictors, relevant, response, cutoff);
  std::vector<bool> selected(predictors.size());
  for (const auto id : ids)
    selected[id] = true;
  Frame               out;
  std::vector<double> y(data.nrows(), 0), values(data.nrows());
  for (std::size_t j = 0; j < predictors.size(); ++j) {
    const auto& name = predictors[j];
    base::check(datamunge_algorithms_winnow_disjunction_column(
        numeric(data, name), data.nrows(), cutoff, selected[j], values.data(), y.data()));
    out.add_column(name, values);
  }
  out.add_column(response, y);
  return out;
}

WinnowFit winnow_fit(
    const Frame&       data,
    const std::string& response,
    double             alpha,
    double             threshold,
    std::size_t        max_epochs) {
  WinnowFit result;
  result.predictors = data.columns();
  result.predictors.erase(
      std::remove(result.predictors.begin(), result.predictors.end(), response),
      result.predictors.end());
  Decoded decoded{};
  decode(data, result.predictors, response, decoded);
  const DecodedOwner               owner(&decoded);
  std::vector<detail::WinnowEpoch> records;
  result.model = train(decoded.data, alpha, threshold, max_epochs, &records);
  std::vector<double> epoch, mistakes, fp, fn, cumulative, accuracy, total;
  for (const auto& r : records) {
    epoch.push_back(r.epoch);
    mistakes.push_back(r.false_positives + r.false_negatives);
    fp.push_back(r.false_positives);
    fn.push_back(r.false_negatives);
    cumulative.push_back(r.cumulative_mistakes);
    accuracy.push_back(r.accuracy);
    total.push_back(r.total_weight);
  }
  result.history.add_column("epoch", epoch);
  result.history.add_column("mistakes", mistakes);
  result.history.add_column("false_positives", fp);
  result.history.add_column("false_negatives", fn);
  result.history.add_column("cumulative_mistakes", cumulative);
  result.history.add_column("accuracy", accuracy);
  result.history.add_column("total_weight", total);
  std::vector<double> index(result.predictors.size()), logs(result.model.weights.size());
  std::iota(index.begin(), index.end(), 0);
  datamunge_algorithms_winnow_weight_logs(weight_view(result.model), logs.data());
  result.weights.add_column("feature", result.predictors);
  result.weights.add_column("index", index);
  result.weights.add_column("weight", result.model.weights);
  result.weights.add_column("log2_weight", logs);
  return result;
}

Frame winnow_evaluate(const WinnowFit& fit, const Frame& data, const std::string& response) {
  Decoded decoded{};
  decode(data, fit.predictors, response, decoded);
  const DecodedOwner                    owner(&decoded);
  datamunge_algorithms_WinnowEvaluation scores{};
  base::check(datamunge_algorithms_winnow_evaluate(
      decoded.data, weight_view(fit.model), fit.model.threshold, &scores));
  Frame out;
  out.add_column("rows", std::vector<double>{double(decoded.data.count)});
  out.add_column("positives", std::vector<double>{scores.positives});
  out.add_column("predicted_positives", std::vector<double>{scores.predicted_positives});
  out.add_column("false_positives", std::vector<double>{scores.false_positives});
  out.add_column("false_negatives", std::vector<double>{scores.false_negatives});
  out.add_column("mistakes", std::vector<double>{scores.mistakes});
  out.add_column("accuracy", std::vector<double>{scores.accuracy});
  return out;
}

Frame winnow_disjunction_probes(const WinnowFit& fit, const Names& relevant) {
  const auto ids = mapping(DATAMUNGE_WINNOW_PROBE_MAPPING, fit.predictors, relevant, {}, 0);
  Names      labels{"zero"};
  for (const auto& name : relevant)
    labels.push_back("only " + name);
  labels.push_back("other features on");
  labels.push_back("relevant features on");
  std::vector<datamunge_algorithms_WinnowProbe> probes(labels.size());
  base::check(datamunge_algorithms_winnow_probes(
      weight_view(fit.model),
      fit.model.threshold,
      fit.predictors.size(),
      ids.data(),
      ids.size(),
      probes.data()));
  std::vector<double> scores, expected, predicted, correct;
  for (const auto& p : probes) {
    scores.push_back(p.score);
    expected.push_back(p.expected);
    predicted.push_back(p.predicted);
    correct.push_back(p.predicted == p.expected);
  }
  Frame out;
  out.add_column("probe", labels);
  out.add_column("score", scores);
  out.add_column("expected", expected);
  out.add_column("predicted", predicted);
  out.add_column("correct", correct);
  return out;
}

} // namespace datamunge::algorithms
