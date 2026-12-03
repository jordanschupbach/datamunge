/// @file one_r.cpp
/// @brief C++ wrappers over the C OneR API (datamunge/algorithms/one_r.h); std::map models and
///        DataFrame column access stay here.
#include <datamunge/algorithms/one_r.h>
#include <datamunge/algorithms/one_r.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed row pointers and sizes of a nested-vector matrix.
struct Rows {
  std::vector<const int*>  ptrs;  ///< Row pointers.
  std::vector<std::size_t> sizes; ///< Row sizes.
  /// @brief Views @p x.
  explicit Rows(const std::vector<std::vector<int>>& x) {
    ptrs.reserve(x.size());
    sizes.reserve(x.size());
    for (const auto& r : x) {
      ptrs.push_back(r.data());
      sizes.push_back(r.size());
    }
  }
};
/// @brief A C view of a C++ model (rule arrays owned here).
struct ModelView {
  std::vector<int>               values;  ///< Ascending rule values.
  std::vector<int>               classes; ///< Rule classes.
  datamunge_algorithms_OneRModel view{};  ///< The C view.
  /// @brief Views @p m.
  explicit ModelView(const OneRModel& m) {
    values.reserve(m.value_to_class.size());
    classes.reserve(m.value_to_class.size());
    for (const auto& [v, c] : m.value_to_class) {
      values.push_back(v);
      classes.push_back(c);
    }
    view = {m.feature, values.data(), classes.data(), values.size(), m.default_class, m.errors, m.total};
  }
};
/// @brief Converts a C model into the C++ struct.
OneRModel convert(const datamunge_algorithms_OneRModel& m) {
  OneRModel out;
  out.feature       = m.feature;
  out.default_class = m.default_class;
  out.errors        = m.errors;
  out.total         = m.total;
  for (std::size_t i = 0; i < m.rule_size; ++i)
    out.value_to_class.emplace_hint(out.value_to_class.end(), m.values[i], m.classes[i]);
  return out;
}
/// @brief Frees a C model on scope exit.
struct ModelGuard {
  datamunge_algorithms_OneRModel m{}; ///< The C model.
  ~ModelGuard() { datamunge_algorithms_OneRModel_free(&m); }
};
/// @brief Frees a C trace on scope exit.
struct TraceGuard {
  datamunge_algorithms_OneRTrace t{}; ///< The C trace.
  ~TraceGuard() { datamunge_algorithms_OneRTrace_free(&t); }
};
/// @brief Frees a C evaluation on scope exit.
struct EvalGuard {
  datamunge_algorithms_OneREvaluation e{}; ///< The C evaluation.
  ~EvalGuard() { datamunge_algorithms_OneREvaluation_free(&e); }
};
} // namespace
OneRModel one_r_train(const std::vector<std::vector<int>>& x, const std::vector<int>& y) {
  const Rows rows(x);
  ModelGuard g;
  base::check(datamunge_algorithms_one_r_train(rows.ptrs.data(), rows.sizes.data(), x.size(), y.data(), y.size(), &g.m));
  return convert(g.m);
}
OneRTrace one_r_train_trace(
    const std::vector<std::vector<int>>& x,
    const std::vector<int>&              y,
    std::size_t                          max_entries) {
  const Rows rows(x);
  TraceGuard g;
  base::check(datamunge_algorithms_one_r_train_trace(
      rows.ptrs.data(), rows.sizes.data(), x.size(), y.data(), y.size(), max_entries, &g.t));
  OneRTrace t;
  t.features         = x;
  t.labels           = y;
  t.captured_entries = g.t.captured_entries;
  t.model            = convert(g.t.model);
  t.candidates.reserve(g.t.candidate_count);
  for (std::size_t c = 0; c < g.t.candidate_count; ++c) {
    const auto& cc = g.t.candidates[c];
    OneRFeature candidate;
    candidate.feature = cc.feature;
    candidate.errors  = cc.errors;
    candidate.buckets.reserve(cc.bucket_count);
    for (std::size_t b = cc.first_bucket; b < cc.first_bucket + cc.bucket_count; ++b) {
      const auto& cb = g.t.buckets[b];
      OneRBucket  bucket;
      bucket.value      = cb.value;
      bucket.prediction = cb.prediction;
      bucket.total      = cb.total;
      bucket.errors     = cb.errors;
      for (std::size_t k = cb.first_count; k < cb.first_count + cb.count_size; ++k)
        bucket.class_counts.emplace_hint(bucket.class_counts.end(), g.t.counts[k].label, g.t.counts[k].count);
      candidate.buckets.push_back(std::move(bucket));
    }
    t.candidates.push_back(std::move(candidate));
  }
  return t;
}
int one_r_predict(const OneRModel& model, const std::vector<int>& x) {
  const ModelView mv(model);
  int             out = 0;
  base::check(datamunge_algorithms_one_r_predict(&mv.view, x.data(), x.size(), &out));
  return out;
}
OneREvaluation one_r_evaluate(
    const OneRModel&                     model,
    const std::vector<std::vector<int>>& x,
    const std::vector<int>&              y) {
  const Rows      rows(x);
  const ModelView mv(model);
  EvalGuard       g;
  base::check(datamunge_algorithms_one_r_evaluate(
      &mv.view, rows.ptrs.data(), rows.sizes.data(), x.size(), y.data(), y.size(), &g.e));
  OneREvaluation result;
  result.rows      = g.e.rows;
  result.correct   = g.e.correct;
  result.fallbacks = g.e.fallbacks;
  result.predictions.assign(g.e.predictions, g.e.predictions + g.e.rows);
  result.classes.assign(g.e.classes, g.e.classes + g.e.class_count);
  const std::size_t k = g.e.class_count;
  result.confusion.assign(k, std::vector<std::size_t>(k));
  for (std::size_t i = 0; i < k; ++i)
    for (std::size_t j = 0; j < k; ++j) result.confusion[i][j] = g.e.confusion[i * k + j];
  return result;
}
OneRData one_r_dataframe(
    const dstruct::DataFrame&       frame,
    const std::vector<std::string>& predictors,
    const std::string&              response) {
  std::vector<datamunge_text> names;
  names.reserve(predictors.size());
  for (const auto& name : predictors) names.push_back(base::text(name));
  const auto n = frame.nrows(), d = predictors.size();
  base::check(datamunge_algorithms_one_r_check_names(names.data(), d, base::text(response), n));
  std::vector<std::vector<int>> columns(d, std::vector<int>(n));
  for (std::size_t j = 0; j < d; ++j) {
    const auto& column = frame.get_column(predictors[j]);
    base::check(datamunge_algorithms_one_r_categories(column.values().data(), column.validity().data(), n,
                                                      columns[j].data()));
  }
  const auto& labels = frame.get_column(response);
  OneRData    data;
  data.labels.resize(n);
  base::check(
      datamunge_algorithms_one_r_categories(labels.values().data(), labels.validity().data(), n, data.labels.data()));
  data.names = predictors;
  data.features.assign(n, std::vector<int>(d));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < d; ++j) data.features[i][j] = columns[j][i];
  return data;
}
OneRData one_r_weather_data() {
  const int*         f     = nullptr;
  const int*         y     = nullptr;
  const char* const* names = nullptr;
  datamunge_algorithms_one_r_weather_data(&f, &y, &names);
  OneRData data;
  for (std::size_t i = 0; i < 14; ++i) data.features.emplace_back(f + 4 * i, f + 4 * i + 4);
  data.labels.assign(y, y + 14);
  data.names.assign(names, names + 4);
  return data;
}
} // namespace datamunge::algorithms
