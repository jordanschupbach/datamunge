/// @file lda.cpp
/// @brief Canonical pooled LDA (wrapper over the C API in lda.h): the formula, DataFrame and
///        label handling, the *_frame helpers and to_md() stay C++.
#include <algorithm>
#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/lda.h>
#include <datamunge/stats/lda.hpp>
#include <iostream>
#include <memory>
#include <sstream>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {

/// @brief A fitted statistic as LDA reports it (fixed or scientific; NaN/Inf spelled out).
std::string stat_text(double v, int precision) {
  char buf[512];
  const std::size_t n = datamunge_stats_lda_format_stat(v, precision, buf, sizeof buf);
  return std::string(buf, std::min(n, sizeof buf - 1));
}

/// @brief Row-major contiguous copy of row vectors (all of width @p cols).
std::vector<double> flatten(const std::vector<std::vector<double>>& rows, std::size_t cols) {
  std::vector<double> out;
  out.reserve(rows.size() * cols);
  for (const auto& r : rows)
    for (std::size_t j = 0; j < cols; ++j) out.push_back(j < r.size() ? r[j] : 0.0);
  return out;
}

/// @brief Class code of each label within the sorted class list.
std::vector<std::size_t> codes(const std::vector<std::string>& classes, const std::vector<std::string>& labels) {
  std::vector<std::size_t> out(labels.size());
  for (std::size_t i = 0; i < labels.size(); ++i)
    out[i] = static_cast<std::size_t>(std::lower_bound(classes.begin(), classes.end(), labels[i]) - classes.begin());
  return out;
}

/// @brief C view of the fitted members; the flattened matrices live in this object.
struct ModelView {
  std::vector<double> group_means, precision_means;
  datamunge_stats_LDAModel m{};

  ModelView(const std::vector<double>& priors, const std::vector<std::vector<double>>& gm,
            const std::vector<double>& overall_mean, const std::vector<std::vector<double>>& pm,
            const std::vector<double>& offset, const linalg::DenseMatrix<double>& scaling,
            const std::vector<double>& trace)
      : group_means(flatten(gm, overall_mean.size())), precision_means(flatten(pm, overall_mean.size())) {
    m.classes = priors.size();
    m.predictors = overall_mean.size();
    m.discriminants = scaling.cols();
    m.priors = priors.data();
    m.group_means = group_means.data();
    m.overall_mean = overall_mean.data();
    m.precision_means = precision_means.data();
    m.mahalanobis_offset = offset.data();
    m.scaling = scaling.data().data();
    m.proportion_of_trace = trace.data();
  }
};

datamunge_cmat_f64 cview(const linalg::DenseMatrix<double>& X) {
  return datamunge_cmat_f64_of(X.data().data(), X.rows(), X.cols());
}

} // namespace

#define DATAMUNGE_LDA_VIEW                                                                                    \
  ModelView view(priors_, group_means_, overall_mean_, precision_means_, mahalanobis_offset_, scaling_,      \
                 proportion_of_trace_)

LDA::LDA(const dstruct::DataFrame& data, const std::string& formula, LDAOptions options)
    : formula_(formula) {
  fit(data, std::move(options));
}

void LDA::fit(const dstruct::DataFrame& data, LDAOptions options) {
  design_ = formula_.resolve(data, ResponseKind::Categorical);

  auto              cd = design_.build_classification_matrix(data);
  const std::size_t n  = cd.X.rows();
  const std::size_t p  = cd.X.cols();

  predictor_names_ = design_.coefficient_names;
  observations_    = n;
  training_labels_ = cd.labels;
  training_predictors_.assign(n, std::vector<double>(p, 0.0));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j)
      training_predictors_[i][j] = cd.X(i, j);

  classes_.clear();
  for (const auto& label : cd.labels)
    if (std::find(classes_.begin(), classes_.end(), label) == classes_.end())
      classes_.push_back(label);
  std::sort(classes_.begin(), classes_.end());
  const std::size_t k = classes_.size();
  const auto class_index = codes(classes_, cd.labels);
  const graphics::detail::TextArray names(classes_);

  datamunge_stats_LDAFit fit{};
  base::check(datamunge_stats_lda_fit(cview(cd.X), class_index.data(), k, names.data(), options.priors.has_value(),
                                      options.priors ? options.priors->data() : nullptr,
                                      options.priors ? options.priors->size() : 0, &fit));
  const std::unique_ptr<datamunge_stats_LDAFit, void (*)(datamunge_stats_LDAFit*)> guard(&fit,
                                                                                         datamunge_stats_LDAFit_free);
  const auto& m = fit.model;
  const std::size_t d = m.discriminants;
  priors_.assign(m.priors, m.priors + k);
  group_means_.assign(k, std::vector<double>(p, 0.0));
  precision_means_.assign(k, std::vector<double>(p, 0.0));
  for (std::size_t c = 0; c < k; ++c)
    for (std::size_t j = 0; j < p; ++j) {
      group_means_[c][j] = m.group_means[c * p + j];
      precision_means_[c][j] = m.precision_means[c * p + j];
    }
  overall_mean_.assign(m.overall_mean, m.overall_mean + p);
  mahalanobis_offset_.assign(m.mahalanobis_offset, m.mahalanobis_offset + k);
  scaling_ = linalg::DenseMatrix<double>(p, d, 0.0);
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t ld = 0; ld < d; ++ld) scaling_(j, ld) = m.scaling[j * d + ld];
  proportion_of_trace_.assign(m.proportion_of_trace, m.proportion_of_trace + d);

  const auto training_result = classify(cd.X);
  fitted_classes_            = training_result.class_label;
  training_discriminants_    = training_result.discriminants;
}

LDAPrediction LDA::classify(const linalg::DenseMatrix<double>& X) const {
  const std::size_t n      = X.rows();
  const std::size_t k      = classes_.size();
  const std::size_t num_ld = scaling_.cols();
  DATAMUNGE_LDA_VIEW;
  std::vector<std::size_t> best(n);
  std::vector<double> posterior(n * k), discriminants(n * num_ld);
  base::check(datamunge_stats_lda_classify(&view.m, cview(X), best.data(), posterior.data(), discriminants.data()));

  LDAPrediction result;
  result.class_label.resize(n);
  result.posterior.assign(n, std::vector<double>(k, 0.0));
  result.discriminants.assign(n, std::vector<double>(num_ld, 0.0));
  for (std::size_t i = 0; i < n; ++i) {
    result.class_label[i] = classes_[best[i]];
    std::copy_n(posterior.begin() + static_cast<std::ptrdiff_t>(i * k), k, result.posterior[i].begin());
    std::copy_n(discriminants.begin() + static_cast<std::ptrdiff_t>(i * num_ld), num_ld, result.discriminants[i].begin());
  }
  return result;
}

double LDA::training_accuracy() const {
  const auto actual = codes(classes_, training_labels_);
  const auto fitted = codes(classes_, fitted_classes_);
  return datamunge_stats_lda_accuracy(actual.data(), fitted.data(), fitted.size());
}

linalg::DenseMatrix<double> LDA::confusion_matrix() const {
  const std::size_t           k = classes_.size();
  linalg::DenseMatrix<double> matrix(k, k, 0.0);
  const auto actual = codes(classes_, training_labels_);
  const auto fitted = codes(classes_, fitted_classes_);
  base::check(datamunge_stats_lda_confusion(actual.data(), fitted.data(), actual.size(), k, matrix.data().data()));
  return matrix;
}

std::vector<std::string> LDA::predict(const dstruct::DataFrame& newdata) const {
  return predict_detail(newdata).class_label;
}

LDAPrediction LDA::predict_detail(const dstruct::DataFrame& newdata) const {
  design_.validate_categorical_levels(newdata, "LDA::predict");
  const auto dm      = design_.build_matrix(newdata, /*require_response=*/false);
  const auto compact = classify(dm.X);

  LDAPrediction result;
  result.class_label.assign(newdata.nrows(), "");
  result.posterior.assign(newdata.nrows(), {});
  result.discriminants.assign(newdata.nrows(), {});
  for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) {
    const auto row            = dm.used_row_indices[i];
    result.class_label[row]   = compact.class_label[i];
    result.posterior[row]     = compact.posterior[i];
    result.discriminants[row] = compact.discriminants[i];
  }
  return result;
}

std::string LDA::summary() const {
  DATAMUNGE_LDA_VIEW;
  const graphics::detail::TextArray classes(classes_), predictors(predictor_names_);
  char* text = nullptr;
  base::check(datamunge_stats_lda_summary(&view.m, base::text(formula_.text()), classes.data(), predictors.data(),
                                          training_accuracy(), observations_, &text));
  const std::unique_ptr<char, void (*)(void*)> owned(text, datamunge_free);
  return std::string(text);
}

void LDA::print_summary(std::ostream& os) const {
  os << summary();
}

void LDA::print_summary() const {
  print_summary(std::cout);
}

graphics::RPlot LDA::plot_discriminants(bool decision_regions) const {
  DATAMUNGE_LDA_VIEW;
  const graphics::detail::TextArray names(classes_);
  const auto z = flatten(training_discriminants_, scaling_.cols());
  const auto index = codes(classes_, training_labels_);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_lda_plot_discriminants(b.c(), &view.m, names.data(), z.data(), index.data(),
                                                     index.size(), decision_regions));
  return plot;
}

graphics::RPlot LDA::plot_decision_regions() const {
  DATAMUNGE_LDA_VIEW;
  const graphics::detail::TextArray names(classes_), predictors(predictor_names_);
  view.m.predictors = predictor_names_.size();
  const auto x = flatten(training_predictors_, 2);
  const auto index = codes(classes_, training_labels_);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_lda_plot_decision_regions(b.c(), &view.m, names.data(), predictors.data(), x.data(),
                                                        index.data(), index.size()));
  return plot;
}

dstruct::DataFrame LDA::group_means_frame() const {
  dstruct::DataFrame frame;
  frame.add_column("class", classes_);
  for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
    std::vector<double> column;
    for (const auto& row : group_means_)
      column.push_back(row[j]);
    frame.add_column(predictor_names_[j], column);
  }
  return frame;
}

dstruct::DataFrame LDA::coefficients_frame() const {
  dstruct::DataFrame frame;
  frame.add_column("predictor", predictor_names_);
  for (std::size_t ld = 0; ld < scaling_.cols(); ++ld) {
    std::vector<double> column;
    for (std::size_t j = 0; j < scaling_.rows(); ++j)
      column.push_back(scaling_(j, ld));
    frame.add_column("LD" + std::to_string(ld + 1), column);
  }
  return frame;
}

dstruct::DataFrame LDA::confusion_frame() const {
  dstruct::DataFrame frame;
  frame.add_column("actual", classes_);
  const auto counts = confusion_matrix();
  for (std::size_t predicted = 0; predicted < classes_.size(); ++predicted) {
    std::vector<double> column;
    for (std::size_t actual = 0; actual < classes_.size(); ++actual)
      column.push_back(counts(actual, predicted));
    frame.add_column(classes_[predicted], column);
  }
  return frame;
}

std::string LDA::to_md(int digits) const {
  std::ostringstream out;
  out << "Linear discriminant analysis of `" << formula_.text() << "` on " << observations_
      << " observations and " << classes_.size() << " classes; training accuracy "
      << stat_text(training_accuracy() * 100.0, 2) << "%.\n\n";

  dstruct::DataFrame priors;
  for (std::size_t c = 0; c < classes_.size(); ++c)
    priors.add_column(classes_[c], std::vector<double>{priors_[c]});
  out << "Prior probabilities of groups:\n\n" << priors.to_md(digits) << "\n";
  out << "Group means:\n\n" << group_means_frame().to_md(digits) << "\n";
  out << "Coefficients of linear discriminants:\n\n" << coefficients_frame().to_md(digits) << "\n";

  dstruct::DataFrame trace;
  for (std::size_t ld = 0; ld < proportion_of_trace_.size(); ++ld)
    trace.add_column("LD" + std::to_string(ld + 1), std::vector<double>{proportion_of_trace_[ld]});
  out << "Proportion of trace:\n\n" << trace.to_md(digits);
  return out.str();
}

void LDA::save_discriminant_plot(const std::string& path) const {
  plot_discriminants().save(path);
}

} // namespace datamunge::stats

namespace datamunge {

graphics::Figure plot(const stats::LDA& model) {
  auto discriminants = model.plot_discriminants();
  if (model.predictor_names().size() != 2)
    return discriminants;
  discriminants.title("Discriminant space");
  auto regions = model.plot_decision_regions();
  regions.title("Predictor space");
  return graphics::RLayout::create(1, 2)
      .add(discriminants)
      .add(regions)
      .size(1200, 520)
      .fit_panels();
}

} // namespace datamunge
