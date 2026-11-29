/// @file xgboost_classifier.cpp
/// @brief Regularised multiclass boosting, fixed-model evaluation and plotting.
#include <datamunge/stats/xgboost_classifier.hpp>
#include <datamunge/stats/classifier_plots.hpp>
#include <datamunge/plot/diagnostic_panels.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/stats/interpretation_plots.hpp>

#include <datamunge/random/random.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace datamunge::stats {

namespace {

std::string format_stat(double v, int precision = 4) {
    if (std::isnan(v)) return "NaN";
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(precision) << v;
    return oss.str();
}

const std::vector<graphics::RGBA>& kSeriesColors = graphics::class_palette();

linalg::DenseMatrix<double> take_rows(const linalg::DenseMatrix<double>& X, const std::vector<std::size_t>& rows) {
    linalg::DenseMatrix<double> out(rows.size(), X.cols(), 0.0);
    for (std::size_t r = 0; r < rows.size(); ++r)
        for (std::size_t j = 0; j < X.cols(); ++j) out(r, j) = X(rows[r], j);
    return out;
}

template <typename T>
std::vector<T> take_rows(const std::vector<T>& v, const std::vector<std::size_t>& rows) {
    std::vector<T> out(rows.size());
    for (std::size_t r = 0; r < rows.size(); ++r) out[r] = v[rows[r]];
    return out;
}

std::vector<double> softmax_row(const linalg::DenseMatrix<double>& scores, std::size_t row, std::size_t K) {
    double max_score = scores(row, 0);
    for (std::size_t k = 1; k < K; ++k) max_score = std::max(max_score, scores(row, k));
    std::vector<double> p(K);
    double               sum_exp = 0.0;
    for (std::size_t k = 0; k < K; ++k) {
        p[k] = std::exp(scores(row, k) - max_score);
        sum_exp += p[k];
    }
    for (double& v : p) v /= sum_exp;
    return p;
}

/// @brief Require finite transformed predictors or scores before numerical tree/softmax operations.
/// @param matrix Borrowed dense numeric matrix.
/// @throws std::invalid_argument If any matrix cell is non-finite.
void xgb_check_finite(const linalg::DenseMatrix<double>& matrix) {
  for(std::size_t i=0;i<matrix.rows();++i)
    for(std::size_t j=0;j<matrix.cols();++j)
      if(!std::isfinite(matrix(i,j)))throw std::invalid_argument("XGBoostClassifier: non-finite transformed value or score");
}

/// @brief Map complete-case response labels into the fitted sorted class order.
/// @param labels Labels of complete evaluation rows.
/// @param classes Sorted fitted class labels.
/// @return Owned class indices in evaluation-row order.
/// @throws std::invalid_argument If an evaluation label was not a training class.
std::vector<std::size_t> xgb_truth_indices(const std::vector<std::string>& labels,
                                          const std::vector<std::string>& classes) {
  std::vector<std::size_t> out;out.reserve(labels.size());
  for(const auto& label:labels){
    const auto it=std::lower_bound(classes.begin(),classes.end(),label);
    if(it==classes.end()||*it!=label)throw std::invalid_argument("XGBoostClassifier: unknown evaluation response class");
    out.push_back(static_cast<std::size_t>(it-classes.begin()));
  }
  return out;
}

} // namespace

XGBoostClassifier::XGBoostClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                     XGBoostClassifierOptions options)
    : formula_(formula) {
    options_ = options;
    fit(data);
}

void XGBoostClassifier::fit(const dstruct::DataFrame& data) {
    if(options_.n_trees==0)throw std::invalid_argument("XGBoostClassifier: n_trees must be positive");
    if(!std::isfinite(options_.learning_rate)||options_.learning_rate<=0)
      throw std::invalid_argument("XGBoostClassifier: learning_rate must be finite and positive");
    for(const double penalty:{options_.lambda,options_.alpha,options_.gamma,options_.min_child_weight})
      if(!std::isfinite(penalty)||penalty<0)throw std::invalid_argument("XGBoostClassifier: penalties/child weight must be finite and nonnegative");
    if(options_.min_samples_leaf==0||options_.min_samples_leaf>std::numeric_limits<std::size_t>::max()/2)
      throw std::invalid_argument("XGBoostClassifier: invalid min_samples_leaf");
    for(const double fraction:{options_.subsample,options_.colsample_bytree})
      if(!std::isfinite(fraction)||fraction<=0||fraction>1)
        throw std::invalid_argument("XGBoostClassifier: sampling fractions must be in (0,1]");

    design_       = formula_.resolve(data, ResponseKind::Categorical);
    const auto cd = design_.build_classification_matrix(data);
    xgb_check_finite(cd.X);
    const std::size_t n = cd.X.rows();
    const std::size_t p = cd.X.cols();

    predictor_names_ = design_.coefficient_names;
    observations_    = n;
    training_labels_ = cd.labels;

    classes_.clear();
    for (const auto& label : cd.labels)
        if (std::find(classes_.begin(), classes_.end(), label) == classes_.end()) classes_.push_back(label);
    std::sort(classes_.begin(), classes_.end());
    if (classes_.size() < 2)
        throw std::invalid_argument("XGBoostClassifier: response must have at least 2 distinct classes, found "
                                    + std::to_string(classes_.size()));
    const std::size_t K = classes_.size();

    feature_min_.assign(p, std::numeric_limits<double>::infinity());
    feature_max_.assign(p, -std::numeric_limits<double>::infinity());
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = 0; j < p; ++j) {
            feature_min_[j] = std::min(feature_min_[j], cd.X(i, j));
            feature_max_[j] = std::max(feature_max_[j], cd.X(i, j));
        }

    std::vector<std::size_t> class_index(n);
    std::vector<double>      class_count(K, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        class_index[i] = static_cast<std::size_t>(std::lower_bound(classes_.begin(), classes_.end(), cd.labels[i])
                                                  - classes_.begin());
        class_count[class_index[i]] += 1.0;
    }
    base_scores_.assign(K, 0.0);
    for (std::size_t k = 0; k < K; ++k) base_scores_[k] = std::log(class_count[k] / static_cast<double>(n));

    detail::XGBoostTreeOptions tree_options;
    tree_options.max_depth        = options_.max_depth;
    tree_options.lambda           = options_.lambda;
    tree_options.alpha            = options_.alpha;
    tree_options.gamma            = options_.gamma;
    tree_options.min_child_weight = options_.min_child_weight;
    tree_options.min_samples_leaf = options_.min_samples_leaf;
    tree_options.colsample_bytree = options_.colsample_bytree;
    if (!options_.monotone_constraints.empty()) {
        tree_options.monotone.assign(predictor_names_.size(), 0);
        for (const auto& [name, direction] : options_.monotone_constraints) {
            const auto it = std::find(predictor_names_.begin(), predictor_names_.end(), name);
            if (it == predictor_names_.end()) throw std::invalid_argument("monotone constraint on unknown predictor '" + name + "'");
            if (direction < -1 || direction > 1) throw std::invalid_argument("monotone constraint must be -1, 0 or +1");
            tree_options.monotone[static_cast<std::size_t>(it - predictor_names_.begin())] = direction;
        }
    }
    for (const auto& group : options_.interaction_constraints) {
        std::vector<std::size_t> columns;
        for (const auto& name : group) {
            const auto it = std::find(predictor_names_.begin(), predictor_names_.end(), name);
            if (it == predictor_names_.end()) throw std::invalid_argument("interaction constraint on unknown predictor '" + name + "'");
            columns.push_back(static_cast<std::size_t>(it - predictor_names_.begin()));
        }
        tree_options.interaction_groups.push_back(std::move(columns));
    }

    linalg::DenseMatrix<double> scores(n, K, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < K; ++k) scores(i, k) = base_scores_[k];

    random::SplitMix64 sampler(options_.seed);
    const auto           sample_size = static_cast<std::size_t>(
        std::max(1.0, std::round(options_.subsample * static_cast<double>(n))));
    const bool use_subsample = options_.subsample < 1.0;

    trees_.clear();
    trees_.reserve(options_.n_trees);
    training_deviance_.reserve(options_.n_trees);

    for (std::size_t m = 0; m < options_.n_trees; ++m) {
        std::vector<std::vector<double>> proba(n);
        for (std::size_t i = 0; i < n; ++i) proba[i] = softmax_row(scores, i, K);

        std::vector<std::size_t> rows;
        if (use_subsample) {
            std::vector<std::size_t> all(n);
            std::iota(all.begin(), all.end(), 0);
            for (std::size_t i = 0; i < sample_size; ++i) {
                const std::size_t j = i + static_cast<std::size_t>(sampler.next_u64() % (n - i));
                std::swap(all[i], all[j]);
            }
            rows.assign(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(sample_size));
            std::sort(rows.begin(), rows.end());
        }

        std::vector<detail::XGBoostTree> round_trees;
        round_trees.reserve(K);
        for (std::size_t k = 0; k < K; ++k) {
            std::vector<double> gradient(n), hessian(n);
            for (std::size_t i = 0; i < n; ++i) {
                const double y_ik = (class_index[i] == k) ? 1.0 : 0.0;
                gradient[i]       = proba[i][k] - y_ik;
                hessian[i]        = std::max(proba[i][k] * (1.0 - proba[i][k]), 1e-6);
            }

            detail::XGBoostTree tree;
            tree_options.seed = options_.seed * 1000003ULL + m * 7919ULL + k * 104729ULL + 1;

            if (use_subsample) {
                tree.fit(take_rows(cd.X, rows), take_rows(gradient, rows), take_rows(hessian, rows), tree_options);
            } else {
                tree.fit(cd.X, gradient, hessian, tree_options);
            }

            const auto contribution = tree.predict(cd.X);
            for (std::size_t i = 0; i < n; ++i) scores(i, k) += options_.learning_rate * contribution[i];
            round_trees.push_back(std::move(tree));
        }
        trees_.push_back(std::move(round_trees));

        xgb_check_finite(scores);
        double deviance = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            const auto p_row = softmax_row(scores, i, K);
            deviance += -std::log(std::max(p_row[class_index[i]], 1e-15));
        }
        training_deviance_.push_back(deviance / static_cast<double>(n));
    }

    fitted_classes_.resize(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t best = 0;
        for (std::size_t k = 1; k < K; ++k)
            if (scores(i, k) > scores(i, best)) best = k;
        fitted_classes_[i] = classes_[best];
    }
}

linalg::DenseMatrix<double> XGBoostClassifier::score_matrix(const linalg::DenseMatrix<double>& X,
                                                             std::size_t n_rows) const {
    const std::size_t K = classes_.size();
    linalg::DenseMatrix<double> scores(n_rows, K, 0.0);
    for (std::size_t i = 0; i < n_rows; ++i)
        for (std::size_t k = 0; k < K; ++k) scores(i, k) = base_scores_[k];

    for (const auto& round : trees_) {
        for (std::size_t k = 0; k < K; ++k) {
            const auto contribution = round[k].predict(X);
            for (std::size_t i = 0; i < n_rows; ++i) scores(i, k) += options_.learning_rate * contribution[i];
        }
    }
    return scores;
}

dstruct::DataFrame XGBoostClassifier::importance_table() const {
    const std::size_t p = predictor_names_.size();
    std::vector<double> total(p, 0.0), cover(p, 0.0), splits(p, 0.0);
    const auto add = [&](const detail::XGBoostTree& tree) {
        const auto g = tree.feature_gain(p), c = tree.feature_cover(p), s = tree.feature_splits(p);
        for (std::size_t j = 0; j < p; ++j) total[j] += g[j], cover[j] += c[j], splits[j] += s[j];
    };
    for (const auto& round : trees_)
        for (const auto& tree : round) add(tree);
    std::vector<double> mean_gain(p, 0.0), mean_cover(p, 0.0);
    for (std::size_t j = 0; j < p; ++j)
        if (splits[j] > 0) mean_gain[j] = total[j] / splits[j], mean_cover[j] = cover[j] / splits[j];
    dstruct::DataFrame out;
    out.add_column("predictor", predictor_names_);
    out.add_column("total_gain", total);
    out.add_column("gain", mean_gain);
    out.add_column("cover", mean_cover);
    out.add_column("splits", splits);
    return out;
}

std::vector<double> XGBoostClassifier::feature_importance() const {
    const std::size_t   p = predictor_names_.size();
    std::vector<double> importance(p, 0.0);
    for (const auto& round : trees_)
        for (const auto& tree : round) {
            const auto gain = tree.feature_gain(p);
            for (std::size_t j = 0; j < p; ++j) importance[j] += gain[j];
        }
    const double total = std::accumulate(importance.begin(), importance.end(), 0.0);
    if (total > 0.0)
        for (double& v : importance) v /= total;
    return importance;
}

double XGBoostClassifier::training_accuracy() const {
    std::size_t correct = 0;
    for (std::size_t i = 0; i < fitted_classes_.size(); ++i)
        if (fitted_classes_[i] == training_labels_[i]) ++correct;
    return static_cast<double>(correct) / static_cast<double>(fitted_classes_.size());
}

linalg::DenseMatrix<double> XGBoostClassifier::confusion_matrix() const {
    const std::size_t k = classes_.size();
    linalg::DenseMatrix<double> matrix(k, k, 0.0);
    for (std::size_t i = 0; i < training_labels_.size(); ++i) {
        const auto actual_it    = std::lower_bound(classes_.begin(), classes_.end(), training_labels_[i]);
        const auto predicted_it = std::lower_bound(classes_.begin(), classes_.end(), fitted_classes_[i]);
        matrix(static_cast<std::size_t>(actual_it - classes_.begin()),
               static_cast<std::size_t>(predicted_it - classes_.begin())) += 1.0;
    }
    return matrix;
}

std::string XGBoostClassifier::summary() const {
    std::ostringstream out;
    out << "Call:\nxgboost(formula = " << formula_.text() << ", n_trees = " << options_.n_trees
        << ", learning_rate = " << format_stat(options_.learning_rate, 3) << ", max_depth = " << options_.max_depth
        << ", lambda = " << format_stat(options_.lambda, 3) << ", alpha = " << format_stat(options_.alpha, 3)
        << ", gamma = " << format_stat(options_.gamma, 3) << ")\n\n";

    out << "Number of Classes: " << classes_.size() << "\n";
    out << "Levels: ";
    for (const auto& c : classes_) out << c << " ";
    out << "\n\n";

    out << "Feature importance (gain):\n";
    const auto importance = feature_importance();
    for (std::size_t j = 0; j < predictor_names_.size(); ++j)
        out << "  " << predictor_names_[j] << ": " << format_stat(importance[j], 4) << "\n";

    out << "\nTraining accuracy: " << format_stat(training_accuracy() * 100.0, 2) << "%  (" << observations_
        << " observations)\n";
    if (!training_deviance_.empty())
        out << "Training deviance: " << format_stat(training_deviance_.front(), 4) << " (round 1) -> "
            << format_stat(training_deviance_.back(), 4) << " (round " << training_deviance_.size() << ")\n";

    return out.str();
}

void XGBoostClassifier::print_summary(std::ostream& os) const { os << summary(); }

void XGBoostClassifier::print_summary() const { print_summary(std::cout); }

std::vector<std::string> XGBoostClassifier::predict(const dstruct::DataFrame& newdata) const {
    return predict_detail(newdata).class_label;
}

XGBoostClassifierPrediction XGBoostClassifier::predict_detail(const dstruct::DataFrame& newdata) const {
    design_.validate_categorical_levels(newdata, "XGBoostClassifier::predict");
    const auto dm        = design_.build_matrix(newdata, /*require_response=*/false);
    xgb_check_finite(dm.X);
    const auto scores    = score_matrix(dm.X, dm.X.rows());
    xgb_check_finite(scores);
    const std::size_t K  = classes_.size();

    XGBoostClassifierPrediction result;
    result.class_label.assign(newdata.nrows(), "");
    result.probability.assign(newdata.nrows(), {});
    for (std::size_t i = 0; i < dm.used_row_indices.size(); ++i) {
        const auto p_row = softmax_row(scores, i, K);
        std::size_t best = 0;
        for (std::size_t k = 1; k < K; ++k)
            if (p_row[k] > p_row[best]) best = k;

        const auto original_row              = dm.used_row_indices[i];
        result.class_label[original_row]      = classes_[best];
        result.probability[original_row]      = p_row;
    }
    return result;
}

dstruct::DataFrame XGBoostClassifier::staged_evaluation(const dstruct::DataFrame& data) const {
  design_.validate_categorical_levels(data,"XGBoostClassifier::staged_evaluation");
  const auto cd=design_.build_classification_matrix(data);
  xgb_check_finite(cd.X);
  const auto truth=xgb_truth_indices(cd.labels,classes_);
  const std::size_t n=cd.X.rows(),K=classes_.size();
  linalg::DenseMatrix<double> scores(n,K,0.0);
  for(std::size_t i=0;i<n;++i)for(std::size_t k=0;k<K;++k)scores(i,k)=base_scores_[k];
  std::vector<double> rounds,accuracy,loss,brier;
  /// @brief Append metrics at a fixed ensemble stage without changing model state.
  /// @param round Zero for priors or the number of already accumulated rounds.
  const auto record=[&](std::size_t round){
    xgb_check_finite(scores);
    double correct=0,total_loss=0,total_brier=0;
    for(std::size_t i=0;i<n;++i){
      const auto probability=softmax_row(scores,i,K);
      const auto best=static_cast<std::size_t>(std::max_element(probability.begin(),probability.end())-probability.begin());
      correct+=best==truth[i];total_loss-=std::log(std::max(probability[truth[i]],1e-15));
      for(std::size_t k=0;k<K;++k){const double error=probability[k]-(k==truth[i]);total_brier+=error*error;}
    }
    rounds.push_back(round);accuracy.push_back(correct/n);loss.push_back(total_loss/n);brier.push_back(total_brier/n);
  };
  record(0);
  for(std::size_t m=0;m<trees_.size();++m){
    for(std::size_t k=0;k<K;++k){
      const auto contribution=trees_[m][k].predict(cd.X);
      for(std::size_t i=0;i<n;++i)scores(i,k)+=options_.learning_rate*contribution[i];
    }
    record(m+1);
  }
  dstruct::DataFrame out;
  out.add_column("round",rounds);
  out.add_column("input_rows",std::vector<double>(rounds.size(),data.nrows()));
  out.add_column("evaluated_rows",std::vector<double>(rounds.size(),n));
  out.add_column("skipped_rows",std::vector<double>(rounds.size(),data.nrows()-n));
  out.add_column("accuracy",accuracy);out.add_column("mean_log_loss",loss);out.add_column("brier",brier);
  return out;
}

dstruct::DataFrame XGBoostClassifier::evaluation(const dstruct::DataFrame& data) const {
  return staged_evaluation(data).tail(1);
}

dstruct::DataFrame XGBoostClassifier::confusion(const dstruct::DataFrame& data) const {
  design_.validate_categorical_levels(data,"XGBoostClassifier::confusion");
  const auto cd=design_.build_classification_matrix(data);
  xgb_check_finite(cd.X);
  const auto truth=xgb_truth_indices(cd.labels,classes_);
  const auto scores=score_matrix(cd.X,cd.X.rows());xgb_check_finite(scores);
  const std::size_t K=classes_.size();
  std::vector<std::vector<double>> counts(K,std::vector<double>(K));
  for(std::size_t i=0;i<cd.X.rows();++i){
    const auto p=softmax_row(scores,i,K);
    const auto predicted=static_cast<std::size_t>(std::max_element(p.begin(),p.end())-p.begin());
    counts[predicted][truth[i]]+=1;
  }
  dstruct::DataFrame out;out.add_column("actual",classes_);
  for(std::size_t k=0;k<K;++k)out.add_column("pred_"+classes_[k],counts[k]);
  return out;
}

graphics::RPlot XGBoostClassifier::plot_classification(const dstruct::DataFrame& data,
                                                          const std::string& x_feature,
                                                          const std::string& y_feature) const {
    const auto  predictions = predict(data);
    const auto& response    = design_.response_name;

    auto plot = graphics::RPlot::create();
    for (std::size_t c = 0; c < classes_.size(); ++c) {
        std::vector<double> xs, ys;
        for (std::size_t i = 0; i < data.nrows(); ++i) {
            const auto actual = data.optional_string_at(response, i);
            if (!actual || *actual != classes_[c]) continue;
            const auto x = data.optional_double_at(x_feature, i);
            const auto y = data.optional_double_at(y_feature, i);
            if (!x || !y) continue;
            xs.push_back(*x);
            ys.push_back(*y);
        }
        plot.points(xs, ys, classes_[c], graphics::class_color(c)).marker(graphics::class_marker(c));
    }

    std::vector<double> mis_x, mis_y;
    for (std::size_t i = 0; i < data.nrows(); ++i) {
        const auto actual = data.optional_string_at(response, i);
        if (!actual || i >= predictions.size() || predictions[i].empty() || predictions[i] == *actual) continue;
        const auto x = data.optional_double_at(x_feature, i);
        const auto y = data.optional_double_at(y_feature, i);
        if (!x || !y) continue;
        mis_x.push_back(*x);
        mis_y.push_back(*y);
    }
    if (!mis_x.empty()) plot.points(mis_x, mis_y, "misclassified", {15, 15, 15}, 9.0);

    plot.title("XGBoost Classification").x_label(x_feature).y_label(y_feature);
    return plot;
}

graphics::RPlot XGBoostClassifier::plot_decision_regions(const std::string& x_feature,
                                                            const std::string& y_feature,
                                                            std::size_t grid_resolution) const {
    if (predictor_names_.size() != 2)
        throw std::invalid_argument("XGBoostClassifier::plot_decision_regions: model must have exactly 2 "
                                    "predictors");
    std::size_t xi = 2, yi = 2;
    for (std::size_t j = 0; j < predictor_names_.size(); ++j) {
        if (predictor_names_[j] == x_feature) xi = j;
        if (predictor_names_[j] == y_feature) yi = j;
    }
    if (xi == 2 || yi == 2)
        throw std::invalid_argument("XGBoostClassifier::plot_decision_regions: x_feature/y_feature must match the "
                                    "model's two predictors (" + predictor_names_[0] + ", " + predictor_names_[1]
                                    + ")");

    double x_min = feature_min_[xi], x_max = feature_max_[xi];
    double y_min = feature_min_[yi], y_max = feature_max_[yi];
    const double x_pad = std::max(1e-6, (x_max - x_min) * 0.1);
    const double y_pad = std::max(1e-6, (y_max - y_min) * 0.1);
    x_min -= x_pad;
    x_max += x_pad;
    y_min -= y_pad;
    y_max += y_pad;

    std::vector<double> col0, col1;
    col0.reserve(grid_resolution * grid_resolution);
    col1.reserve(grid_resolution * grid_resolution);
    for (std::size_t gx = 0; gx < grid_resolution; ++gx) {
        for (std::size_t gy = 0; gy < grid_resolution; ++gy) {
            const double x = x_min + (x_max - x_min) * static_cast<double>(gx) / static_cast<double>(grid_resolution - 1);
            const double y = y_min + (y_max - y_min) * static_cast<double>(gy) / static_cast<double>(grid_resolution - 1);
            col0.push_back(predictor_names_[0] == x_feature ? x : y);
            col1.push_back(predictor_names_[1] == x_feature ? x : y);
        }
    }
    dstruct::DataFrame grid;
    grid.add_column(predictor_names_[0], col0);
    grid.add_column(predictor_names_[1], col1);

    const auto detail = predict_detail(grid);

    std::vector<std::vector<double>> grid_x(classes_.size()), grid_y(classes_.size());
    for (std::size_t i = 0; i < detail.class_label.size(); ++i) {
        if (detail.class_label[i].empty()) continue;
        const auto it = std::lower_bound(classes_.begin(), classes_.end(), detail.class_label[i]);
        const auto c  = static_cast<std::size_t>(it - classes_.begin());
        grid_x[c].push_back(predictor_names_[0] == x_feature ? col0[i] : col1[i]);
        grid_y[c].push_back(predictor_names_[0] == y_feature ? col0[i] : col1[i]);
    }

    auto plot = graphics::RPlot::create();
    for (std::size_t c = 0; c < classes_.size(); ++c) {
        auto color = graphics::class_color(c);
        color.r    = static_cast<std::uint8_t>(std::min(255, color.r + (255 - color.r) * 3 / 4));
        color.g    = static_cast<std::uint8_t>(std::min(255, color.g + (255 - color.g) * 3 / 4));
        color.b    = static_cast<std::uint8_t>(std::min(255, color.b + (255 - color.b) * 3 / 4));
        plot.points(grid_x[c], grid_y[c], classes_[c] + " region", color, 3.0);
    }

    plot.title("XGBoost Decision Regions").x_label(x_feature).y_label(y_feature);
    return plot;
}

graphics::RPlot XGBoostClassifier::plot_training_deviance() const {
    std::vector<double> iteration(training_deviance_.size());
    for (std::size_t i = 0; i < training_deviance_.size(); ++i) iteration[i] = static_cast<double>(i + 1);

    auto plot = graphics::RPlot::create();
    plot.line(iteration, training_deviance_, "training deviance");
    plot.title("Training Deviance").x_label("Boosting iteration").y_label("Multinomial deviance");
    return plot;
}


graphics::RPlot XGBoostClassifier::plot_feature_importance(std::size_t top) const {
    return stats::plot_feature_importance(feature_importance(), predictor_names(), {}, {}, top);
}

} // namespace datamunge::stats

namespace datamunge::stats {

graphics::RLayout XGBoostClassifier::plot_diagnostics() const {
  auto confusion = plot_confusion_matrix(training_labels_, fitted_classes_, false, classes_);
  confusion.title("Training confusion matrix");
  return graphics::diagnostic_panels({confusion, plot_feature_importance(), plot_training_deviance()});
}

}  // namespace datamunge::stats
