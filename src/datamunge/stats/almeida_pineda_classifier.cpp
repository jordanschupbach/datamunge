/// @file almeida_pineda_classifier.cpp
/// @brief AlmeidaPinedaClassifier: formula/DataFrame handling over the C core (almeida_pineda_classifier.h).

#include <datamunge/stats/almeida_pineda_classifier.h>
#include <datamunge/stats/almeida_pineda_classifier.hpp>

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using CNet = datamunge_algorithms_AlmeidaPinedaNetwork;

/// @brief The C relaxation settings.
datamunge_algorithms_AlmeidaPinedaSettleOptions c_settle(const algorithms::AlmeidaPinedaSettleOptions& o) {
    return {o.max_iterations, o.tolerance, o.relax};
}

/// @brief The C options.
datamunge_stats_AlmeidaPinedaClassifierOptions c_options(const AlmeidaPinedaClassifierOptions& o) {
    return {o.hidden, o.epochs, o.learning_rate, o.momentum, o.init_sd, o.target, o.seed, c_settle(o.settle)};
}

/// @brief A C view of a (consistent) C++ network with flattened weights.
struct NetView {
    std::vector<double> W; ///< Row-major weights.
    CNet c{};              ///< The view.
    explicit NetView(const algorithms::AlmeidaPinedaNetwork& net) {
        const std::size_t n = net.num_units;
        W.assign(n * n, 0.0);
        for (std::size_t i = 0; i < n && i < net.W.size(); ++i)
            for (std::size_t j = 0; j < n && j < net.W[i].size(); ++j) W[i * n + j] = net.W[i][j];
        c.num_units = n;
        c.num_inputs = net.num_inputs;
        c.output_units = const_cast<std::size_t*>(net.output_units.data());
        c.output_count = net.output_units.size();
        c.W = W.data();
    }
};

/// @brief Row-major copy of equal-length rows.
std::vector<double> flatten(const std::vector<std::vector<double>>& rows, std::size_t width) {
    std::vector<double> out(rows.size() * width);
    for (std::size_t i = 0; i < rows.size(); ++i)
        std::copy_n(rows[i].begin(), std::min(width, rows[i].size()), out.begin() + i * width);
    return out;
}

/// @brief Rows of a row-major array.
std::vector<std::vector<double>> unflatten(const std::vector<double>& data, std::size_t n, std::size_t width) {
    std::vector<std::vector<double>> out(n);
    for (std::size_t i = 0; i < n; ++i) out[i].assign(data.begin() + i * width, data.begin() + (i + 1) * width);
    return out;
}

/// @brief Index of each label in @p classes (classes.size() when absent).
std::vector<std::size_t> indices(const std::vector<std::string>& classes, const std::vector<std::string>& labels) {
    std::vector<std::size_t> out(labels.size());
    for (std::size_t i = 0; i < labels.size(); ++i)
        out[i] = static_cast<std::size_t>(std::find(classes.begin(), classes.end(), labels[i]) - classes.begin());
    return out;
}

/// @brief Settles every input row: arg-max class, and optionally activations and sweeps.
std::vector<std::size_t> settle_rows(const algorithms::AlmeidaPinedaNetwork& net,
                                     const std::vector<std::vector<double>>& X,
                                     const algorithms::AlmeidaPinedaSettleOptions& settle,
                                     std::vector<std::vector<double>>* columns, std::vector<double>* iterations) {
    const NetView view(net);
    const auto o = c_settle(settle);
    const std::size_t K = net.output_units.size();
    std::vector<double> out(K);
    std::vector<std::size_t> best(X.size());
    for (std::size_t r = 0; r < X.size(); ++r) {
        std::size_t it = 0;
        base::check(datamunge_stats_almeida_pineda_classifier_settle(&view.c, X[r].data(), X[r].size(), &o, out.data(),
                                                                     &best[r], &it));
        if (columns)
            for (std::size_t k = 0; k < K; ++k) (*columns)[k].push_back(out[k]);
        if (iterations) iterations->push_back(static_cast<double>(it));
    }
    return best;
}

} // namespace

AlmeidaPinedaClassifier::AlmeidaPinedaClassifier(const dstruct::DataFrame& data, const std::string& formula,
                                                 AlmeidaPinedaClassifierOptions options)
    : formula_(formula), options_(std::move(options)) {
    const auto opts = c_options(options_);
    base::check(datamunge_stats_AlmeidaPinedaClassifierOptions_validate(&opts));
    design_ = formula_.resolve(data, ResponseKind::Categorical);
    predictor_names_ = design_.coefficient_names;
    std::vector<std::string> labels;
    const auto raw = raw_rows(data, true, &labels);
    observations_ = raw.size();
    classes_ = labels;
    std::sort(classes_.begin(), classes_.end());
    classes_.erase(std::unique(classes_.begin(), classes_.end()), classes_.end());

    const std::size_t p = predictor_names_.size(), n = raw.size();
    const auto flat = flatten(raw, p);
    mean_.assign(p, 0.0);
    sd_.assign(p, 0.0);
    datamunge_stats_almeida_pineda_classifier_scale(flat.data(), n, p, mean_.data(), sd_.data());
    std::vector<double> X(n * (p + 1));
    datamunge_stats_almeida_pineda_classifier_inputs(flat.data(), n, p, mean_.data(), sd_.data(), X.data());
    const auto label_index = indices(classes_, labels);

    const std::size_t E = options_.epochs;
    std::vector<double> epoch(E), loss(E), train_error(E), mean_iterations(E), max_iterations(E), unconverged(E);
    const datamunge_stats_AlmeidaPinedaClassifierHistory history{epoch.data(), loss.data(), train_error.data(),
                                                                mean_iterations.data(), max_iterations.data(),
                                                                unconverged.data()};
    struct Owner {
        CNet c{};
        ~Owner() { datamunge_algorithms_AlmeidaPinedaNetwork_free(&c); }
    } owner;
    base::check(datamunge_stats_almeida_pineda_classifier_train(X.data(), label_index.data(), n, p, classes_.size(),
                                                                &opts, &owner.c, &history));
    net_.num_units = owner.c.num_units;
    net_.num_inputs = owner.c.num_inputs;
    net_.output_units.assign(owner.c.output_units, owner.c.output_units + owner.c.output_count);
    net_.W = unflatten(std::vector<double>(owner.c.W, owner.c.W + owner.c.num_units * owner.c.num_units),
                       owner.c.num_units, owner.c.num_units);
    epoch_ = std::move(epoch);
    loss_ = std::move(loss);
    train_error_ = std::move(train_error);
    mean_iterations_ = std::move(mean_iterations);
    max_iterations_ = std::move(max_iterations);
    unconverged_ = std::move(unconverged);
}

std::vector<std::vector<double>> AlmeidaPinedaClassifier::raw_rows(const dstruct::DataFrame& data, bool response,
                                                                   std::vector<std::string>* labels) const {
    design_.validate_categorical_levels(data, "AlmeidaPinedaClassifier");
    std::vector<std::vector<double>> rows;
    if (response) {
        if (!data.has_column(design_.response_name))
            throw std::invalid_argument("AlmeidaPinedaClassifier: data has no response column '" + design_.response_name + "'");
        const auto cd = design_.build_classification_matrix(data);
        for (std::size_t i = 0; i < cd.X.rows(); ++i) {
            std::vector<double> x(cd.X.cols());
            for (std::size_t j = 0; j < x.size(); ++j) x[j] = cd.X(i, j);
            rows.push_back(std::move(x));
        }
        if (labels) *labels = cd.labels;
    } else {
        const auto dmx = design_.build_matrix(data, /*require_response=*/false);
        for (std::size_t i = 0; i < dmx.X.rows(); ++i) {
            std::vector<double> x(dmx.X.cols());
            for (std::size_t j = 0; j < x.size(); ++j) x[j] = dmx.X(i, j);
            rows.push_back(std::move(x));
        }
    }
    return rows;
}

std::vector<std::vector<double>> AlmeidaPinedaClassifier::inputs(const dstruct::DataFrame& data) const {
    const bool has_response = data.has_column(design_.response_name);
    const auto rows = raw_rows(data, has_response, nullptr);
    const std::size_t p = mean_.size();
    const auto flat = flatten(rows, p);
    std::vector<double> X(rows.size() * (p + 1));
    datamunge_stats_almeida_pineda_classifier_inputs(flat.data(), rows.size(), p, mean_.data(), sd_.data(), X.data());
    return unflatten(X, rows.size(), p + 1);
}

std::vector<std::vector<double>> AlmeidaPinedaClassifier::targets(const dstruct::DataFrame& data) const {
    std::vector<std::string> labels;
    (void)raw_rows(data, true, &labels);
    const auto index = indices(classes_, labels);
    std::vector<double> T(labels.size() * classes_.size());
    datamunge_stats_almeida_pineda_classifier_targets(index.data(), labels.size(), classes_.size(), options_.target,
                                                      T.data());
    return unflatten(T, labels.size(), classes_.size());
}

dstruct::DataFrame AlmeidaPinedaClassifier::outputs(const dstruct::DataFrame& data) const {
    const auto X = inputs(data);
    std::vector<std::vector<double>> columns(classes_.size());
    std::vector<double> iterations;
    (void)settle_rows(net_, X, options_.settle, &columns, &iterations);
    dstruct::DataFrame frame;
    for (std::size_t k = 0; k < classes_.size(); ++k) frame.add_column(classes_[k], columns[k]);
    frame.add_column("iterations", iterations);
    return frame;
}

std::vector<std::string> AlmeidaPinedaClassifier::predict(const dstruct::DataFrame& data) const {
    const auto X = inputs(data);
    const auto best = settle_rows(net_, X, options_.settle, nullptr, nullptr);
    std::vector<std::string> out;
    out.reserve(best.size());
    for (const auto b : best) out.push_back(classes_[b]);
    return out;
}

std::pair<std::size_t, std::size_t> AlmeidaPinedaClassifier::classify(const std::vector<double>& features) const {
    if (features.size() != mean_.size())
        throw std::invalid_argument("AlmeidaPinedaClassifier::classify: one value per predictor");
    std::vector<double> x(mean_.size() + 1);
    datamunge_stats_almeida_pineda_classifier_inputs(features.data(), 1, mean_.size(), mean_.data(), sd_.data(),
                                                      x.data());
    const NetView view(net_);
    const auto o = c_settle(options_.settle);
    std::size_t best = 0, iterations = 0;
    base::check(datamunge_stats_almeida_pineda_classifier_settle(&view.c, x.data(), x.size(), &o, nullptr, &best,
                                                                 &iterations));
    return {best, iterations};
}

double AlmeidaPinedaClassifier::error(const dstruct::DataFrame& data) const {
    std::vector<std::string> labels;
    (void)raw_rows(data, true, &labels);
    const auto predicted = settle_rows(net_, inputs(data), options_.settle, nullptr, nullptr);
    const auto actual = indices(classes_, labels);
    return datamunge_stats_almeida_pineda_classifier_error(actual.data(), predicted.data(), labels.size());
}

dstruct::DataFrame AlmeidaPinedaClassifier::confusion(const dstruct::DataFrame& data) const {
    std::vector<std::string> labels;
    (void)raw_rows(data, true, &labels);
    const auto predicted = settle_rows(net_, inputs(data), options_.settle, nullptr, nullptr);
    const std::size_t K = classes_.size();
    const auto actual = indices(classes_, labels);
    std::vector<double> counts(K * K);
    datamunge_stats_almeida_pineda_classifier_confusion(actual.data(), predicted.data(), labels.size(), K,
                                                        counts.data());
    dstruct::DataFrame frame;
    frame.add_column("actual", classes_);
    for (std::size_t k = 0; k < K; ++k) {
        std::vector<double> column(K);
        for (std::size_t a = 0; a < K; ++a) column[a] = counts[a * K + k];
        frame.add_column(classes_[k], column);
    }
    return frame;
}

dstruct::DataFrame AlmeidaPinedaClassifier::history() const {
    dstruct::DataFrame frame;
    frame.add_column("epoch", epoch_);
    frame.add_column("loss", loss_);
    frame.add_column("train_error", train_error_);
    frame.add_column("mean_iterations", mean_iterations_);
    frame.add_column("max_iterations", max_iterations_);
    frame.add_column("unconverged", unconverged_);
    return frame;
}

} // namespace datamunge::stats
