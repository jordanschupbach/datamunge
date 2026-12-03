/// @file zero_r.cpp
/// @brief DataFrame adapters over the C ZeroR column API (datamunge/algorithms/zero_r.h).
#include <datamunge/algorithms/zero_r.hpp>

#include <datamunge/algorithms/zero_r.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
/// @brief Private conversions between the C and C++ records.
namespace {
/// @brief C copy of a C++ model.
datamunge_algorithms_ZeroRModel c_model(const ZeroRModel& m) { return {m.prediction, m.majority_count, m.total}; }
/// @brief Borrowed numeric response column of @p frame.
/// @throws std::out_of_range If response is missing (DataFrame::get_column()).
const dstruct::DataFrame::numeric_column_type& response_column(const dstruct::DataFrame& frame,
                                                                const std::string& response) {
    return frame.get_column(response);
}
/// @brief Owned double column of @p n values.
std::vector<double> column(const double* p, std::size_t n) { return std::vector<double>(p, p + n); }
} // namespace

ZeroRModel zero_r_train(const dstruct::DataFrame& frame, const std::string& response) {
    const auto& col = response_column(frame, response);
    datamunge_algorithms_ZeroRModel c{};
    base::check(datamunge_algorithms_zero_r_train_column(col.values().data(), col.validity().data(), frame.nrows(), &c));
    ZeroRModel m;
    m.prediction = c.prediction;
    m.majority_count = c.majority_count;
    m.total = c.total;
    return m;
}
dstruct::DataFrame zero_r_counts(const dstruct::DataFrame& frame, const std::string& response) {
    const auto& col = response_column(frame, response);
    datamunge_algorithms_ZeroRCounts c{};
    base::check(datamunge_algorithms_zero_r_counts(col.values().data(), col.validity().data(), frame.nrows(), &c));
    struct Guard {
        datamunge_algorithms_ZeroRCounts* p;
        ~Guard() { datamunge_algorithms_ZeroRCounts_free(p); }
    } guard{&c};
    dstruct::DataFrame out;
    out.add_column("class", column(c.class_values, c.rows));
    out.add_column("count", column(c.count, c.rows));
    out.add_column("proportion", column(c.proportion, c.rows));
    return out;
}
dstruct::DataFrame zero_r_confusion(const ZeroRModel& model, const dstruct::DataFrame& frame, const std::string& response) {
    const auto cm = c_model(model);
    datamunge_algorithms_ZeroRConfusion c{};
    if (model.total == 0 || frame.nrows() == 0)  // reported before the column lookup
        base::check(datamunge_algorithms_zero_r_confusion(&cm, nullptr, nullptr, frame.nrows(), &c));
    const auto& col = response_column(frame, response);
    base::check(datamunge_algorithms_zero_r_confusion(&cm, col.values().data(), col.validity().data(), frame.nrows(), &c));
    struct Guard {
        datamunge_algorithms_ZeroRConfusion* p;
        ~Guard() { datamunge_algorithms_ZeroRConfusion_free(p); }
    } guard{&c};
    dstruct::DataFrame out;
    out.add_column("class", column(c.class_values, c.rows)); out.add_column("support", column(c.support, c.rows));
    out.add_column("predicted", column(c.predicted, c.rows));
    out.add_column("true_positive", column(c.true_positive, c.rows)); out.add_column("recall", column(c.recall, c.rows));
    out.add_column("precision", column(c.precision, c.rows));
    return out;
}
dstruct::DataFrame zero_r_evaluate(const ZeroRModel& model, const dstruct::DataFrame& frame, const std::string& response) {
    const auto cm = c_model(model);
    datamunge_algorithms_ZeroREvaluation e{};
    if (model.total == 0 || frame.nrows() == 0)  // reported before the column lookup
        base::check(datamunge_algorithms_zero_r_evaluate(&cm, nullptr, nullptr, frame.nrows(), &e));
    const auto& col = response_column(frame, response);
    base::check(datamunge_algorithms_zero_r_evaluate(&cm, col.values().data(), col.validity().data(), frame.nrows(), &e));
    dstruct::DataFrame out;
    out.add_column("prediction", std::vector<double>{e.prediction});
    out.add_column("training_rows", std::vector<double>{e.training_rows});
    out.add_column("training_accuracy", std::vector<double>{e.training_accuracy});
    out.add_column("evaluated_rows", std::vector<double>{e.evaluated_rows});
    out.add_column("observed_classes", std::vector<double>{e.observed_classes});
    out.add_column("accuracy", std::vector<double>{e.accuracy});
    out.add_column("balanced_accuracy", std::vector<double>{e.balanced_accuracy});
    return out;
}
} // namespace datamunge::algorithms
