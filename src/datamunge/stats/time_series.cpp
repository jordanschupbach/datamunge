/// @file time_series.cpp
/// @brief Time-series building blocks (wrappers over the C API in time_series.h).

#include <datamunge/stats/time_series.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/time_series.h>

#include <cstring>
#include <new>

namespace datamunge::stats {

/// @brief Conversions of library-allocated C arrays and the forecaster trampoline.
namespace {

/// @brief Frees a library-allocated array on scope exit.
struct Owned {
    double* p = nullptr; ///< The array (or null).
    ~Owned() { datamunge_free(p); }
};

/// @brief Copies @p n values of a library-allocated array into a vector.
std::vector<double> take(const Owned& a, std::size_t n) { return std::vector<double>(a.p, a.p + n); }

/// @brief Calls the C++ forecaster and hands its values to C.
datamunge_status forecast_trampoline(const double* history, std::size_t length, std::size_t horizon,
                                     double** forecast, std::size_t* forecast_count, void* userdata) {
    return base::guard([&]() -> datamunge_status {
        const auto& f = *static_cast<const Forecaster*>(userdata);
        const auto values = f(std::vector<double>(history, history + length), horizon);
        double* copy = nullptr;
        if (!values.empty()) {
            copy = static_cast<double*>(datamunge_alloc(values.size() * sizeof(double)));
            if (!copy)
                throw std::bad_alloc();
            std::memcpy(copy, values.data(), values.size() * sizeof(double));
        }
        *forecast = copy;
        *forecast_count = values.size();
        return DATAMUNGE_OK;
    });
}

} // namespace

std::vector<double> difference(const std::vector<double>& x, std::size_t lag, std::size_t differences) {
    Owned out;
    std::size_t count = 0;
    base::check(datamunge_stats_difference(x.data(), x.size(), lag, differences, &out.p, &count));
    return take(out, count);
}

std::vector<double> acf(const std::vector<double>& x, std::size_t max_lag) {
    Owned out;
    base::check(datamunge_stats_acf(x.data(), x.size(), max_lag, &out.p));
    return take(out, max_lag + 1);
}

std::vector<double> pacf(const std::vector<double>& x, std::size_t max_lag) {
    Owned out;
    base::check(datamunge_stats_pacf(x.data(), x.size(), max_lag, &out.p));
    return take(out, max_lag);
}

std::vector<double> yule_walker(const std::vector<double>& x, std::size_t order) {
    Owned out;
    base::check(datamunge_stats_yule_walker(x.data(), x.size(), order, &out.p));
    return take(out, order);
}

std::vector<double> ccf(const std::vector<double>& x, const std::vector<double>& y, std::size_t max_lag) {
    Owned out;
    base::check(datamunge_stats_ccf(x.data(), y.data(), x.size(), y.size(), max_lag, &out.p));
    return take(out, 2 * max_lag + 1);
}

std::vector<double> arma_acf(const std::vector<double>& ar, const std::vector<double>& ma, std::size_t max_lag) {
    Owned out;
    base::check(datamunge_stats_arma_acf(ar.data(), ar.size(), ma.data(), ma.size(), max_lag, &out.p));
    return take(out, max_lag + 1);
}

HypothesisTestResult ljung_box_test(const std::vector<double>& residuals, std::size_t lag, std::size_t fitdf) {
    datamunge_stats_HypothesisTestResult r = datamunge_stats_HypothesisTestResult_init();
    base::check(datamunge_stats_ljung_box_test(residuals.data(), residuals.size(), lag, fitdf, &r));
    HypothesisTestResult out;
    out.statistic = r.statistic;
    out.parameter1 = r.parameter1;
    out.p_value = r.p_value;
    datamunge_stats_HypothesisTestResult_clear(&r);
    return out;
}

std::vector<std::vector<double>> rolling_origin_errors(const std::vector<double>& y, const Forecaster& forecaster,
                                                       std::size_t initial, std::size_t horizon, std::size_t step) {
    Owned table;
    std::size_t rows = 0;
    base::check(datamunge_stats_rolling_origin_errors(y.data(), y.size(), forecaster ? forecast_trampoline : nullptr,
                                                      const_cast<Forecaster*>(&forecaster), initial, horizon, step,
                                                      &table.p, &rows));
    std::vector<std::vector<double>> out;
    out.reserve(rows);
    for (std::size_t r = 0; r < rows; ++r)
        out.emplace_back(table.p + r * horizon, table.p + (r + 1) * horizon);
    return out;
}

}  // namespace datamunge::stats
