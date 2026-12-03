/// @file advi.cpp
/// @brief C++ API over the C implementation (datamunge/bayes/advi.h).

#include <datamunge/bayes/advi.h>
#include <datamunge/bayes/advi.hpp>

#include <datamunge/base/bridge.hpp>

#include <cstring>
#include <exception>

namespace datamunge::bayes {

/// @brief Implementation helpers local to this translation unit.
namespace {

/// @brief Error message marking a status produced by a throwing callback.
constexpr const char* kCallbackThrew = "advi: a callback threw a C++ exception";

/// @brief Callback context: the borrowed density, its last gradient and the last exception.
struct Context {
    optim::DifferentiableFunction* f = nullptr; ///< Borrowed density.
    std::vector<double> gradient;               ///< Storage published to C.
    std::exception_ptr pending;                 ///< Exception behind the latest callback failure.
};

/// @brief Runs a callback body, turning an exception into a status. A std::exception gives
///        DATAMUNGE_RUNTIME_ERROR (skipped by the step-size search, like the catch there);
///        any other exception gives DATAMUNGE_NO_MEMORY, which the C code always propagates.
/// @param c Context.
/// @param body Callback body.
/// @return The status.
template <class F>
datamunge_status run(Context& c, F&& body) noexcept {
    try {
        body();
        return DATAMUNGE_OK;
    } catch (const std::exception&) {
        c.pending = std::current_exception();
        return datamunge_error(DATAMUNGE_RUNTIME_ERROR, kCallbackThrew);
    } catch (...) {
        c.pending = std::current_exception();
        return datamunge_error(DATAMUNGE_NO_MEMORY, kCallbackThrew);
    }
}

/// @brief Log density trampoline.
/// @param self Context.
/// @param x Point.
/// @param n Dimension.
/// @param value Receives the density.
/// @return The status.
datamunge_status evaluate(void* self, const double* x, std::size_t n, double* value) {
    auto& c = *static_cast<Context*>(self);
    return run(c, [&] { *value = c.f->evaluate(std::vector<double>(x, x + n)); });
}

/// @brief Gradient trampoline.
/// @param self Context.
/// @param x Point.
/// @param n Dimension.
/// @param out Receives the gradient.
/// @param size Receives its length.
/// @return The status.
datamunge_status gradient(void* self, const double* x, std::size_t n, const double** out, std::size_t* size) {
    auto& c = *static_cast<Context*>(self);
    return run(c, [&] {
        c.gradient = c.f->gradient(std::vector<double>(x, x + n));
        *out = c.gradient.data();
        *size = c.gradient.size();
    });
}

} // namespace

AdviResult advi(optim::DifferentiableFunction& log_density, const std::vector<double>& initial,
                const AdviOptions& options) {
    Context context;
    context.f = &log_density;
    std::vector<datamunge_bayes_ParameterSupport> supports;
    supports.reserve(options.supports.size());
    for (const auto& s : options.supports)
        supports.push_back({static_cast<int>(s.kind), s.lower, s.upper});
    const datamunge_bayes_AdviOptions o{
        options.family == AdviFamily::mean_field ? DATAMUNGE_BAYES_ADVI_FAMILY_MEAN_FIELD
                                                 : DATAMUNGE_BAYES_ADVI_FAMILY_FULL_RANK,
        supports.data(), supports.size(), options.gradient_samples, options.elbo_samples, options.max_iterations,
        options.eval_every, options.tolerance, options.step_size, options.adapt_iterations, options.output_draws,
        options.seed};
    struct Owner {
        datamunge_bayes_AdviResult c{};
        ~Owner() { datamunge_bayes_AdviResult_free(&c); }
    } owner;
    const datamunge_status st =
        datamunge_bayes_advi({&context, evaluate, gradient}, initial.data(), initial.size(), &o, &owner.c);
    if (st != DATAMUNGE_OK && context.pending && std::strcmp(datamunge_last_error(), kCallbackThrew) == 0)
        std::rethrow_exception(context.pending);
    base::check(st);
    const auto& c = owner.c;
    const auto d = c.dim;
    AdviResult out;
    out.mean.assign(c.mean, c.mean + d);
    out.cholesky.assign(c.cholesky, c.cholesky + d * d);
    out.elbo = c.elbo;
    out.elbo_history.assign(c.elbo_history, c.elbo_history + c.elbo_count);
    out.step_size = c.step_size;
    out.iterations = c.iterations;
    out.converged = c.converged;
    out.draws.reserve(c.draw_count);
    for (std::size_t k = 0; k < c.draw_count; ++k)
        out.draws.emplace_back(c.draws + k * d, c.draws + (k + 1) * d);
    return out;
}

} // namespace datamunge::bayes
