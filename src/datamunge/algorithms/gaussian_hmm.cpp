/// @file gaussian_hmm.cpp
/// @brief Gaussian-emission HMM fitting and decoding, and discrete HMM sampling (wrapper over
///        datamunge/algorithms/gaussian_hmm.h).

#include <datamunge/algorithms/gaussian_hmm.h>
#include <datamunge/algorithms/gaussian_hmm.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>

namespace datamunge::algorithms {

namespace {

/// @brief Throws unless the model is K-state consistent (shape checks of the nested vectors).
void check_model(const GaussianHmm& m) {
    const std::size_t K = m.initial.size();
    if (K == 0 || m.transition.size() != K || m.mean.size() != K || m.sd.size() != K)
        throw std::invalid_argument("GaussianHmm: inconsistent sizes");
    for (const auto& row : m.transition)
        if (row.size() != K) throw std::invalid_argument("GaussianHmm: transition must be K x K");
}

/// @brief Flat row-major copy of a validated model, viewed as a C model.
struct FlatModel {
    std::vector<double>              initial, transition, mean, sd;
    datamunge_algorithms_GaussianHmm c{};
    explicit FlatModel(const GaussianHmm& m)
        : initial(m.initial), mean(m.mean), sd(m.sd) {
        transition.reserve(initial.size() * initial.size());
        for (const auto& row : m.transition) transition.insert(transition.end(), row.begin(), row.end());
        c = {initial.size(), initial.data(), transition.data(), mean.data(), sd.data()};
    }
};

/// @brief Owned C++ copy of a C model.
GaussianHmm to_cpp(const datamunge_algorithms_GaussianHmm& c) {
    const std::size_t K = c.states;
    GaussianHmm       m;
    m.initial.assign(c.initial, c.initial + K);
    m.transition.reserve(K);
    for (std::size_t i = 0; i < K; ++i) m.transition.emplace_back(c.transition + i * K, c.transition + (i + 1) * K);
    m.mean.assign(c.mean, c.mean + K);
    m.sd.assign(c.sd, c.sd + K);
    return m;
}

/// @brief Borrowed row view of a discrete HMM.
struct ModelView {
    std::vector<const double*>             transition, emission;
    std::vector<std::size_t>               transition_widths, emission_widths;
    datamunge_algorithms_HiddenMarkovModel c{};
    explicit ModelView(const HiddenMarkovModel& h) {
        for (const auto& r : h.transition) {
            transition.push_back(r.data());
            transition_widths.push_back(r.size());
        }
        for (const auto& r : h.emission) {
            emission.push_back(r.data());
            emission_widths.push_back(r.size());
        }
        c = {h.initial.data(),  h.initial.size(), transition.data(),     transition_widths.data(),
             transition.size(), emission.data(),  emission_widths.data(), emission.size()};
    }
};

}  // namespace

GaussianHmm gaussian_hmm_initial(const std::vector<double>& x, std::size_t K) {
    datamunge_algorithms_GaussianHmm c{};
    base::check(datamunge_algorithms_gaussian_hmm_initial(x.data(), x.size(), K, &c));
    base::Handle<datamunge_algorithms_GaussianHmm, datamunge_algorithms_GaussianHmm_free> owned(&c);
    return to_cpp(c);
}

std::vector<std::vector<double>> gaussian_hmm_posteriors(const GaussianHmm& model, const std::vector<double>& x,
                                                         double* log_likelihood) {
    check_model(model);
    const FlatModel     m(model);
    const std::size_t   K = model.initial.size();
    std::vector<double> flat(x.size() * K);
    double              ll = 0.0;
    base::check(datamunge_algorithms_gaussian_hmm_posteriors(&m.c, x.data(), x.size(), flat.data(), &ll));
    std::vector<std::vector<double>> g;
    g.reserve(x.size());
    for (std::size_t t = 0; t < x.size(); ++t) g.emplace_back(flat.begin() + t * K, flat.begin() + (t + 1) * K);
    if (log_likelihood) *log_likelihood = ll;
    return g;
}

GaussianHmmFit baum_welch_gaussian(const std::vector<double>& x, GaussianHmm initial, const GaussianHmmOptions& options) {
    check_model(initial);
    const FlatModel                               m(initial);
    const datamunge_algorithms_GaussianHmmOptions o{options.max_iterations, options.tolerance, options.min_sd,
                                                    options.independent};
    datamunge_algorithms_GaussianHmmFit c{};
    base::check(datamunge_algorithms_baum_welch_gaussian(x.data(), x.size(), &m.c, &o, &c));
    base::Handle<datamunge_algorithms_GaussianHmmFit, datamunge_algorithms_GaussianHmmFit_free> owned(&c);
    GaussianHmmFit fit;
    fit.model = to_cpp(c.model);
    fit.log_likelihood_history.assign(c.log_likelihood_history, c.log_likelihood_history + c.history_count);
    fit.log_likelihood = c.log_likelihood;
    fit.iterations     = c.iterations;
    fit.parameters     = c.parameters;
    return fit;
}

std::vector<std::size_t> gaussian_hmm_viterbi(const GaussianHmm& model, const std::vector<double>& x) {
    check_model(model);
    const FlatModel          m(model);
    std::vector<std::size_t> path(x.size());
    base::check(datamunge_algorithms_gaussian_hmm_viterbi(&m.c, x.data(), x.size(), path.data()));
    return path;
}

HmmSample sample_hmm(const HiddenMarkovModel& model, std::size_t T, std::uint64_t seed) {
    const ModelView                v(model);
    datamunge_algorithms_HmmSample c{};
    base::check(datamunge_algorithms_sample_hmm(&v.c, T, seed, &c));
    base::Handle<datamunge_algorithms_HmmSample, datamunge_algorithms_HmmSample_free> owned(&c);
    HmmSample s;
    s.states.assign(c.states, c.states + c.size);
    s.observations.assign(c.observations, c.observations + c.size);
    return s;
}

}  // namespace datamunge::algorithms
