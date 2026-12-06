/// @file msm_plots.cpp
/// @brief C++ layout for the native marginal structural model panels.
#include <datamunge/causal/msm_plots.hpp>
#include <datamunge/causal/msm_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::causal {

graphics::RLayout plot_msm(const std::vector<double>& weights, const std::vector<double>& time, const MsmFit& fit,
                          MsmFamily family, const std::vector<double>& dose_grid, const std::string& dose_label,
                          double confidence) {
    auto left = graphics::RPlot::create();
    auto right = graphics::RPlot::create();
    {
        graphics::detail::Builder weights_builder(left), dose_builder(right);
        base::check(datamunge_causal_plot_msm(weights_builder.c(), dose_builder.c(), base::cview(weights),
            base::cview(time), base::cview(fit.coefficients), base::cview(fit.covariance),
            static_cast<datamunge_causal_MsmFamily>(family), base::cview(dose_grid), base::text(dose_label), confidence));
    }
    auto layout = graphics::RLayout::create(1, 2);
    layout.add(left).add(right).size(1200, 440).fit_panels();
    return layout;
}

} // namespace datamunge::causal
