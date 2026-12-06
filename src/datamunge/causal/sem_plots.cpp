/// @file sem_plots.cpp
/// @brief C++ binding for native structural equation path diagrams.

#include <datamunge/causal/sem_plots.h>
#include <datamunge/causal/sem_plots.hpp>

#include "sem_impl.hpp"
#include "../plot/detail/diagram.hpp"

namespace datamunge::causal {

graphics::Diagram plot_sem_path(const LinearSEM& sem, const std::vector<graphics::DiagramPoint>& positions,
                                const std::vector<std::string>& names, bool standardized) {
    const auto model = native_sem(sem);
    std::vector<datamunge_text> labels;
    labels.reserve(names.size());
    for (const auto& name : names) labels.push_back(base::text(name));
    datamunge_plot_Diagram* diagram = nullptr;
    base::check(datamunge_causal_plot_sem_path(&model, graphics::c_points(positions), positions.size(),
        labels.data(), labels.size(), standardized, &diagram));
    return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::causal
