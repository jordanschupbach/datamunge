/// @file tooth_growth.cpp
/// @brief DataFrame adapter for the native guinea pig tooth growth columns.
#include <datamunge/datasets/datasets.hpp>
#include <datamunge/datasets/tooth_growth.h>

namespace datamunge::datasets {

dstruct::DataFrame tooth_growth() {
  const auto data = datamunge_datasets_tooth_growth_data();
  dstruct::DataFrame frame;
  frame.add_column("len", std::vector<double>(data.length, data.length + data.rows));
  frame.add_column("supp", std::vector<std::string>(data.supplement, data.supplement + data.rows));
  frame.add_column("dose", std::vector<double>(data.dose, data.dose + data.rows));
  return frame;
}

} // namespace datamunge::datasets
