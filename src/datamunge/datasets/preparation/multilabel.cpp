/// @file multilabel.cpp
/// @brief C++ report command adapter for native COCO128 preparation.
#ifdef DATAMUNGE_ENABLE_DATA_ASSETS
#include "preparation.hpp"
#include "preparation_impl.h"

#include <cstdio>

int datamunge::datasets::detail::prepare_multilabel(int argc, char** argv) {
  const auto status = datamunge_datasets_prepare_multilabel(argc == 2 ? argv[1] : nullptr);
  if (status == DATAMUNGE_OK) return 0;
  std::fprintf(stderr, "%s\n", datamunge_last_error());
  return 1;
}
#endif
