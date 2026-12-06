/// @file signals.cpp
/// @brief Report command adapter for native signal preparation.
#ifdef DATAMUNGE_ENABLE_DATA_ASSETS
#include "preparation.hpp"
#include "preparation_impl.h"

#include <cstdio>

int datamunge::datasets::detail::prepare_signals(int argc, char** argv) {
  const auto status = datamunge_datasets_prepare_signals(argc == 3 ? argv[1] : nullptr,
                                                        argc == 3 ? argv[2] : nullptr);
  if (status == DATAMUNGE_OK) return 0;
  std::fprintf(stderr, "%s\n", datamunge_last_error());
  return 1;
}
#endif
