#pragma once
#include "real_response_layout.hpp"
#include <mpi.h>

namespace so3lr::thermal {

inline std::vector<double> reduce_real_response(const double* partial,
    const RealResponseLayout& layout, int rank, MPI_Comm world)
{
  std::vector<double> owned(layout.receive_counts.at(rank));
  if (layout.receive_counts.size() == 1) {
    for (std::size_t i = 0; i < owned.size(); ++i) owned[i] = partial[i];
  } else {
    // A zero-count rank participates and provides a valid recvbuf address.
    double unused = 0.;
    auto* receive = owned.empty() ? &unused : owned.data();
    if (MPI_Reduce_scatter(partial, receive, layout.receive_counts.data(),
            MPI_DOUBLE, MPI_SUM, world) != MPI_SUCCESS)
      throw std::runtime_error("reduce real head response to owners");
  }
  return owned;
}

} // namespace so3lr::thermal
