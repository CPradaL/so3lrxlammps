#pragma once

#include <Kokkos_Core.hpp>
#include <cstddef>
#include <stdexcept>

namespace so3lr::stage6_fp32 {

// Explicit conversion at the SR boundary, on the same execution space as
// the operator chain. This also works when the selected extent is zero.
template <class Destination, class Source>
void cast_device(const Kokkos::View<Destination *> &destination,
                 const Kokkos::View<Source *> &source) {
  if (destination.extent(0) != source.extent(0))
    throw std::runtime_error("SO3LR precision boundary shape mismatch");
  Kokkos::parallel_for(
      "so3lr_stage6_sr_cast", Kokkos::RangePolicy<>(0, source.extent(0)),
      KOKKOS_LAMBDA(const std::size_t i) {
        destination(i) = static_cast<Destination>(source(i));
      });
}

}  // namespace so3lr::stage6_fp32
