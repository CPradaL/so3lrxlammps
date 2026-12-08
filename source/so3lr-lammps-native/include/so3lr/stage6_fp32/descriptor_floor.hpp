#pragma once
#include "so3lr/native_model.hpp"
#include <Kokkos_Core.hpp>
#include <cmath>
#include <stdexcept>

namespace so3lr::stage6_fp32 {
// Public SI S5. Only radial descriptors use the mapped distance.
struct DescriptorDistance { float value, derivative; };
KOKKOS_INLINE_FUNCTION DescriptorDistance descriptor_distance(float r,float minimum,float width) {
  const float off=minimum+width;
  if(r>=off)return {r,1.f};
  const float t=Kokkos::tanh((off-r)/width);
  return {off-width*t,1.f-t*t};
}

class DescriptorFloorPolicy {
 public:
  explicit DescriptorFloorPolicy(const NativeModel& model) {
    const auto& arch=model.manifest().at("architecture").object();
    const auto it=arch.find("descriptor_distance_policy");
    if(it==arch.end()||it->second.string()=="none")return;
    if(it->second.string()!="nlh_tanh_v1")throw std::runtime_error("unsupported descriptor_distance_policy");
    width_=arch.at("descriptor_floor_width_angstrom").number();
    if(width_!=.05f||arch.at("descriptor_floor_energy_ev").number()!=5.f)
      throw std::runtime_error("unsupported descriptor-floor width/energy");
    const auto& tensor=model.tensor("geometry.descriptor_floor_reference_angstrom");
    if(tensor.dtype!="float64"||tensor.shape!=std::vector<std::size_t>{92,92})
      throw std::runtime_error("descriptor-floor table must be float64 [92,92]");
    minima_=Kokkos::View<float*>("descriptor_floor_minima",92*92);
    auto host=Kokkos::create_mirror_view(minima_);
    for(std::size_t i=0;i<92*92;++i){
      const float x=model.float64(tensor,i);
      if(!std::isfinite(x)||x<=0||x>1.5f)throw std::runtime_error("invalid descriptor-floor table");
      host(i)=x;
    }
    Kokkos::deep_copy(minima_,host);
  }
  bool enabled()const{return minima_.extent(0)!=0;}
  void prepare(const Kokkos::View<std::int64_t*>& z,const Kokkos::View<float*>& r,
               const Kokkos::View<std::size_t*>& s,const Kokkos::View<std::size_t*>& t,
               Kokkos::View<float*>& mapped,Kokkos::View<float*>& slope)const{
    if(!enabled()){mapped={};slope={};return;}
    if(z.extent(0)==0||s.extent(0)!=r.extent(0)||t.extent(0)!=r.extent(0))
      throw std::runtime_error("descriptor floor requires atomic numbers and matching edges");
    const auto nodes=z.extent(0),edges=r.extent(0);
    int bad=0;
    Kokkos::parallel_reduce("descriptor_floor_input_guard",Kokkos::RangePolicy<>(0,edges),
      KOKKOS_LAMBDA(std::size_t e,int& count){
        if(s(e)>=nodes||t(e)>=nodes){++count;return;}
        if(z(s(e))<1||z(s(e))>92||z(t(e))<1||z(t(e))>92||!(r(e)>0.f)||!Kokkos::isfinite(r(e)))++count;
      },bad);
    if(bad)throw std::runtime_error("descriptor floor: invalid distance/index or atomic number outside 1..92");
    if(mapped.extent(0)!=edges)mapped=Kokkos::View<float*>("descriptor_distances",edges);
    if(slope.extent(0)!=edges)slope=Kokkos::View<float*>("descriptor_derivatives",edges);
    const auto table=minima_,d=mapped,g=slope;const float width=width_;
    Kokkos::parallel_for("descriptor_floor_prepare",Kokkos::RangePolicy<>(0,edges),KOKKOS_LAMBDA(std::size_t e){
      const auto a=z(s(e))-1,b=z(t(e))-1;
      const auto lo=a<b?a:b,hi=a<b?b:a;
      const auto x=descriptor_distance(r(e),table(lo*92+hi),width);
      d(e)=x.value;g(e)=x.derivative;
    });
  }
 private:
  Kokkos::View<float*> minima_;
  float width_=0.f;
};
} // namespace so3lr::stage6_fp32
