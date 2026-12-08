#include "so3lr/thermal/current_api.hpp"
#include "so3lr/thermal/correction_math.hpp"
#include "so3lr/thermal/head_work_math.hpp"
#include "so3lr/thermal/live_graph.hpp"
#include "so3lr/thermal/real_pair.hpp"

#include <iostream>

int main() {
  try {
    const std::array<double,3> box{31.14836141463769,31.14836141463769,31.14836141463769};
    const std::vector<double> coordinates{0.1,1.,1.,30.9,1.,1.,8.8,1.,1.,11.2,1.,1.};
    const std::vector<std::int64_t> species{8,1,1,8};
    const auto g=thermal28::build_graph(coordinates,species,box,false,{},-1,0,true,false,4.5,10.);
    const auto frozen=thermal28::build_graph(coordinates,species,box,false,{},-1,0,false,false,4.5,10.);
    if(g.images!=frozen.images||g.S!=frozen.S||g.T!=frozen.T||g.LS!=frozen.LS||g.LT!=frozen.LT||
       g.depth!=frozen.depth||g.lr_edges!=8)throw std::runtime_error("current cutoff/image membership");
    for(const auto cutoff:{10.,12.}){
      const auto test=[&](double r){return real27::dispersion(r,0.9,1.1,1.2,0.8,4.,5.,6.,7.,2.,cutoff-2.,cutoff);};
      for(double r:{2.1,cutoff-2.1,cutoff-1.,cutoff-0.1}){
        const double fd=(test(r+1e-5).v-test(r-1e-5).v)/2e-5;
        if(std::abs(fd-test(r).d[0])>1e-8)throw std::runtime_error("dispersion radial derivative");
      }
      if(test(cutoff).v!=0.||test(cutoff).d[0]!=0.)throw std::runtime_error("dispersion cutoff continuity");
    }
    const auto e4=thermal25::coefficients(0,1000.,4.),e2=thermal25::coefficients(0,1000.,2.);
    if(e2.self!=2.*e4.self||e2.beta!=0.)throw std::runtime_error("electrostatic self term smearing");
    const std::vector<double> pos{1.,2.,3.,4.,5.,6.},moment{10.,11.,12.,13.,14.,15.},chain{.5,2.};
    const auto current=thermal25::split_current_seeds(pos,{2.,-1.},moment,chain,2);
    const std::vector<double> expected{2.,-1.,2.,-4.,4.,-5.,6.,-6.,5.,26.,5.5,28.,6.,30.};
    if(current!=expected)throw std::runtime_error("current mesh seven-row head seeds");
    auto expected_weighted=expected;
    expected_weighted.insert(expected_weighted.end(),{3.,4.});
    const auto weighted=thermal25::split_seeds(pos,{2.,-1.,0.,0.,0.,0.,0.,0.,3.,4.},moment,chain,2);
    if(weighted!=expected_weighted)throw std::runtime_error("legacy weighted mesh head seeds");
    std::cout<<"SO3LR_THERMAL_HOST=PASS\n";
  } catch(const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
  }
}
