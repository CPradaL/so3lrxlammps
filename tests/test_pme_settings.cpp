#include "so3lr/pme/settings.hpp"
#include "so3lr/pme/force_policy.hpp"
#include "so3lr/pme/active_pair_math.hpp"
#include "so3lr/pme/encoded_pair_math.hpp"
#include "so3lr/pme/sr_capacity.hpp"
#include <iostream>
#include <vector>
#include <limits>

void require(bool ok) { if (!ok) throw std::runtime_error("PME settings/contract test failed"); }
so3lr_pme::Settings parse(std::vector<std::string> tokens) {
  std::vector<char*> argv;
  for (auto &token : tokens) argv.push_back(token.data());
  return so3lr_pme::parse_settings(static_cast<int>(argv.size()), argv.data());
}
int main() {
  const auto d = parse({});
  require(d.mesh == std::array<int,3>{128,128,128} && d.electro_smearing == 4.0 &&
          d.dispersion_smearing == 2.0 && d.profile_every == 0 && !d.remove_net_force);
  require(parse({"remove_net_force", "yes"}).remove_net_force);
  require(!parse({"remove_net_force", "no"}).remove_net_force);
  // Each parse starts with raw forces, including after an earlier yes parse.
  require(!parse({}).remove_net_force);
  const auto mean = so3lr_pme::mean_model_force({6., -3., 12.}, 3);
  require(mean == std::array<double, 3>{2., -1., 4.});
  for (const auto count : {std::size_t(0), std::size_t(3)}) {
    bool rejected = false;
    try {
      so3lr_pme::mean_model_force({std::numeric_limits<double>::infinity(), 0., 0.}, count);
    } catch (const std::exception &) { rejected = true; }
    require(rejected);
  }
  const auto custom = parse({"mesh","64","128","256","smearing","3.5","2.5","profile","1000"});
  require(custom.mesh[0] == 64 && custom.mesh[2] == 256 && custom.electro_smearing == 3.5 &&
          custom.dispersion_smearing == 2.5 && custom.profile_every == 1000);
  require(custom.dispersion_grid() == custom.mesh && d.dispersion_grid() == d.mesh);
  const auto separate = parse({"dispersion_mesh","32","48","64","mesh","64","64","64"});
  require(separate.dispersion_grid() == std::array<int,3>{32,48,64});
  require(separate.mesh == std::array<int,3>{64,64,64});
  for (const std::vector<std::string> &bad : std::vector<std::vector<std::string>>{
      {"mesh","3","128","128"}, {"mesh","514","128","128"}, {"mesh","64"},
      {"mesh","128.0","128","128"}, {"profile","-1"}, {"profile","100junk"},
      {"dispersion_mesh","31","32","32"}, {"dispersion_mesh","32","32"},
      {"dispersion_mesh","32","32","32","dispersion_mesh","64","64","64"},
      {"profile","999999999999999999999999999"}, {"charge","1"}, {"0","1"},
      {"smearing","0","2"}, {"smearing","nan","2"}, {"smearing","inf","2"},
      {"profile","1","profile","2"}, {"smearing","4"},
      {"remove_net_force"}, {"remove_net_force","true"},
      {"remove_net_force","yes","remove_net_force","no"}}) {
    bool rejected = false;
    try { parse(bad); } catch (const std::exception &) { rejected = true; }
    require(rejected);
  }
  // Exact integer pair keys, including values not exactly representable as doubles.
  for (std::uint64_t n : {17ull,70000ull,4294967295ull}) {
    const std::uint64_t i=n-2,j=n-1;
    const auto pair=so3lr_pme::encoded::decode(i*n+j,n);
    require(pair.valid && pair.first==i && pair.second==j);
  }
  require(!so3lr_pme::encoded::decode(0,17).valid);
  require(so3lr_pme::active::inside_cutoff(29.,0.,0.,30.,30.,30.,12.));
  require(!so3lr_pme::active::inside_cutoff(13.,0.,0.,30.,30.,30.,12.));
  require(so3lr::workspace_policy::retained_sr_capacity(100,50,10)==100);
  std::cout << "SO3LR_PME_SETTINGS_AND_CONTRACTS=PASS\n";
}
