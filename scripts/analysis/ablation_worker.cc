// Offline, single-program paired mutation assay. See the Python runner.
#include "TPG.h"
#include "ActionWrappers.h"
#include "MountainCarContinuous.h"
#include "Pendulum.h"
#include "Acrobot.h"
#include <filesystem>
#include <memory>
#include <iomanip>

namespace fs = std::filesystem;
using Rates = std::array<double, 4>;
void require(bool ok, const std::string& message) {
   if (!ok) throw std::runtime_error(message);
}
std::string read(const fs::path& path) {
   std::ifstream in(path); require(bool(in), "Cannot read " + path.string());
   return {std::istreambuf_iterator<char>(in), {}};
}
void configure(TPG& tpg, const std::string& config, int seed) {
   std::vector<std::string> args = {"ablation", "parameters_file=" + config,
       "seed_tpg=" + std::to_string(seed), "animate=0"};
   std::vector<char*> pointers; for (auto& a : args) pointers.push_back(a.data());
   tpg.SetParams(pointers.size(), pointers.data());

   tpg.state_["n_task"] = 1; tpg.state_["active_task"] = 0;
   tpg.state_["phase"] = _TRAIN_PHASE;
   tpg.params_["n_point_aux_double"] = 3;
   tpg.params_["n_point_aux_int"] = 4;
   tpg.n_input_ = {std::stoi(tpg.GetParam<std::string>("n_input"))};
   require(tpg.GetParam<int>("self_modifying") == 1, "Runtime-modified config required");
   require(
           tpg.GetParam<int>("dynamic_lgp") == 0 &&
           tpg.GetParam<int>("hebb_learning") == 0, "Only atomic control supported");
}
std::unique_ptr<ClassicControlEnv> environment(TPG& tpg) {
   const auto name = tpg.GetParam<std::string>("active_tasks");
   if (name == "MountainCarContinuous")
      return std::make_unique<MountainCarContinuous>(tpg.GetParam<int>("mountaincar_continuous_max_timesteps"));
   if (name == "Pendulum") return std::make_unique<Pendulum>(tpg.GetParam<int>("pendulum_max_timesteps"));
   if (name == "Acrobot") return std::make_unique<Acrobot>(tpg.GetParam<int>("acrobot_max_timesteps"));
#ifdef WITH_REACHER
   if (name == "Mujoco_Reacher_v4") return nullptr;
#endif
   throw std::runtime_error("Unsupported environment: " + name);
}
#ifdef WITH_REACHER
#include <GLFW/glfw3.h>
#include <Mujoco_Reacher_v4.h>
#endif

// One atomic program per team. Use the training episode sequence and carry
// working mutation registers across episodes within this child only.
struct Assay {
   TPG& t;
   std::unique_ptr<ClassicControlEnv> control;
#ifdef WITH_REACHER
   std::unique_ptr<Mujoco_Reacher_v4> reacher;
#endif
   explicit Assay(TPG& ctx): t(ctx), control(environment(ctx)) {
#ifdef WITH_REACHER
      if (!control) reacher = std::make_unique<Mujoco_Reacher_v4>(t.params_);
#endif
   }
   double score(RegisterMachine& p) {
      p.matrix_modulation = t.GetParam<int>("matrix_modulation");
      p.SeedSelfModifyingWorkingFromConstants(t.params_);
      p.MarkIntrons(t.params_, p.n_memories_);
      double total = 0;
      for (int ep = 0; ep < 20; ++ep) {
         auto e = t.InitEvalData();
         e.program_out = &p;
         e.episode = ep;
         state obs(t.n_input_[0]);
         e.obs = &obs;
         std::mt19937 rng(ep * 42);
         team::InitProgramMemory(&p, t.params_);
         if (control) {
            e.task = control.get();
            control->Reset(rng);
         }
#ifdef WITH_REACHER
         else {
            e.task = reacher.get();
            reacher->reset(rng, e.episode);
         }
#endif
         double reward = 0;
         for (;;) {
            if (control && control->Terminal()) break;
#ifdef WITH_REACHER
            if (reacher && reacher->terminal()) break;
#endif
            obs.Set(e.task->GetObsVec(e.partially_observable));
            e.instruction_count = 0;
            p.Run(e, e.timestep, 1, e.verbose);
            if (control) {
               reward += control->Update(WrapDiscreteAction(e), WrapContinuousAction(e), rng).r1;
               ++e.n_prediction;
            }
#ifdef WITH_REACHER
            else {
               auto actions = WrapScalarActionsMujoco(e);
               reward += reacher->sim_step(actions).r1;
            }
#endif
            ++e.n_prediction;
            ++e.timestep;
         }
         total += reward;
      }
      require(std::isfinite(total), "Nonfinite return");
      return total / 20;
   }
};

int main(int argc, char** argv) try {
   require(argc == 9, "config checkpoint seed generation parents repetitions rng output");
   TPG t;
   int seed = std::stoi(argv[3]), gen = std::stoi(argv[4]);
   int limit = std::stoi(argv[5]), reps = std::stoi(argv[6]);
   configure(t, argv[1], seed);
   require(t.GetParam<int>("n_mutation_passes")==1 &&
           !t.GetParam<int>("reset_self_modifying_before_mutation") &&
           !t.GetParam<int>("reset_self_modifying_per_episode"), "Unexpected rate configuration");
   auto data = read(argv[2]);
   require(data.starts_with("seed_tpg:"+std::to_string(seed)+"\n") &&
           data.find("\nt:"+std::to_string(gen)+"\n")!=std::string::npos, "Checkpoint metadata mismatch");
   t.ReadCheckpoint(gen, 0, true, data);
   t.state_["t_current"] = gen;
   auto teams = t.GetRootTeamsInVec();
   require(teams.size()==size_t(t.GetParam<int>("n_root")), "Incomplete population");
   std::sort(teams.begin(), teams.end(), [](team* a, team* b){return a->id_<b->id_;});
   std::set<long> saved;
   std::istringstream lines(data);
   for (std::string line; std::getline(lines,line);)
      if (line.starts_with("self_modifying_state:")) saved.insert(std::stol(line.substr(21)));
   Assay assay(t);
   std::ofstream out(argv[8]);
   out.exceptions(std::ios::badbit | std::ios::failbit);
   out << std::setprecision(17) << "seed,generation,team,parent,rep,operator,rate,mask,eligible,on,off,delta\n";
   const char* names[] = {"swap","delete","insert","point"};
   std::mt19937 draws(std::stoul(argv[7]));
   int count = 0;
   for (auto tm : teams) {
      if (limit && count++ >= limit) break;
      auto parent = tm->members_.front();
      require(tm->members_.size()==1 && parent->action_<0 && saved.count(parent->id_) &&
              parent->mutation_rate_genome_.genes.empty(), "Missing atomic runtime parent");
      for (int rep=0; rep<reps; ++rep) {
         unsigned clone_seed = draws();
         std::array<unsigned,6> streams;
         for (auto& s:streams) s=draws();
         Rates rates;
         int mask=0;
         double baseline=0;
         for (int k=-1; k<4; ++k) {
            t.rngs_[TPG_SEED].seed(clone_seed);
            std::unique_ptr<RegisterMachine> child(t.CloneProgram(parent));
            if (k==-1) {
               rates=child->MutationProbabilities(t.params_);
               for (int i=0;i<4;++i)
                  if (std::bernoulli_distribution(rates[i])(draws)) mask |= 1<<i;
            }
            int n=parent->instructions_.size(), max_size=t.GetParam<int>("max_prog_size");
            int after_delete=n-(n>1 && (mask&2));
            int after_add=after_delete+(after_delete<max_size && (mask&4));
            bool eligible=k==0 ? after_add>1 : k==1 ? n>1 : k==2 ? after_delete<max_size : true;
            if (k>=0) {
               out<<seed<<','<<gen<<','<<tm->id_<<','<<parent->id_<<','<<rep<<','<<names[k]
                  <<','<<rates[k]<<','<<mask<<','<<eligible<<',';
               if (!eligible) { out<<",,\n"; continue; }
            }
            int bits=k<0 ? mask : mask^(1<<k);
            Rates forced;
            for (int i=0;i<4;++i) forced[i]=(bits>>i)&1;
            child->Mutate(t.params_,t.state_,t.rngs_[TPG_SEED],t._ops,&forced,&streams);
            double value=assay.score(*child);
            if (k<0) {baseline=value; continue;}
            double on=value, off=baseline;
            if (mask&(1<<k)) std::swap(on,off);
            out<<on<<','<<off<<','<<on-off<<'\n';
         }
      }
   }
   out.close();
} catch (const std::exception& e) {
   std::cerr<<e.what()<<std::endl;
   return 1;
}
