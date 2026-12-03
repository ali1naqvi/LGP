// Offline, single-program classic-control mutation assay. See the Python runner.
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
std::string json(const std::string& value) {
   std::string out = "\"";
   for (char c : value) {
      if (c == '\n') out += "\\n";
      else if (c == '\r') out += "\\r";
      else if (c == '\t') out += "\\t";
      else { if (c == '"' || c == '\\') out += '\\'; out += c; }
   }
   return out + '"';
}
// Normalize incidental metadata and exclude runtime phenotype from genotype identity.
std::string genotype(RegisterMachine& p) {
   std::istringstream input(p.ToString(false));
   std::string line, result;
   while (std::getline(input, line)) {
      if (line.starts_with("self_modifying_state:")) continue;
      std::vector<std::string> fields; std::istringstream row(line); std::string field;
      while (std::getline(row, field, ':')) fields.push_back(field);
      if (fields.empty()) continue;
      if (fields[0] == "RegisterMachine") {
         fields[1] = fields[2] = fields[5] = "0";
         std::ostringstream lr, noise;
         lr << std::setprecision(17) << p.learning_rate_;
         noise << std::setprecision(17) << p.initial_heb_noise_;
         fields[7] = lr.str(); fields[8] = noise.str();
      } else if (fields[0] == "MemoryEigen") fields[1] = "0";
      for (size_t i = 0; i < fields.size(); ++i) result += (i ? ":" : "") + fields[i];
      result += '\n';
   }
   return result;
}
void configure(TPG& tpg, const std::string& config, int seed) {
   std::vector<std::string> args = {"neutrality", "parameters_file=" + config,
       "seed_tpg=" + std::to_string(seed), "animate=0"};
   std::vector<char*> pointers; for (auto& a : args) pointers.push_back(a.data());
   tpg.SetParams(pointers.size(), pointers.data());
   std::cout << "Configured " << config << std::endl;
   tpg.state_["n_task"] = 1; tpg.state_["active_task"] = 0;
   tpg.state_["phase"] = _TRAIN_PHASE;
   tpg.params_["n_point_aux_double"] = 3;
   tpg.params_["n_point_aux_int"] = 4;
   tpg.n_input_ = {std::stoi(tpg.GetParam<std::string>("n_input"))};
   require(tpg.GetParam<int>("self_modifying") == 1, "Runtime-modified config required");
   require(tpg.GetParam<int>("continuous_output") == 1 &&
           tpg.GetParam<int>("dynamic_lgp") == 0 &&
           tpg.GetParam<int>("hebb_learning") == 0, "Only atomic scalar control supported");
}
std::unique_ptr<ClassicControlEnv> environment(TPG& tpg) {
   const auto name = tpg.GetParam<std::string>("active_tasks");
   if (name == "MountainCarContinuous")
      return std::make_unique<MountainCarContinuous>(tpg.GetParam<int>("mountaincar_continuous_max_timesteps"));
   if (name == "Pendulum") return std::make_unique<Pendulum>(tpg.GetParam<int>("pendulum_max_timesteps"));
   if (name == "Acrobot") return std::make_unique<Acrobot>(tpg.GetParam<int>("acrobot_max_timesteps"));
   throw std::runtime_error("Unsupported environment: " + name);
}
struct Trace {
   double reward = 0;
   Rates mean{}, last{};
   std::vector<std::vector<double>> observations;
   std::vector<double> actions;
   std::vector<Rates> rates;
};
// Each episode is independent: initialize all memory from inherited constants.
// This intentionally differs from training's cross-episode state carryover.
Trace evaluate(TPG& tpg, RegisterMachine& original, unsigned seed,
               const Trace* probe = nullptr, bool preserve_instructions = false, bool actions_and_reward_only = false, bool reproduction_replay = false) {
   auto env = environment(tpg);
   std::mt19937 cloning(713), rng(seed);
   auto clone_state = tpg.state_;
   // The offspring constructor can remap decoy register operands. An isolated
   // edit assay must execute exactly the encoded parent or edited sequence.
   std::unique_ptr<RegisterMachine> instance;
   if (!reproduction_replay) instance = preserve_instructions
       ? std::make_unique<RegisterMachine>(original)
       : std::make_unique<RegisterMachine>(original, tpg.params_, clone_state, cloning);
   auto& p = reproduction_replay ? original : *instance;
   p.matrix_modulation = tpg.GetParam<int>("matrix_modulation") != 0;
   p.coordination_allowed = tpg.GetParam<int>("dynamic_lgp") != 0;
   if (reproduction_replay) {
      team::InitProgramMemory(&p, tpg.params_);
   } else {
      for (auto* memory : p.private_memory_)
         memory->working_memory_.assign(memory->const_memory_.begin(), memory->const_memory_.end());
      p.SeedSelfModifyingWorkingFromConstants(tpg.params_);
   }
   p.MarkIntrons(tpg.params_, p.n_memories_);
   auto eval = tpg.InitEvalData();
   eval.episode = 0;
   state observation(tpg.n_input_[0]); eval.obs = &observation;
   eval.task = env.get(); eval.program_out = &p;
   env->Reset(rng);
   Trace result;
   for (int step = 0; probe ? step < int(probe->observations.size()) : !env->Terminal(); ++step) {
      auto obs = probe ? probe->observations[step] : env->GetObsVec(eval.partially_observable);
      observation.Set(obs); eval.timestep = step; eval.n_prediction = step;
      eval.instruction_count = 0;
      p.Run(eval, eval.timestep, 1, eval.verbose);
      const double raw_action = WrapContinuousAction(eval);
      require(std::isfinite(raw_action), "Non-finite action; job retained for investigation");
      const double action = std::clamp(raw_action, env->MinActionContinuous(), env->MaxActionContinuous());
      if (actions_and_reward_only) {
         result.actions.push_back(action);
         result.reward += env->Update(WrapDiscreteAction(eval), raw_action, rng).r1;
         continue;
      }
      const auto rates = p.MutationProbabilities(tpg.params_);
      result.observations.push_back(obs); result.actions.push_back(action); result.rates.push_back(rates);
      for (int k = 0; k < 4; ++k) { require(std::isfinite(rates[k]), "Non-finite rate"); result.mean[k] += rates[k]; }
      result.last = rates;
      if (!probe) result.reward += env->Update(WrapDiscreteAction(eval), raw_action, rng).r1;
   }
   require(!result.actions.empty() && std::isfinite(result.reward), "Invalid evaluation");
   for (auto& rate : result.mean) rate /= result.actions.size();
   return result;
}
void write_rates(std::ostream& out, const Rates& rates) { for (auto r : rates) out << ',' << r; }

// One independent draw per eligible operator and sampled parent.
int isolated_actions(char** argv, int draws, bool pendulum, int offset = -1, int generation = 5000) {
   TPG context;
   int seed = std::stoi(argv[4]);
   configure(context, argv[2], seed);
   if (offset < 0) require(context.GetParam<std::string>("active_tasks") == (pendulum ? "Pendulum" : "MountainCarContinuous"), "Unexpected assay environment");
   context.ReadCheckpoint(generation, 0, true, read(argv[3]));
   auto teams = context.GetRootTeamsInVec();
   std::sort(teams.begin(), teams.end(), [](auto a, auto b){ return a->id_ < b->id_; });
   std::mt19937 rng(784123 + seed);
   std::shuffle(teams.begin(), teams.end(), rng);
   int count = std::stoi(argv[5]);
   int start = std::max(offset, 0);
   require(count > 0 && start + count <= int(teams.size()), "Invalid sample size");
   require(draws >= 1, "Expected positive offspring count");
   std::ofstream out(argv[6]);
   if (offset >= 0) {
      out << "operator,draw,matching_episodes,delta_fitness,rate_trace_id,behavior_id\n";
   } else {
      out << "seed,program,operator,matching_episodes,total_episodes,parent_rate"
          << (draws > 1 ? ",draw" : "")
          << (pendulum ? ",parent_mean_return,mutant_mean_return,delta_fitness" : "") << '\n';
   }
   out << std::setprecision(17);
   std::ofstream rate_file;
   if (offset >= 0) {
      rate_file.open(std::string(argv[6]) + ".rates");
      require(bool(rate_file), "Cannot open mutation rate output");
      rate_file << "rate_trace_id,swap_rate,delete_rate,insert_rate,point_rate,program,parent_mean_return,parent_checkpoint_swap,parent_checkpoint_delete,parent_checkpoint_insert,parent_checkpoint_point\n"
                << std::setprecision(17);
   }
   for (int i = start; i < start + count; ++i) {
      if (offset >= 0) {
         std::seed_seq edit_seed{784123, seed, i};
         rng.seed(edit_seed);
      }
      require(teams[i]->members_.size() == 1, "Expected single program");
      auto parent = *teams[i]->members_.begin();
      auto rates = parent->MutationProbabilities(context.params_);
      std::vector<Trace> baseline;
      for (unsigned ep = 1; ep <= 20; ++ep) baseline.push_back(evaluate(context, *parent, ep, nullptr, true, pendulum));
      double parent_mean = 0;
      for (auto& trace : baseline) parent_mean += trace.reward / 20;
      // Within one parent, constants and initial memory are identical. The
      // deterministic scalar interpreter runs only this ordered instruction list.
      auto signature = [&](RegisterMachine& program) {
         program.MarkIntrons(context.params_, program.n_memories_);
         std::string key;
         for (auto* ins : program.instructions_effective_) key += ins->ToString() + ":";
         return key;
      };
      std::map<Rates, size_t> rate_ids;
      auto rate_id = [&](RegisterMachine& program) {
         RegisterMachine replay(program);
         replay.SeedSelfModifyingWorkingFromConstants(context.params_);
         for (unsigned episode = 1; episode <= 20; ++episode)
            evaluate(context, replay, episode * 42, nullptr, true, true, true);
         const auto rates = replay.MutationProbabilities(context.params_);
         for (double rate : rates) require(std::isfinite(rate), "Non-finite mutation probability");
         auto [entry, inserted] = rate_ids.emplace(rates, rate_ids.size());
         const auto id = entry->second;
         if (inserted) {
            rate_file << id;
            write_rates(rate_file, rates);
            if (id == 0) {
               rate_file << ',' << parent->id_ << ',' << parent_mean;
               write_rates(rate_file, parent->MutationProbabilities(context.params_));
            } else {
               rate_file << ",,,,,,";
            }
            rate_file << '\n';
         }
         return id;
      };
      if (offset >= 0) rate_id(*parent);
      // IDs are local to a parent and shared across its four operators.
      using Behavior = std::vector<std::vector<double>>;
      std::map<Behavior, size_t> behaviors;
      if (offset >= 0) {
         Behavior reference;
         for (const auto& episode : baseline) reference.push_back(episode.actions);
         behaviors.emplace(std::move(reference), 0);
      }
      std::unordered_map<std::string, std::tuple<int,double,size_t,size_t>> cache;
      if (pendulum || offset >= 0) cache.emplace(signature(*parent), std::make_tuple(20, parent_mean, size_t{0}, size_t{0}));
      for (int replicate = 1; replicate <= draws; ++replicate) {
         for (int op = 0; op < 4; ++op) {
            RegisterMachine child(*parent);
            auto& code = child.instructions_;
            int n = code.size();
            auto draw = [&](int size){ return std::uniform_int_distribution<int>(0,size-1)(rng); };
            if ((op < 2 && n < 2) || (op == 2 && n >= context.GetParam<int>("max_prog_size"))) continue;
            int j = draw(n);
            const long long pairs = 1LL * n * (n - 1) / 2;
            if (offset >= 0 && op == 0 && pairs <= draws) {
               if (replicate > pairs) continue;
               int rank = replicate - 1, first = 0;
               while (rank >= n-first-1) { rank -= n-first-1; ++first; }
               std::swap(code[first], code[first+1+rank]);
            } else if (offset >= 0 && op == 1 && n <= draws) {
               if (replicate > n) continue;
               delete code[replicate-1];
               code.erase(code.begin()+replicate-1);
            } else if (op == 0) {
               int k = draw(n-1);
               std::swap(code[j], code[k + (k >= j)]);
            } else if (op == 1) {
               delete code[j];
               code.erase(code.begin()+j);
            } else if (op == 2) {
               auto ins = new instruction(context.params_, rng, child.n_memories_);
               ins->Mutate(true, context._ops, child.observation_buff_size_, rng);
               code.insert(code.begin()+draw(n+1),ins);
            } else code[j]->Mutate(false, context._ops, child.observation_buff_size_, rng);
            child.RepairDecoyOperands(rng);
            size_t trace_id = 0;
            size_t behavior_id = 0;
            int matches = 0;
            double mutant_mean = 0;
            auto key = (pendulum || offset >= 0) ? signature(child) : std::string{};
            auto cached = cache.find(key);
            if (cached != cache.end()) {
               std::tie(matches, mutant_mean, trace_id, behavior_id) = cached->second;
            } else {
               Behavior behavior;
               for (unsigned ep = 1; ep <= 20; ++ep) {
                  auto result = evaluate(context, child, ep, nullptr, true, pendulum);
                  matches += result.actions == baseline[ep-1].actions;
                  mutant_mean += result.reward / 20;
                  if (offset >= 0) {
                     behavior.push_back(std::move(result.actions));
                  }
               }
               if (offset >= 0) {
                  trace_id = rate_id(child);
                  behavior_id = behaviors.emplace(std::move(behavior), behaviors.size()).first->second;
               }
               if (pendulum || offset >= 0) cache.emplace(key, std::make_tuple(matches, mutant_mean, trace_id, behavior_id));
            }
            const char* names[] = {"swap","delete","insert","point"};
            if (offset >= 0) {
               out << names[op] << ',' << replicate << ',' << matches << ',' << mutant_mean - parent_mean
                   << ',' << trace_id << ',' << behavior_id;
            } else {
               out << seed << ',' << parent->id_ << ',' << names[op] << ',' << matches << ",20," << rates[op];
               if (draws > 1) out << ',' << replicate;
               if (pendulum) out << ',' << parent_mean << ',' << mutant_mean << ',' << mutant_mean - parent_mean;
            }
            out << '\n';
         }
      }
   }
   if (offset >= 0) {
      rate_file.close();
      require(bool(rate_file), "Cannot write mutation rates");
   }
   out.close();
   require(bool(out), "Cannot write results");
   return 0;
}

int main(int argc, char** argv) try {
   if ((argc == 9 || argc == 10) && std::string(argv[1]) == "stable-endpoint") return isolated_actions(argv, std::stoi(argv[7]), true, std::stoi(argv[8]), argc == 10 ? std::stoi(argv[9]) : 5000);
   if ((argc == 7 || argc == 8) && std::string(argv[1]) == "mountaincar-actions") return isolated_actions(argv, argc == 8 ? std::stoi(argv[7]) : 1, false);
   if (argc == 8 && std::string(argv[1]) == "pendulum-fitness") return isolated_actions(argv, std::stoi(argv[7]), true);
   require(argc == 12, "config checkpoint target_config_or_dash seed generation parents offspring episodes sampling_seed evaluation_seed mutation_seed");
   const int seed = std::stoi(argv[4]), generation = std::stoi(argv[5]);
   const int nparents = std::stoi(argv[6]), noffspring = std::stoi(argv[7]), nepisodes = std::stoi(argv[8]);
   require(nparents > 0 && noffspring > 0 && nepisodes > 0, "Counts must be positive");
   TPG source, target; configure(source, argv[1], seed);
   const std::string checkpoint = read(argv[2]);
   source.ReadCheckpoint(generation, 0, true, checkpoint);
   std::cout << "Restored checkpoint" << std::endl;
   source.state_["t_current"] = generation;
   std::vector<TPG*> contexts = {&source};
   if (std::string(argv[3]) != "-") { configure(target, argv[3], seed); contexts.push_back(&target); }
   auto teams = source.GetRootTeamsInVec();
   require(teams.size() == size_t(source.GetParam<int>("n_root")), "Checkpoint is not the full surviving population");
   std::sort(teams.begin(), teams.end(), [](team* a, team* b){ return a->id_ < b->id_; });
   require(teams.size() >= size_t(nparents), "Not enough elites");
   for (auto* tm : teams) require(tm->members_.size() == 1 && (*tm->members_.begin())->action_ < 0,
                                 "Expected one atomic program per elite");
   std::mt19937 sample(std::stoul(argv[9])); std::shuffle(teams.begin(), teams.end(), sample);
   teams.resize(nparents);
   std::mt19937 mutation_seeds(std::stoul(argv[11]));
   std::ofstream individuals("individuals.csv"), episodes("episodes.csv"), genomes("genomes.jsonl");
   individuals << std::setprecision(17); episodes << std::setprecision(17);
   individuals << "parent_index,team_id,parent_program_id,offspring,mutation_seed,genotype_changed,total,action_effective,mutation_only,introns,used_swap,used_delete,used_add,used_mutate\n";
   episodes << "parent_index,offspring,environment,episode,episode_seed,return,parent_return,delta_return,steps,mean_swap,mean_delete,mean_add,mean_mutate,final_swap,final_delete,final_add,final_mutate,probe_action_mae,probe_swap_mae,probe_delete_mae,probe_add_mae,probe_mutate_mae\n";
   for (int parent_index = 0; parent_index < nparents; ++parent_index) {
      auto* tm = teams[parent_index]; auto* parent = *tm->members_.begin();
      require(checkpoint.find("self_modifying_state:" + std::to_string(parent->id_) + ":") != std::string::npos,
              "Missing saved runtime rates for sampled parent");
      const auto parent_genome = genotype(*parent);
      const auto saved_rates = parent->MutationProbabilities(source.params_);
      require(parent->mutation_rate_genome_.genes.empty(), "Expected runtime rates, not strategy genes");
      std::cout << "Evaluating parent " << parent->id_ << std::endl;
      const auto initial_state = source.state_;
      std::vector<std::vector<Trace>> baseline(contexts.size());
      for (int offspring = -1; offspring < noffspring; ++offspring) {
         const unsigned mutation_seed = mutation_seeds();
         source.state_ = initial_state; source.rngs_[TPG_SEED].seed(mutation_seed);
         std::unique_ptr<RegisterMachine> child;
         RegisterMachine* individual = parent;
         Rates used = parent->MutationProbabilities(source.params_);
         if (offspring >= 0) {
            child.reset(source.CloneProgram(parent)); individual = child.get();
            if (source.HaveParam("reset_self_modifying_before_mutation") &&
                source.GetParam<int>("reset_self_modifying_before_mutation"))
               individual->SeedSelfModifyingWorkingFromConstants(source.params_);
            used = individual->MutationProbabilities(source.params_);
            source.ProgramMutator_Instructions(individual, POPULATION_ROLE_DEFAULT, tm->id_, parent->id_);
         }
         individual->MarkIntrons(source.params_, individual->n_memories_);
         const auto full = individual->instructions_effective_.size();
         const auto mutation_only = individual->n_self_modification_only_instructions_;
         const auto total = individual->instructions_.size();
         const auto canonical = genotype(*individual);
         individuals << parent_index << ',' << tm->id_ << ',' << parent->id_ << ',' << offspring << ','
                     << mutation_seed << ',' << (canonical != parent_genome) << ',' << total << ','
                     << full - mutation_only << ',' << mutation_only << ',' << total - full;
         write_rates(individuals, used); individuals << '\n';
         genomes << "{\"parent_index\":" << parent_index << ",\"offspring\":" << offspring
                 << ",\"genotype\":" << json(canonical) << "}\n";
         for (size_t c = 0; c < contexts.size(); ++c) {
            auto& context = *contexts[c];
            for (int episode = 0; episode < nepisodes; ++episode) {
               const unsigned episode_seed = std::stoul(argv[10]) + episode;
               auto trace = evaluate(context, *individual, episode_seed);
               if (offspring == -1) baseline[c].push_back(trace);
               const auto& reference = baseline[c][episode];
               double action_mae = 0; Rates rate_mae{};
               if (offspring >= 0) {
                  const auto probe = evaluate(context, *individual, episode_seed, &reference);
                  for (size_t j = 0; j < probe.actions.size(); ++j) {
                     action_mae += std::abs(probe.actions[j] - reference.actions[j]);
                     for (int k = 0; k < 4; ++k) rate_mae[k] += std::abs(probe.rates[j][k] - reference.rates[j][k]);
                  }
                  action_mae /= probe.actions.size();
                  for (auto& x : rate_mae) x /= probe.actions.size();
               }
               episodes << parent_index << ',' << offspring << ',' << context.GetParam<std::string>("active_tasks")
                        << ',' << episode << ',' << episode_seed << ',' << trace.reward << ',' << reference.reward
                        << ',' << trace.reward - reference.reward << ',' << trace.actions.size();
               write_rates(episodes, trace.mean); write_rates(episodes, trace.last);
               episodes << ',' << action_mae; write_rates(episodes, rate_mae); episodes << '\n';
            }
         }
      }
      individuals.flush(); episodes.flush(); genomes.flush();
      require(bool(individuals) && bool(episodes) && bool(genomes), "Output write failed");
      require(genotype(*parent) == parent_genome, "Parent genotype was modified");
      require(parent->MutationProbabilities(source.params_) == saved_rates, "Parent runtime state was modified");
      std::cout << "Completed parent " << parent_index + 1 << '/' << nparents << std::endl;
   }
   source.finalize();
   return 0;
} catch (const std::exception& error) {
   std::cerr << "Neutrality worker: " << error.what() << '\n'; return 1;
}
