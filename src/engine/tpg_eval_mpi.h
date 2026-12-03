#ifndef tpg_eval_mpi_h
#define tpg_eval_mpi_h

#include <Acrobot.h>
#include <CartCentering.h>
#include <CartPole.h>
#include <MountainCar.h>
#include <MountainCarContinuous.h>
#include <Pendulum.h>
#include <TPG.h>
#include "training_episode_schedule.h"
#include <TaskEnv.h>
#include <sequence_comparisons.h>
#include <ActionWrappers.h>
#include "evaluators_control.h"
#include "evaluators_forecast.h"
#include "evaluators_mujoco.h"
#include "evaluators_maze.h"
#include "evaluators_gradient.h"
#include "evaluators_xpredprey.h"
#include "xpredprey_eval_mpi.h"

#include <boost/mpi.hpp>
#include <chrono>
#include <thread>
#include <GL/gl.h>
#include <GL/glut.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <span>

namespace mpi = boost::mpi;

typedef void (*EvaluatorFunction)(TPG &, EvalData &);

/*******************************************************************************
  Return a vector of the teams that need to be evaluated, depending on the
  current phase (train, test, validate) and current task
*/
inline vector<team *> GetTeamsToEval(TPG &tpg, TaskEnv *task) {
  ConfigureAcrobotMass(tpg, task);
  if (auto *acrobot = dynamic_cast<Acrobot *>(task);
      acrobot && tpg.HaveParam("acrobot_dynamic_mass") &&
      tpg.GetParam<int>("acrobot_dynamic_mass")) {
    if (tpg.GetParam<int>("keep_old_outcomes") ||
        (tpg.HaveParam("training_episode_lifetime_cap") &&
         tpg.GetParam<int>("training_episode_lifetime_cap") != 0))
      throw std::runtime_error(
          "Dynamic Acrobot requires keep_old_outcomes: 0 and training_episode_lifetime_cap: 0");
    tpg.oss << "acrobot_mass generation " << tpg.GetState("t_current")
            << " phase " << tpg.GetState("phase")
            << " m1 " << acrobot->Mass1() << std::endl;
  }
  auto root_teams = tpg.GetRootTeamsInVec();
  vector<team *> teams_to_eval;
  if (task->eval_type_ == "XPredPrey") {
    return GetXPredPreyTeamsToEval(tpg, task);
  }
  // Train and validate all teams.
  if (tpg.GetState("phase") != _TEST_PHASE) {
    for (auto tm : root_teams) {
      if (!tpg.GetParam<int>("keep_old_outcomes")) {
        tm->resetOutcomes(tpg.GetState("phase"));
      }
      tm->eval_episode_start_ = 0;
      const int completed =
          tm->numOutcomes(tpg.GetState("phase"), tpg.GetState("active_task"));
      const int batch = task->GetNumEval(tpg.GetState("phase"));
      const int lifetime_cap =
          tpg.GetState("phase") == _TRAIN_PHASE &&
                  tpg.HaveParam("training_episode_lifetime_cap")
              ? tpg.GetParam<int>("training_episode_lifetime_cap") : 0;
      if (lifetime_cap > 0 && !tpg.GetParam<int>("keep_old_outcomes")) {
        throw std::runtime_error(
            "training_episode_lifetime_cap requires keep_old_outcomes: 1");
      }
      tm->_n_eval = TrainingEpisodesNeeded(completed, batch, lifetime_cap);
      if (lifetime_cap > 0) tm->eval_episode_start_ = completed;
      if (tm->_n_eval > 0) {
        teams_to_eval.push_back(tm);
      }
    }
  } else {
    // Test the single validation champion for each subset.
    auto PS = PowerSet(tpg.GetState("n_task"));
    for (auto &set : PS) {
      const string set_key = VectorToStringNoSpace(set);
      if (!tpg.haveEliteTeam(set_key, tpg.GetParam<int>("fit_mode"),
                             _VALIDATION_PHASE)) {
        continue;
      }
      auto tm =
          tpg._eliteTeamPS[set_key][tpg.GetParam<int>("fit_mode")]
                          [_VALIDATION_PHASE];
      if (!tm) continue;
      tm->eval_episode_start_ = 0;
      tm->_n_eval =
          task->GetNumEval(tpg.GetState("phase")) -
          tm->numOutcomes(tpg.GetState("phase"), tpg.GetState("active_task"));
      if (tm->_n_eval > 0) teams_to_eval.push_back(tm);
    }
  }
  return teams_to_eval;
}

/******************************************************************************/
inline void AssignTeamsToEvaluators(TPG& tpg, mpi::communicator& world,
                                    vector<team*>& teams_to_eval,
                                    int n_mpi_jobs, int& mpi_job_id) {                                   
   int teams_per_evaluator = teams_to_eval.size() / n_mpi_jobs;
   int remainder = teams_to_eval.size() % n_mpi_jobs;

   // Divide teams into one group per mpi job
   std::vector<vector<team*>> team_groups;
   int start = 0;
   for (int i = 0; i < n_mpi_jobs; ++i) {
      int end = start + teams_per_evaluator + (i < remainder ? 1 : 0);
      team_groups.push_back(std::vector<team*>(teams_to_eval.begin() + start,
                                               teams_to_eval.begin() + end));
      start = end;
   }

   // Send each group of teams to an evaluator mpi job
   for (auto g : team_groups) {
      world.send(mpi_job_id++, 0, tpg.WriteMPICheckpoint(g));
   }
}

/******************************************************************************/
inline bool NotDoneAndActive(EvalData &eval_data) {
  return eval_data.checkpointString.compare("x") != 0 &&
         eval_data.checkpointString.compare("done") != 0;
}

/*******************************************************************************
 This is the man TPG process. What it does is:
 1. Assign agents to evaluator mpi jobs
   a. Partition available mpi jobs into groups for each task
   b. Each job in a group evaluates a subset of agents on the task
 2. Wait for evals to finish
 3. Collect results
 
 Parameters:
 - tpg The TPG instance with all the teams
 - world The MPI communicator object
 - tasks The set of all tasks in the TPG
 - eval_tasks The indices of the tasks to evaluate
*/
inline void evaluate_main(TPG& tpg, mpi::communicator& world,
                          std::vector<TaskEnv*>& all_tasks,
                          std::vector<int> eval_tasks) {
   if (tpg.UsesXPredPreyCoevolution()) {
      if (all_tasks.size() != 1 || eval_tasks.size() != 1 || eval_tasks.front() != 0)
         throw std::runtime_error("XPredPrey coevolution requires exactly one task");
      tpg.state_["active_task"] = 0;
      EvaluateXPredPreyMPI(tpg, world, all_tasks.front());
      return;
   }
   int world_size_per_task = (world.size() - 1) / eval_tasks.size();
   // Assign agents to evaluator mpi jobs
   int mpi_job_id = 1;
   for (auto& task : eval_tasks) {
      tpg.state_["active_task"] = task;
      auto teams_to_eval = GetTeamsToEval(tpg, all_tasks[task]);
      AssignTeamsToEvaluators(tpg, world, teams_to_eval,
                              world_size_per_task, mpi_job_id);
   }
   // Let the rest of the procs know they are not needed this round
   while (mpi_job_id <= (world.size() - 1)) {
      world.send(mpi_job_id++, 0, "x");
   }
   // Collect evaluation result from each evaluator
   vector<string> all_strings;
   gather(world, std::string("MAIN"), all_strings, 0);

   for (size_t job_id = 1; job_id < all_strings.size(); job_id++) {
      if (!all_strings[job_id].empty()) {
         tpg.DecodeEvalResultString(all_strings[job_id]);
      }
   }
}

/*******************************************************************************
  This is the evaluator mpi job. It receive agents from main MPI job, evaluates
  each agent in the environment, and returns results to the main job.
 */
inline void evaluator(TPG &tpg, mpi::communicator &world, vector<TaskEnv *> &tasks) {
  if (tpg.UsesXPredPreyCoevolution()) {
    XPredPreyEvaluatorMPI(tpg, world, tasks);
    return;
  }
  unordered_map<string, EvaluatorFunction> evaluator_map;
  evaluator_map["Control"] = &EvalControl;
  evaluator_map["RecursiveForecast"] = &EvalRecursiveForecast;
  evaluator_map["Mujoco"] = &EvalMujoco;
  evaluator_map["Maze"] = &EvalMaze;
  evaluator_map["Gradient"] = &EvalGradient;
  evaluator_map["XPredPrey"] = &EvalXPredPrey;
  auto eval_data = tpg.InitEvalData();
  eval_data.world_rank = world.rank();
  eval_data.world_size = world.size();
  while (true) {
    world.recv(0, 0, eval_data.checkpointString);
    if (eval_data.checkpointString == "done") break;
    if (eval_data.checkpointString == "x") {
      // Idle ranks still participate in this phase's collective and remain
      // available for subsequent phases/generations.
      gather(world, std::string(), 0);
      continue;
    }
    if (NotDoneAndActive(eval_data)) {
      tpg.ReadCheckpoint(-1, _TRAIN_PHASE, true, eval_data.checkpointString);
      eval_data.teams = tpg.GetRootTeamsInVec();
      eval_data.team_map = tpg.team_map_;
      eval_data.task = tasks[tpg.GetState("active_task")];
      eval_data.eval_result = "";
      for (auto tm : eval_data.teams) {
         eval_data.tm = tm;
         const int episode_start = eval_data.tm->eval_episode_start_;
         for (eval_data.episode = episode_start;
              eval_data.episode < episode_start + eval_data.tm->_n_eval;
              eval_data.episode++) {
            eval_data.pred_error = 0;
            eval_data.timestep = 0;
            eval_data.sample = 0;
            if (tpg.GetParam<int>("seed_with_episode_number")) {
               int offset = 0;
               if (tpg.GetState("phase") == _VALIDATION_PHASE &&
                   tpg.HaveParam("validation_episode_seed_offset"))
                  offset = tpg.GetParam<int>("validation_episode_seed_offset");
               if (tpg.GetState("phase") == _TEST_PHASE &&
                   tpg.HaveParam("test_episode_seed_offset"))
                  offset = tpg.GetParam<int>("test_episode_seed_offset");
               tpg.rngs_[AUX_SEED].seed((eval_data.episode + offset) * 42);
            }
            eval_data.tm->InitMemory(tpg.team_map_, tpg.params_);
            evaluator_map[eval_data.task->eval_type_](tpg, eval_data);
            tpg.FinalizeStepData(eval_data);
         }
         eval_data.tm->HebbianMap.calculatePlasticity(0.0, eval_data.tm->members_run_.size());
         eval_data.tm->team_plasticity_ = std::clamp(eval_data.tm->HebbianMap.plasticity, 0.0, 1.0);
      }
      tpg.AppendSelfModifyingRates(eval_data.eval_result, eval_data.teams);
      gather(world, eval_data.eval_result, 0);
    }
  }
}

/******************************************************************************/
inline void replayer(TPG &tpg, vector<TaskEnv *> &tasks) {
  // MaybeStartAnimation(tpg);
  auto eval_data = tpg.InitEvalData();

  vector<map<long, double>> teamUseMapPerTask;
  teamUseMapPerTask.resize(tpg.GetState("n_task"));
  std::set<team *, teamIdComp> teams_visitedAllTasks;

  eval_data.teams = tpg.GetRootTeamsInVec();

  eval_data.team_map = tpg.team_map_;
  eval_data.task = tasks[tpg.GetState("active_task")];
  eval_data.eval_result = "";

  for (auto tm : eval_data.teams) {
      if (tm->id_ != tpg.GetParam<int>("id_to_replay")) continue;

      eval_data.tm = tm;
      vector<int> steps_per_task(tpg.GetState("n_task"), 0);
      std::vector<double> outcomes;

      for (int task = 0; task < tpg.GetState("n_task"); task++) {
          tpg.state_["active_task"] = task;
          eval_data.task = tasks[tpg.GetState("active_task")];
          tm->_n_eval = eval_data.task->GetNumEval(_TEST_PHASE);

          for (eval_data.episode = 0; eval_data.episode < eval_data.tm->_n_eval;
               eval_data.episode++) {
              eval_data.replay_episode_reward = 0;
              eval_data.pred_error = 0;
              eval_data.timestep = 0;
              eval_data.sample = 0;
              if (tpg.GetParam<int>("seed_with_episode_number")) {
                  const int offset = tpg.HaveParam("test_episode_seed_offset")
                      ? tpg.GetParam<int>("test_episode_seed_offset") : 0;
                  tpg.rngs_[AUX_SEED].seed((eval_data.episode + offset) * 42);
              }


              tpg.ApplyReplayRateConstants(tm);
              eval_data.tm->InitMemory(tpg.team_map_, tpg.params_);

              if (eval_data.task->eval_type_ == "RecursiveForecast") {
                  EvalRecursiveForecastViz(tpg, eval_data, teamUseMapPerTask, teams_visitedAllTasks,
                                           steps_per_task[tpg.GetState("active_task")]);
              } else if (eval_data.task->eval_type_ == "Control") {
                  EvalControlViz(tpg, eval_data, teamUseMapPerTask,
                                 teams_visitedAllTasks,
                                 steps_per_task[tpg.GetState("active_task")]);
              } else if (eval_data.task->eval_type_ == "Maze"){   
                  EvalMaze(tpg, eval_data);
              } else if (eval_data.task->eval_type_ == "Gradient"){
                  EvalGradient(tpg, eval_data);
              } else if (eval_data.task->eval_type_ == "XPredPrey") {
                  EvalXPredPrey(tpg, eval_data);
              }
              else
              {
                  EvalMujoco(tpg, eval_data);
              }

              tpg.PrintConstantOverrideEpisode(eval_data);
              tpg.FinalizeStepData(eval_data);
              const bool noise_run = tpg.GetParam<int>("replay_noise_calibrate") != 0 ||
                  tpg.GetParam<int>("replay_noise_channel") >= 0;
              const bool constant_override_episode =
                  tpg.HaveParam("replay_rate_constants") &&
                  !tpg.GetParam<std::string>("replay_rate_constants").empty();
              double reward = (noise_run || constant_override_episode)
                                  ? eval_data.replay_episode_reward
                                  : eval_data.stats_double[REWARD1_IDX];
              outcomes.push_back(reward);
             //std::cerr << "EPISODE: " << eval_data.episode << " REWARD: " << reward << endl;
              //std::cout << "END OF EPISODE" << endl;
          }
      }

      const bool constant_override = tpg.HaveParam("replay_rate_constants") &&
          !tpg.GetParam<std::string>("replay_rate_constants").empty();
      if (!constant_override) {
      tpg.rate_sensitivity_.Analyze(tpg, eval_data);
      }

      // tpg.printGraphDotGPTPXXI(eval_data.tm->id_, teams_visitedAllTasks,
      //                         teamUseMapPerTask, steps_per_task);

      const bool noise_evaluation = tpg.GetParam<int>("replay_noise_calibrate") != 0 ||
          tpg.GetParam<int>("replay_noise_channel") >= 0;
      if (constant_override) {
          // Episode lines already carry the paired returns and output rates.
      } else if (noise_evaluation) {
          const auto precision = cout.precision();
          cout.precision(17);
          cout << "noise_fitness";
          for (double reward : outcomes) cout << ',' << reward;
          cout << endl;
          cout.precision(precision);
      } else {
      tpg.printGraphDotMujoco(eval_data.tm->id_, eval_data.teams_visited);
      tpg.printGraphDotMujocoVisited(eval_data.tm->id_, eval_data.teams_visited);
      }

      cout << " Evaluation result team:" << eval_data.tm->id_ << " n_outcomes "
          << outcomes.size() << " mean " << VectorMean(outcomes) << " median "
          << VectorMedian(outcomes) << endl;
      cout << VectorToString(outcomes) << endl;

    // TODO(ALI): uncomment for video
    // Add video creation for headless mode
    if (headless && frame_idx > 0) {
      // Create videos directory if it doesn't exist
      struct stat st{};
      if (stat("videos", &st) == -1) {
          if (mkdir("videos", 0700) != 0) {
              cerr << "Failed to create videos directory" << endl;
              return;
          }
      }
      
      // using the tpg seed as the unique identifier
      string video_filename = "videos/video_" + to_string(eval_data.tpg_seed) + ".mp4";
      
      // Create video from frames using ffmpeg
      string ffmpeg_cmd = "ffmpeg -y -framerate 30 -i frames/frame_%05d.ppm -c:v libx264 -pix_fmt yuv420p " + video_filename;
      int ret = system(ffmpeg_cmd.c_str());
      if (ret != 0) {
          cerr << "Error creating video file" << endl;
      } else {
          cout << "Video saved to " << video_filename << endl;
      }
      
      // Clean up frame files
      ret = system("rm frames/frame_*.ppm");
      if (ret != 0) {
          cerr << "Error removing frame files" << endl;
      }
    }
  }
}

#endif
