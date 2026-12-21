/*!
 * Copyright 2022 Feedzai
 * Licensed under the Apache License, Version 2.0.
 */
#ifndef FAIRGBM_CONSTRAINED_BOOSTING_H_
#define FAIRGBM_CONSTRAINED_BOOSTING_H_

#include <LightGBM/boosting.h>
#include <LightGBM/config.h>
#include <LightGBM/utils/common.h>
#include <LightGBM/utils/log.h>
#include <fairgbm/constrained_objective_function.h>
#include <fairgbm/utils/constrained.h>

#include <algorithm>
#include <chrono>
#include <string>
#include <type_traits>
#include <vector>

namespace LightGBM {
class DART;
extern Common::Timer global_timer;
} // namespace LightGBM

namespace FairGBM {

/**
 * Preserves FairGBM's existing full-training loop for every GBDT-based
 * booster. In particular, the loop intentionally continues after tree or
 * early-stopping completion while is_finished_lagrangian remains false.
 */
template <class Base> class CurrentTrainLoop : public Base {
public:
  void Train(int snapshot_freq, const std::string &model_output_path) override {
    LightGBM::Common::FunctionTimer fun_timer("GBDT::Train",
                                              LightGBM::global_timer);
    bool is_finished = false;
    bool is_finished_lagrangian = false;
    auto start_time = std::chrono::steady_clock::now();

    for (int iter = 0; iter < this->config_->num_iterations &&
                       (!is_finished || !is_finished_lagrangian);
         ++iter) {
      is_finished = this->TrainOneIter(nullptr, nullptr);

      if (!is_finished) {
        is_finished = this->EvalAndCheckEarlyStopping();
      }

      auto end_time = std::chrono::steady_clock::now();
      LightGBM::Log::Info(
          "%f seconds elapsed, finished iteration %d",
          std::chrono::duration<double, std::milli>(end_time - start_time) *
              1e-3,
          iter + 1);
      if (snapshot_freq > 0 && (iter + 1) % snapshot_freq == 0) {
        std::string snapshot_out =
            model_output_path + ".snapshot_iter_" + std::to_string(iter + 1);
        this->SaveModelToFile(0, -1,
                              this->config_->saved_feature_importance_type,
                              snapshot_out.c_str());
      }
    }
  }
};

/**
 * Adds FairGBM's constrained-optimization step to an upstream boosting type.
 *
 * Base must derive from LightGBM::GBDT. DART invokes
 * FairGBMBeforeDartNormalize() through its small overlay hook so multiplier
 * ascent keeps happening before DART score normalization.
 */
template <class Base> class Constrained : public CurrentTrainLoop<Base> {
  using BoostingBase = CurrentTrainLoop<Base>;

public:
  Constrained()
      : BoostingBase(), is_constrained_(false), lagrangian_learning_rate_(0.0),
        debugging_output_dir_(".") {}

  void
  Init(const LightGBM::Config *config, const LightGBM::Dataset *train_data,
       const LightGBM::ObjectiveFunction *objective_function,
       const std::vector<const LightGBM::Metric *> &training_metrics) override {
    BoostingBase::Init(config, train_data, objective_function,
                       training_metrics);

    debugging_output_dir_ = config->debugging_output_dir;
    lagrangian_learning_rate_ = config->multiplier_learning_rate;

    const auto *constrained_objective =
        dynamic_cast<const ConstrainedObjectiveFunction *>(objective_function);
    is_constrained_ = constrained_objective != nullptr;
    const int num_constraints =
        is_constrained_ ? constrained_objective->NumConstraints() : 0;

    if (config->init_lagrangian_multipliers.empty()) {
      lagrangian_multipliers_.push_back(
          std::vector<double>(num_constraints, 0.0));
    } else {
      CHECK_EQ(num_constraints,
               static_cast<int>(config->init_lagrangian_multipliers.size()));
      lagrangian_multipliers_.push_back(config->init_lagrangian_multipliers);
    }
  }

  bool TrainOneIter(const LightGBM::score_t *gradients,
                    const LightGBM::score_t *hessians) override {
    const bool is_finished = Base::TrainOneIter(gradients, hessians);
    if (!is_finished) {
      RunPostBaseAscent(typename std::is_same<Base, LightGBM::DART>::type());
    }
    return is_finished;
  }

  void RollbackOneIter() override {
    if (this->iter_ <= 0) {
      return;
    }
    Base::RollbackOneIter();
    if (is_constrained_) {
      lagrangian_multipliers_.pop_back();
    }
  }

protected:
  void Boosting() override {
    Base::Boosting();
    if (!is_constrained_) {
      return;
    }

    int64_t num_score = 0;
    const double *score = this->GetTrainingScore(&num_score);
    ConstrainedObjective()->GetConstraintGradientsWRTModelOutput(
        lagrangian_multipliers_.back().data(), score, this->gradients_.data(),
        this->hessians_.data());

#ifdef DEBUG
    write_values(debugging_output_dir_, "lagrangian_multipliers.dat",
                 lagrangian_multipliers_.back());
    write_values(debugging_output_dir_, "gradients.lagrangian.dat",
                 this->gradients_);
    write_values(debugging_output_dir_, "hessians.lagrangian.dat",
                 this->hessians_);
#endif
  }

  // DART's overlay calls this after tree training and before normalization.
  void FairGBMBeforeDartNormalize() {
    if (is_constrained_) {
      RunLagrangianAscent();
    }
  }

private:
  const ConstrainedObjectiveFunction *ConstrainedObjective() const {
    return dynamic_cast<const ConstrainedObjectiveFunction *>(
        this->objective_function_);
  }

  void RunPostBaseAscent(std::false_type) {
    if (is_constrained_) {
      RunLagrangianAscent();
    }
  }

  void RunPostBaseAscent(std::true_type) {}

  void RunLagrangianAscent() {
    int64_t num_score = 0;
    const auto lag_updates =
        ConstrainedObjective()->GetLagrangianGradientsWRTMultipliers(
            this->GetTrainingScore(&num_score));

    std::vector<double> updated_lag_multipliers(lagrangian_multipliers_.back());
    for (size_t i = 0; i < lag_updates.size(); ++i) {
      updated_lag_multipliers[i] += lagrangian_learning_rate_ * lag_updates[i];
      updated_lag_multipliers[i] = std::max(0.0, updated_lag_multipliers[i]);
    }
    lagrangian_multipliers_.push_back(updated_lag_multipliers);

#ifdef DEBUG
    write_values(debugging_output_dir_, "functions_evals.dat", lag_updates);
#endif
  }

  bool is_constrained_;
  double lagrangian_learning_rate_;
  std::vector<std::vector<double>> lagrangian_multipliers_;
  std::string debugging_output_dir_;
};

} // namespace FairGBM

#endif // FAIRGBM_CONSTRAINED_BOOSTING_H_
