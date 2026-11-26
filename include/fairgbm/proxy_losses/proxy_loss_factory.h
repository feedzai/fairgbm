/**
 * Copyright 2022 Feedzai
 *
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef FAIRGBM_PROXY_LOSSES_PROXY_LOSS_FACTORY_H_
#define FAIRGBM_PROXY_LOSSES_PROXY_LOSS_FACTORY_H_

#include <fairgbm/proxy_losses/base.h>
#include <fairgbm/proxy_losses/hinge.h>
#include <fairgbm/proxy_losses/quadratic.h>
#include <fairgbm/proxy_losses/xentropy.h>
#include <LightGBM/config.h>

#include <memory>
#include <stdexcept>
#include <string>

namespace FairGBM {

using LightGBM::Config;
using LightGBM::score_t;

inline std::unique_ptr<ProxyLoss> ConstructProxyLoss(const LightGBM::Config& config) {
  std::string stepwise_proxy = config.constraint_stepwise_proxy;
  if (stepwise_proxy == "hinge") {
    return std::unique_ptr<HingeProxyLoss>(new HingeProxyLoss((score_t)config.stepwise_proxy_margin));
  } else if (stepwise_proxy == "cross_entropy") {
    return std::unique_ptr<CrossEntropyProxyLoss>(new CrossEntropyProxyLoss((score_t)config.stepwise_proxy_margin));
  } else if (stepwise_proxy == "quadratic") {
    return std::unique_ptr<QuadraticProxyLoss>(new QuadraticProxyLoss((score_t)config.stepwise_proxy_margin));
  } else {
    throw std::invalid_argument("constraint_stepwise_proxy=" + stepwise_proxy + " not implemented!");
  }
}

}  // namespace FairGBM

#endif  // FAIRGBM_PROXY_LOSSES_PROXY_LOSS_FACTORY_H_
