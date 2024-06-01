# Marsan at PAN 2024 TextDetox: ToxiCleanse RL, Paving the Way for Toxicity-Free Online Discourse

Addressing the pervasive issue of toxicity in online communication requires innovative solutions beyond mere identification and removal of harmful content. In this paper, we propose a novel approach termed ToxiCleanse RL, which employs Reinforcement Learning (RL), specifically Proximal Policy Optimization (PPO), in tandem with Large Language Models (LLMs), for detoxification through text style transfer (TST). Our method aims to automatically rewrite toxic messages while preserving their original meaning. By utilizing a toxicity-based reward model, we guide the RL fine-tuning process to effectively reduce the generation of toxic language. Empirical evaluation on English and Russian datasets demonstrates the superior performance of our approach compared to existing detoxification techniques, achieving a manual evaluation score of 0.89 (ranked 2nd) for English and 0.70 (ranked 7th) for Russian. These results underscore the potential of RL-based approaches in mitigating toxicity in online discourse, paving the way for safer and more inclusive digital environments.

![Deto25 drawio(1)](https://github.com/MaryNJ1995/Detoxification_PAN/assets/86873813/80c1fc1d-73b2-4545-a1a1-3610f15f8999)


#the paper for this implementation can be found [here](https://aclanthology.org/2022.semeval-1.137/)
This paper is under Review ...


# Usages
#### Train SFT Model:

> runner.py

#### Train PPO Model:

> runnerPPO.py
#### Evaluate Model:

> evaluater.py
> 
#### Test Model:

> inferencer.py
