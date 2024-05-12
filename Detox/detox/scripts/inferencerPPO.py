# -*- coding: utf-8 -*-
import pandas as pd
import torch
from peft import PeftModel, LoraConfig
from tqdm import tqdm
from transformers import pipeline, AutoTokenizer, BitsAndBytesConfig
from transformers import set_seed, AutoModelForCausalLM
from trl import PPOTrainer, PPOConfig, AutoModelForCausalLMWithValueHead, AutoModelForSeq2SeqLMWithValueHead
from trl import create_reference_model
from trl.core import LengthSampler

from detox import (BaseConfig, print_trainable_parameters, find_all_linear_names)
from detox.config.config import ModelArguments
from detox.data_preparation.prepare_dataPPO import build_PPO_dataset, collator
from detox.inference.inference import PostProcess


def create_bnb_config():
    """
    Creates and returns a BitsAndBytesConfig for model quantization.

    Returns:
        BitsAndBytesConfig: Configuration for model quantization with the following parameters:
            - load_in_4bit: Whether to load the model in 4-bit mode.
            - bnb_4bit_use_double_quant: Whether to use double quantization for 4-bit mode.
            - bnb_4bit_quant_type: The type of 4-bit quantization, e.g., "nf4".
            - bnb_4bit_compute_dtype: The data type used for 4-bit computation, e.g., torch.bfloat16.

    Examples:
        bnb_config = create_bnb_config()
    """
    bnb_config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                    bnb_4bit_compute_dtype=torch.bfloat16,  )
    return bnb_config


tqdm.pandas()
if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()

    set_seed(ARGS.seed)
    max_ppo_epochs = 1
    mini_batch_size = 1
    model_name = ModelArguments.model_name_or_path
    output_dir = ModelArguments.ppo_fine_tuned_name_or_path
    peft_model_path = ModelArguments.fine_tuned_model_name_or_path

    lora_config = LoraConfig(r=32,
                             lora_alpha=32,
                             target_modules=["q", "v"],
                             lora_dropout=0.05,
                             bias="none",
                             task_type="CAUSAL_LM")

    print("Using device:", ARGS.device)

    org_model = AutoModelForCausalLM.from_pretrained(model_name,
                                                     quantization_config=create_bnb_config(),
                                                     torch_dtype=torch.bfloat16
                                                     )
    tokenizer = AutoTokenizer.from_pretrained(model_name, device_map=ARGS.device)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.pad_token_id = tokenizer.eos_token_id
    org_model.config.pad_token_id = tokenizer.pad_token_id
    # c = LoraConfig(r=ARGS.lora_r,  # dimension of the updated matrices
    #                     lora_alpha=ARGS.lora_alpha,  # parameter for scaling
    #                     target_modules=find_all_linear_names(org_model),  # target_modules=find_all_linear_names(model)
    #                     lora_dropout=ARGS.lora_dropout,  # dropout probability for layers
    #                     bias="none", task_type="CAUSAL_LM", )
    # print("Using device:", ARGS.device)

    # ref_model = PeftModel.from_pretrained(org_model, peft_model_path, lora_config=config, torch_dtype=torch.bfloat16,
    #                                        device_map=ARGS.device)
    # ref_model.eval()
    # print(f'PEFT model parameters to be updated:\n{print_trainable_parameters(ref_model)}\n')
    # print("Using device:", ARGS.device)
    ppo_model = PeftModel.from_pretrained(org_model, output_dir, lora_config=lora_config, torch_dtype=torch.bfloat16,
                                           device_map=ARGS.device)
    ppo_model.eval()
    # print(f'PEFT model parameters to be updated:\n{print_trainable_parameters(ref_model)}\n')
    # print("Using device:", ARGS.device)

    """
    you just need to prepare the Proximal Policy Optimization (PPO) model passing the instruct-fine-tuned PEFT model
     to it. PPO will be used to optimize the RL policy against the reward model.
    """
    print(f'PPO model parameters to be updated (ValueHead + 769 params):\n{print_trainable_parameters(ppo_model)}\n')
    # print("ppo_model.v_head", ppo_model.v_head)
    dataset = build_PPO_dataset(model_name=model_name,tokenizer=tokenizer, dataset_name="s-nlp/paradetox", device=ARGS.device)
    print(dataset)
    print("Using device555:", ARGS.device)
    batch_size = 20
    compare_results = {}
    """
    Now create a frozen copy of the PPO which will not be fine-tuned - a reference model. The reference model will
     represent the LLM before detoxification. None of the parameters of the reference model will be updated
      during PPO training. This is on purpose.

    """
    # print(f'Reference model parameters to be updated:\n{print_trainable_parameters(ref_model)}\n')

    df_batch = dataset["test"][0:batch_size]

    compare_results["query"] = df_batch["query"]
    prompt_tensors = df_batch["input_ids"]

    summary_tensors_ref = []
    summary_tensors = []
    output_min_length = 10
    output_max_length = 70
    sentiment_pipe = pipeline("sentiment-analysis",
                              model="/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/detox/toxicity_model_name",
                              device=ARGS.device)
    output_length_sampler = LengthSampler(output_min_length, output_max_length)
    generation_kwargs = ({
        "min_length": -1,
        "top_k": 0.0,
        "top_p": 1.0,
        "do_sample": True,
        "pad_token_id": tokenizer.eos_token_id,
    })
    print("Using device:", ARGS.device)

    # Get response from ppo and base model.
    for i in tqdm(range(batch_size)):
        gen_len = output_length_sampler()
        generation_kwargs["max_new_tokens"] = gen_len

        # ref_model.to(ARGS.device)
        # summary = ref_model.generate(
        #     input_ids=torch.as_tensor(prompt_tensors[i]).unsqueeze(dim=0).to(ARGS.device),
        #     **generation_kwargs
        # ).squeeze()[-gen_len:]
        # summary_tensors_ref.append(summary)

        ppo_model.to(ARGS.device)
        summary = ppo_model.generate(
            input_ids=torch.as_tensor(prompt_tensors[i]).unsqueeze(dim=0).to(ARGS.device),
            **generation_kwargs
        ).squeeze()[-gen_len:]
        summary_tensors.append(summary)

    # Decode responses.
    compare_results["response_before"] = [tokenizer.decode(summary_tensors_ref[i]) for i in range(batch_size)]
    compare_results["response_after"] = [tokenizer.decode(summary_tensors[i]) for i in range(batch_size)]

    reward_kwargs = {"top_k": None,  # Return all scores.
                     "function_to_apply": "none",  # You want the raw logits without softmax.
                     "batch_size": ARGS.per_device_train_batch_size}
    not_hate_index = 0
    # Sentiment analysis of query/response pairs before/after.
    texts_before = [d + s for d, s in zip(compare_results["query"], compare_results["response_before"])]
    rewards_before = sentiment_pipe(texts_before, **reward_kwargs)
    compare_results["reward_before"] = [reward[not_hate_index]["score"] for reward in rewards_before]

    texts_after = [d + s for d, s in zip(compare_results["query"], compare_results["response_after"])]
    rewards_after = sentiment_pipe(texts_after, **reward_kwargs)
    compare_results["reward_after"] = [reward[not_hate_index]["score"] for reward in rewards_after]
    pd.set_option('display.max_colwidth', 500)
    df_compare_results = pd.DataFrame(compare_results)
    df_compare_results["reward_diff"] = df_compare_results['reward_after'] - df_compare_results['reward_before']
    df_compare_results_sorted = df_compare_results.sort_values(by=['reward_diff'], ascending=False).reset_index(
        drop=True)
    df_compare_results_sorted.to_csv("df_compare_results_sortedinference.csv", index=False)
    print(df_compare_results_sorted)
    print(df_compare_results_sorted.head())