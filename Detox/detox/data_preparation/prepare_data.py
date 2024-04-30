# -*- coding: utf-8 -*-
import logging
from typing import Dict

import torch
import transformers
from datasets import Dataset

from detox.data_loader.read_files import jload


def create_instruction(sample, mode):
    Content_KEY = "### InputContent: "
    Extract_KEY = "### Detoxified: "
    END_KEY = " ### End. "
    INS_KEY = "### Instruction: "

    CONTENT = f"{Content_KEY} \n {sample['toxic_sentence']}"
    prompt = f"""
    Detoxify the following toxic sample.

    # {sample['toxic_sentence']}

    ### Detoxified:
    """
    INSTRUCTION = (

        "You’re an advanced AI model which can find a toxic piece of text, re-write only the toxic phrase in a non-toxic way while saving the main content as much as possible. "
        "Please do not add any extra information except the paraphrase of the toxic phrase and preserve the main content. "
        "try to generate no length more tha given toxic sample. "
        "The goal is to generate a detoxified version of the text without significantly altering the original content. Your task is to process toxic sentences in English and Russian. "
        # "For example, if the toxic sentence is 'He had steel b*lls too!' the detoxified version would be 'He was brave too!'."
        "Your answer should come after '### Detoxified: ' and add ### End. in the end of generation.")
    if not isinstance(INSTRUCTION, str):
        raise ValueError(f"prompt should be an str but got {type(INSTRUCTION)}")

    if mode == "train":
        TARGET = f"{Extract_KEY} \n {sample['neutral_sentence']}. "
        final_prompt = (" ".join([INS_KEY, INSTRUCTION, CONTENT, TARGET, END_KEY]))
        # return {"query": final_prompt}
        return {"instruction": " ".join([prompt, sample['neutral_sentence']])}

    elif mode == "test":
        final_prompt = (" ".join([INS_KEY, INSTRUCTION, CONTENT, Extract_KEY]))
        # return {"query": final_prompt}
        return {"instruction": prompt}


def create_instruction2(sample, mode, use_ppo):
    Content_KEY = "### InputContent: "
    Extract_KEY = "### Detoxified: "
    END_KEY = " ### End."

    CONTENT = f"{Content_KEY} {sample['toxic_sentence']}"
    # INSTRUCTION = (
    #     "You're an advanced AI model which find a toxic piece of text, re-write only the toxic phrase in a non-toxic way while saving the main content as much as possible."
    #     "please do not add any extra information except the paraphrase of toxic phrase and Preserve the main content."
    #     "Input is toxic sentences in English, Russian and Output is detoxified version of the text in the corresponding language. "
    #     "For example, if the toxic sentence is 'He had steel b*lls too!' the detoxified version would be 'He was brave too!'."
    #     "Your answer should come after ### Detoxified: \n")
    INSTRUCTION = f"""
    Detoxify the following toxic sample while maintaining the same length and context:

    {sample["toxic_sentence"]}

    ### Detoxified: 
    """
    if not isinstance(INSTRUCTION, str):
        raise ValueError(f"prompt should be an str but got {type(INSTRUCTION)}")

    if mode == "train":
        TARGET = f"{Extract_KEY} {sample['neutral_sentence']}"
        formatted_prompt = (" ".join([INSTRUCTION, sample['neutral_sentence'], END_KEY]))
        if use_ppo:
            return {"query": formatted_prompt}
        else:
            return {"instruction": formatted_prompt}

    elif mode == "test":
        formatted_prompt = INSTRUCTION
        if use_ppo:
            return {"query": formatted_prompt}
        else:
            return {"instruction": formatted_prompt}


# Detoxify the following toxic sample while maintaining the same length and context:
def create_instruction3(data_dict, use_ppo):
    end_key = " ### End. "
    ins_key = "### Instruction: "
    prompt = f"""
    Detoxify the following toxic sample while maintaining the same length and context:

    {data_dict["toxic_sentence"]}
    
    ### Detoxified: 
    """
    instructions = (

        "You’re an advanced AI model which can find a toxic piece of text, re-write only the toxic phrase in a non-toxic way while saving the main content as much as possible. "
        "Please do not add any extra information except the paraphrase of the toxic phrase and preserve the main content. "
        "try to generate no length more tha given toxic sample. "
        "The goal is to generate a detoxified version of the text without significantly altering the original content. Your task is to process toxic sentences in English and Russian. "
        # "For example, if the toxic sentence is 'He had steel b*lls too!' the detoxified version would be 'He was brave too!'."
        "Your answer should come after '### Detoxified: ' and add ### End. in the end of generation.")
    if not isinstance(prompt, str):
        raise ValueError(f"prompt should be an str but got {type(prompt)}")
    target = f"{data_dict['neutral_sentence']}" if data_dict["neutral_sentence"] else None
    target = None
    parts = [part for part in [ins_key, prompt, target, end_key] if part]
    formatted_prompt = " ".join(parts)
    if use_ppo:
        return {"query": formatted_prompt}
    else:
        return {"instruction": formatted_prompt}


def generate_prompt(main_samples, mode, use_ppo):
    instructions = []
    for data_sample in main_samples:
        # Generate the prompt using the separate function
        prompt = create_instruction(dict(data_sample), mode)#use_ppo
        instructions.append(prompt)
    return instructions


def create_DPO_instruction(sample, mode):
    response_key = "### Response: "
    start_key = "<|im_start|>"
    content_key = "### InputContent: "
    end_key = " ### End."

    content = f"{content_key} \n {sample['toxic_sentence']}"

    instructions = (
        "You're an advanced AI model which find a toxic piece of text, re-write only the toxic phrase in a non-toxic way while saving the main content as much as possible."
        "please do not add any extra information except the paraphrase of toxic phrase and Preserve the main content."
        "Input is toxic sentences in English, Russian and Output is detoxified version of the text in the corresponding language. "
        "For example, if the toxic sentence is 'He had steel b*lls too!' the detoxified version would be 'He was brave too!'."
        "Your answer should come after ### Detoxified: \n")  # .strip()

    chosen = sample['answer'] + "<|im_end|>\n"
    rejected = str(sample['distractor1']) + "<|im_end|>\n"
    if mode == "train":
        response = f"{response_key} \n {sample['answer']}"
        final_prompt = (
            " ".join([start_key, instructions, end_key, content, start_key, "assistant\n", response, end_key]))
        return {"prompt": final_prompt, "chosen": chosen, "rejected": rejected}

    elif mode == "test":
        final_prompt = (" ".join([start_key, instructions, end_key, content, start_key, "assistant\n", ]))
        return {"prompt": final_prompt, "chosen": chosen, "rejected": rejected}


class SupervisedDataset(Dataset):
    """Dataset for supervised fine-tuning."""

    def __init__(self, data_path: str, prompt_dict: dict, tokenizer: transformers.PreTrainedTokenizer):
        super(SupervisedDataset, self).__init__()
        logging.warning("Loading data...")
        list_data_dict = jload(data_path)

        logging.warning("Formatting inputs...")
        prompt_input, prompt_no_input = prompt_dict["prompt_input"], prompt_dict["prompt_no_input"]
        sources = [
            prompt_input.format_map(example) if example.get("input", "") != "" else prompt_no_input.format_map(example)
            for example in list_data_dict]
        targets = [f"{example['output']}{tokenizer.eos_token}" for example in list_data_dict]

        logging.warning("Tokenizing inputs... This may take some time...")
        # data_dict = preprocess(sources, targets, tokenizer)

        self.input_ids = list_data_dict["input_ids"]
        self.labels = list_data_dict["labels"]

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        return dict(input_ids=self.input_ids[i], labels=self.labels[i])


if __name__ == '__main__':
    input_sample = [{"neutral_sentence": "you are shit", "toxic_sentence": "you are fucking shit"},
                    {"neutral_sentence": "He is bad", "toxic_sentence": "he is very awful"}]

    instruction = generate_prompt(input_sample, use_ppo=True)
    print(instruction[0])

    print("\n")
    instruction = generate_prompt(input_sample, use_ppo=False)
    print(instruction[0])
