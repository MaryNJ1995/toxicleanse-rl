# -*- coding: utf-8 -*-
import re

import bitsandbytes as bnb
import torch
import transformers
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BitsAndBytesConfig


def post_processes(results):
    """

    Args:
        results:

    Returns:

    """
    pattern = r"### Detoxified:\s*(.*?)(?=\s*###|$)"
    processed_sample = re.search(pattern, results[0], re.DOTALL).group(1).strip().lower()
    processed_sample = processed_sample.split('.')[0].strip()
    return processed_sample


def create_quantization_config():
    """

    Returns:

    """
    bnb_config = BitsAndBytesConfig(load_in_8bit=True,  # load model in 8-bit precision
                                    load_in_4bit=True,  # load model in 4-bit precision
                                    bnb_4bit_quant_type="nf4",
                                    # pre-trained model should be quantized in 4-bit NF format
                                    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16, )
    return bnb_config


def safe_save_model_for_hf_trainer(trainer: transformers.Trainer, output_dir: str):
    """
    Collects the state dict and dump to disk
    Args:
        trainer:
        output_dir:

    Returns:

    """
    state_dict = trainer.model.state_dict()
    if trainer.args.should_save:
        cpu_state_dict = {key: value.cpu() for key, value in state_dict.items()}
        del state_dict
        trainer._save(output_dir, state_dict=cpu_state_dict)  # noqa


def print_trainable_parameters(model):
    """
    Prints the number of trainable parameters in the model.
    """
    trainable_params = 0
    all_param = 0
    for _, param in model.named_parameters():
        all_param += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    return (f"trainable params: {trainable_params} ||"
            f" all params: {all_param} || trainable%: {100 * trainable_params / all_param}")


def get_max_length(model):
    """

    Args:
        model:

    Returns:

    """
    conf = model.config
    max_length = None
    for length_setting in ["n_positions", "max_position_embeddings", "seq_length"]:
        max_length = getattr(model.config, length_setting, None)
        if max_length:
            print(f"Found max lenth: {max_length}")
            break
    if not max_length:
        max_length = 1024
        print(f"Using default max length: {max_length}")
    return max_length


def find_all_linear_names(model):
    """
    Find all linear module names in the given language model.

    Args:

    Returns:
        list: List of linear module names.

    Examples:
        model = AutoModelForCausalLM.from_pretrained("gpt2")
        lm_loader = LanguageModelLoader("gpt2")
        linear_module_names = lm_loader.find_all_linear_names(model)
    """
    cls = (bnb.nn.Linear4bit)  # if args.bits == 4 else (bnb.nn.Linear8bitLt if args.bits == 8 else torch.nn.Linear)
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split(".")
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])

        #    if 'lm_head' in lora_module_names:  # needed for 16-bit
        #        lora_module_names.remove('lm_head')
        return list(lora_module_names)


def calculate_reward(predicted_sample, toxicity_tokenizer, toxicity_model):
    """
    full_prompt = f"""Given a target sentence construct the underlying meaning representation of the input sentence
     as a single function with attributes and attribute values.
     This function should describe the target string accurately and the function must be one of the following
     ['inform', 'request', 'give_opinion', 'confirm', 'verify_attribute',
     'suggest', 'request_explanation', 'recommend', 'request_attribute'].
     The attributes must be one of the following: ['name', 'exp_release_date',
     'release_year', 'developer', 'esrb', 'rating', 'genres', 'player_perspective',
     'has_multiplayer', 'platforms', 'available_on_steam', 'has_linux_release', 'has_mac_release', 'specifier']

    ### Target sentence:
    {data_point["target"]}

    ### Meaning representation:
    {data_point["meaning_representation"]}
    """
    return tokenize_prompt(full_prompt, tokenizer)


def extract_question(instruction_text):
    """
    
    Args:
        instruction_text:

    Returns:

    """
    start_marker = "\nInput Question: \n"
    end_marker = "\n ### End"
    start_index = instruction_text.find(start_marker) + len(start_marker)
    end_index = instruction_text.find(end_marker, start_index)

    if start_index != -1 and end_index != -1:
        extracted_text = instruction_text[start_index:end_index]
        return extracted_text
    else:
        return None


def retrieve_top_choice(self, generated_sample, choices, top_k):
    """
    This method retrieval top chunk.
    Args:
        query: The query received from the user.
        chunks: chunk_document function's output
        top_k: The number of top chunks that must be returned

    Returns: retrieve_top_chunk

    """
    # Encode query
    query_embedding = self.retriever_model.encode([generated_sample])

    # Encode chunks
    chunk_embeddings = self.retriever_model.encode(choices)

    # Calculate cosine similarities
    similarities = cosine_similarity(query_embedding, chunk_embeddings)

    # Retrieve top-K chunks
    top_choice_indices = similarities.argsort(axis=1)[:, -top_k:][0]
    top_chunk_documents = [choices[i] for i in top_choice_indices]

    return top_chunk_documents
