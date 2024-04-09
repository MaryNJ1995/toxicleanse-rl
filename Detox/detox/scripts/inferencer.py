# -*- coding: utf-8 -*-
import logging
import os

from datasets import Dataset
from transformers import set_seed

from detox import generate_prompt, write_json
from detox import jload
from detox.Evaluation.evaluate import main
from detox.config import BaseConfig
from detox.inference.inference import inference

# fsdp_plugin = FullyShardedDataParallelPlugin(
#     state_dict_config=FullStateDictConfig(offload_to_cpu=True, rank0_only=False),
#     optim_state_dict_config=FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False), )
#
# accelerator = Accelerator(device_placement=False, mixed_precision="fp16", cpu=False, fsdp_plugin=fsdp_plugin)

if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()
    set_seed(ARGS.seed)
    # datasets = load_from_disk(ARGS.dev_data_path)
    # print(datasets["en"]["toxic_sentence"])
    # print(len(datasets["en"]["toxic_sentence"]))
    DEV_DATA = jload(os.path.join(ARGS.processed_data_path, ARGS.data_mode[0], ARGS.train_data_path))[19720:]
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA)))
    logging.warning("creating the formatted data")
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA)))
    logging.warning("\n Train Data sample: {}".format(DEV_DATA[3]))
    print("***" * 10)
    instructed_DEV_DATA = generate_prompt(DEV_DATA, mode="test")
    instructed_DEV_DATA = Dataset.from_list(instructed_DEV_DATA)
    logging.warning("\n Dev prompted Data length is: {}".format(len(instructed_DEV_DATA)))
    logging.warning("\n  Dev prompted Data sample is: {}".format((instructed_DEV_DATA[0])))
    logging.warning(f"{len(DEV_DATA)} is dev data len...")
    print("***" * 10)
    # --------------------------------------------- Create prompt -----------------------------------------------
    # retrieve_top_choice()
    MODE = "test"
    SOLAR = "/mnt/disk2/LanguageModels/SOLAR-10.7B-v1.0"
    MISTRAL = "/mnt/disk2/LanguageModels/Mistral-7B-v0.1"
    LAMA13 = "/mnt/disk2/LanguageModels/llama-2-13b"
    FINAL_LIST, INPUT_LIST, PREDICTION_LIST, REFERENCE_LIST = inference(MODE, ARGS, instructed_DEV_DATA, DEV_DATA)
    write_json('FINAL_LIST.txt', FINAL_LIST)
    write_json('INPUT_LIST.json', INPUT_LIST)
    write_json('REFERENCE_LIST.json', REFERENCE_LIST)
    write_json('PREDICTION_LIST.json', PREDICTION_LIST)
    main()
