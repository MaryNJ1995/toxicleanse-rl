# -*- coding: utf-8 -*-
import json
import logging
import os

import pandas as pd
from datasets import Dataset
from transformers import set_seed

from detox import generate_prompt
from detox import jload
from detox.Evaluation import Evaluation
from detox.config import BaseConfig
from detox.inference.inferenceeval import inference

if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()
    set_seed(ARGS.seed)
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
    MODE = "test"
    SOLAR = "/mnt/disk2/LanguageModels/SOLAR-10.7B-v1.0"
    MISTRAL = "/mnt/disk2/LanguageModels/Mistral-7B-v0.1"
    LAMA13 = "/mnt/disk2/LanguageModels/llama-2-13b"
    FINAL_LIST = inference(MODE, ARGS, instructed_DEV_DATA, DEV_DATA)
    data = json.loads(FINAL_LIST)

    # Convert Python object to Pandas DataFrame
    FINAL_DF = pd.DataFrame(FINAL_LIST)
    evaluation = Evaluation(ARGS, FINAL_DF)
    evaluation.main()  # F_DF=pd.DataFrame(FINAL_LIST)  # pd.to_csv(F_DF,  #           index=False)
