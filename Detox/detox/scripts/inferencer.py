# -*- coding: utf-8 -*-
import logging
import os

import pandas as pd
from datasets import Dataset
from rouge import rouge
from transformers import set_seed

from detox import generate_prompt
from detox import jload
from detox.Evaluation import Evaluation
from detox.config import BaseConfig
from detox.config.config import ModelArguments
from detox.inference.inference import Predictor

if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()
    set_seed(ARGS.seed)
    # --------------------------------------------- Load Data -----------------------------------------------
    DEV_DATA = jload(os.path.join(ARGS.processed_data_path, ARGS.data_mode[1], ARGS.train_data_path))[:10]  # [19735:]
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA)))
    logging.warning("creating the formatted data")
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA)))
    logging.warning("\n Train Data sample: {}".format(DEV_DATA[3]))
    print("***" * 10)
    # --------------------------------------------- Create Prompt -----------------------------------------------

    instructed_DEV_DATA = generate_prompt(DEV_DATA, mode="test", use_ppo=False)
    instructed_DEV_DATA = Dataset.from_list(instructed_DEV_DATA)
    logging.warning("\n Dev prompted Data length is: {}".format(len(instructed_DEV_DATA)))
    logging.warning("\n  Dev prompted Data sample is: {}".format((instructed_DEV_DATA[0])))
    logging.warning(f" {len(DEV_DATA)} is dev data len...")
    print("***" * 10)
    print("model_name_or_path", ModelArguments.model_name_or_path)

    # --------------------------------------------- Generate Prediction -----------------------------------------------
    PRED_INS = Predictor(ARGS, instructed_DEV_DATA, DEV_DATA)
    PEFT_MODEL, TOKENIZER = PRED_INS.load_finetuned_model()
    FINAL_LIST = PRED_INS.predict(PEFT_MODEL, TOKENIZER)
    print(FINAL_LIST)
    # --------------------------------------------- Evaluate Prediction -----------------------------------------------
    FINAL_DF = pd.DataFrame(FINAL_LIST)
    evaluation = Evaluation(ARGS, FINAL_DF, ModelArguments.en_fine_tuned_model_name_or_path2)
    evaluation.main()
    print("the Evaluated file is saved")
    print(FINAL_LIST)
    FINAL_DF = pd.DataFrame(FINAL_LIST)
    FINAL_DF.to_csv("Zephfinal_output.csv", index=False)
    print("Out df is saved")
