
# -*- coding: utf-8 -*-

import logging
import os
from logging.handlers import RotatingFileHandler

import pandas as pd
from datasets import Dataset
from tqdm import tqdm
from transformers import set_seed

from detox import generate_prompt
from detox import jload
from detox.Evaluation import Evaluation
from detox.config import BaseConfig
from detox.config.config import ModelArguments
from detox.inference.inference import Predictor

tqdm.pandas()
# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a file handler
handler = RotatingFileHandler('../../logs/training.log', maxBytes=1000000, backupCount=1)
handler.setLevel(logging.INFO)

# Create a logging format
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()
    set_seed(ARGS.seed)
    # --------------------------------------------- Load Data -----------------------------------------------
    test_data_dir = "/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Processed/test/"
    dev_data_dir = "/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Processed/dev"
    DEV_DATA = jload(os.path.join(test_data_dir, "inputs_multilingual_test.json"))
    DEV_DATA_ZH = [json_data for json_data in DEV_DATA if json_data.get('lang') == 'en']
    # DEV_DATA_ZH = [json_data for json_data in DEV_DATA if
    #                json_data.get('lang') == 'ru' or json_data.get('lang') == 'en']
    print(DEV_DATA_ZH)
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA_ZH)))
    logging.warning("creating the formatted data")
    logging.warning("\n Train Data sample: {}".format(DEV_DATA_ZH[1]))
    logging.warning("\n Train Data sample: {}".format(DEV_DATA_ZH[1]))
    print("***" * 10)
    # --------------------------------------------- Create Prompt -----------------------------------------------
    instructed_DEV_DATA = generate_prompt(DEV_DATA_ZH, mode="test", use_ppo=False)
    instructed_DEV_DATA = Dataset.from_list(instructed_DEV_DATA)
    logging.warning("\n Dev prompted Data length is: {}".format(len(instructed_DEV_DATA)))
    # logging.warning("\n  Dev prompted Data sample is: {}".format((instructed_DEV_DATA[0])))
    logging.warning(f" {len(DEV_DATA_ZH)} is dev data len...")
    print("***" * 10)
    print("model_name_or_path", ModelArguments.model_name_or_path)

    # --------------------------------------------- Generate Prediction -----------------------------------------------

    pred_ins = Predictor(ARGS, instructed_DEV_DATA, DEV_DATA_ZH)
    PEFT_MODEL, TOKENIZER = pred_ins.load_finetuned_model()
    FINAL_LIST = pred_ins.predict(PEFT_MODEL, TOKENIZER)
    print(FINAL_LIST)
    # --------------------------------------------- Evaluate Prediction -----------------------------------------------
    FINAL_DF = pd.DataFrame(FINAL_LIST)
    evaluation = Evaluation(ARGS, FINAL_DF,
                            os.path.join(ModelArguments.en_fine_tuned_model_name_or_path, "test_out.json"))
    evaluation.main()
    # print("the Evaluated file is saved")
    # print(FINAL_LIST)
    # FINAL_DF = pd.DataFrame(FINAL_LIST)
    FINAL_DF.to_csv(os.path.join(ModelArguments.en_fine_tuned_model_name_or_path, "test_out.tsv"),
                    sep='\t', index=False)
    FINAL_DF.to_csv(os.path.join(ModelArguments.en_fine_tuned_model_name_or_path, "test_out.csv"),
                    index=False)
    print("Out df is saved")