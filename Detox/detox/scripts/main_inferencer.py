import logging
import os
from logging.handlers import RotatingFileHandler

import pandas as pd
from datasets import Dataset
from tqdm import tqdm
from transformers import set_seed

from detox import generate_prompt
from detox.Evaluation import Evaluation
from detox.config import BaseConfig
from detox.config.config import ModelArguments
from detox.inference.inference import Predictor

tqdm.pandas()
# Configure logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# Create a file handler
handler = RotatingFileHandler('training.log', maxBytes=1000000, backupCount=1)
handler.setLevel(logging.INFO)

# Create a logging format
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)

if __name__ == "__main__":
    CONFIG_CLASS = BaseConfig()
    ARGS = CONFIG_CLASS.get_config()
    set_seed(ARGS.seed)
    # --------------------------------------------- Load Data -----------------------------------------------
    df = pd.read_csv(
        '/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Processed/test/sample_submission_test_en.tsv', sep="\t")
    DEV_DATA_EN = df[df['lang0'] == 'hi']
    DEV_DATA_EN = DEV_DATA_EN.to_dict(orient='records')
    print("\n Dev Data type is: {}".format(type(DEV_DATA_EN)))
    print("\n Dev Data sample: {}".format(DEV_DATA_EN[1]))
    logging.warning("\n Dev Data length is: {}".format(len(DEV_DATA_EN)))
    logging.warning("\n Dev Data sample: {}".format(DEV_DATA_EN[1]))
    print("***" * 10)
    # --------------------------------------------- Create Prompt -----------------------------------------------
    instructed_DEV_DATA = generate_prompt(DEV_DATA_EN, mode="test", use_ppo=False)
    logging.warning("\n  Dev prompted Data sample is: {}".format((instructed_DEV_DATA[0])))
    instructed_DEV_DATA = Dataset.from_list(instructed_DEV_DATA)
    logging.warning("\n Dev prompted Data length is: {}".format(len(instructed_DEV_DATA)))
    logging.warning("\n  Dev prompted Data sample is: {}".format((instructed_DEV_DATA[0])))
    logging.warning(f" {len(DEV_DATA_EN)} is dev data len...")
    print("***" * 10)
    print("model_name_or_path", ModelArguments.model_name_or_path)

    # --------------------------------------------- Generate Prediction -----------------------------------------------

    PRED_INS = Predictor(ARGS, instructed_DEV_DATA, DEV_DATA_EN)
    PEFT_MODEL, TOKENIZER = PRED_INS.load_finetuned_model()
    FINAL_LIST = PRED_INS.predict(PEFT_MODEL, TOKENIZER)
    print(FINAL_LIST)
    # --------------------------------------------- Evaluate Prediction -----------------------------------------------
    FINAL_DF = pd.DataFrame(FINAL_LIST)
    EVAL_INS = Evaluation(ARGS, FINAL_DF,
                          os.path.join(ModelArguments.en_fine_tuned_model_name_or_path_final, "hi_test_out33.json"))
    EVAL_INS.main()
    raw_test_file = "/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Submission/sample_submission_test(1).tsv"
    raw_dev_file = "/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Submission/sample_submission_dev(1).tsv"
    existing_df = pd.read_csv(raw_test_file, sep='\t')

    # Assuming out_df is your new DataFrame
    # Merge the existing DataFrame with the new DataFrame, ensuring existing columns are not overwritten
    merged_df = pd.concat([existing_df, FINAL_DF], axis=1)

    # Write the merged DataFrame back to the TSV file
    # merged_df.to_csv(raw_test_file, sep='\t', index=False)
    merged_df.to_csv(os.path.join(ModelArguments.en_fine_tuned_model_name_or_path_final, "hi_test_out33.tsv"), sep='\t',
                     index=False)
    merged_df.to_csv(os.path.join(ModelArguments.en_fine_tuned_model_name_or_path_final, "hi_test_out33.csv"),
                     index=False)
    print("Out df is saved")
    FINAL_DF.to_csv("/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Processed/test/hi_test_en_out.tsv", sep='\t',
                    index=False)
    FINAL_DF.to_csv("/mnt/disk2/maryam.najafi/Project_ParaDetox/Detox/data/Processed/test/hi_test_en_out.csv",
                    index=False)
    print("Out df is saved")
