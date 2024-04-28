# -*- coding: utf-8 -*-

import regex
import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer

from detox import LanguageModelLoader
from detox.config.config import ModelArguments
import re

class PostProcess:
    def __init__(self, generated_sample, text_to_ignore):
        self.generated_sample = generated_sample
        self.text_to_ignore = text_to_ignore

    def ignore_initial_text(self):
        """

        Returns:

        """
        filtered_output = self.generated_sample.replace(self.text_to_ignore, '')
        return "### Detoxified:" + filtered_output

    def extract_response_from_output(self, filtered_text):

        """

        r'### Response:(?:[^#]+|(?R))*### End'

        :param filtered_text:
        :return:
        """
        pattern = r'### Detoxified:(.*?)### End'
        matched = regex.search(pattern, filtered_text, flags=regex.DOTALL)
        if not matched:
            print("The list is empty")
        else:
            matched_text = matched.group(1).strip()
            return matched_text
            # extracted_templates = " ".join(extracted_templates)
            # cleaned_text = extracted_templates.replace('### Detoxified:', '').replace('### End', '').strip()
            # return cleaned_text
    def raw_extract(self, to_be_filtered):
        """

        Args:
            to_be_filtered:

        Returns:

        """
        detoxified_sentence = regex.search(r'### Detoxified:\s*(.*?)(?=\n)', to_be_filtered).group(1)

        return detoxified_sentence#.strip()


    def final_process(self):
        """

        Returns:

        """
        filtered_text = self.ignore_initial_text()
        # extracted = self.raw_extract(filtered_text)
        extracted = self.extract_response_from_output(filtered_text)
        return extracted


class Predictor:
    def __init__(self, args, instructed_data, main_data):
        """

        Args:
            args:
            instructed_data:
            main_data:
        """
        self.args = args
        self.instructed_data = instructed_data
        self.main_data = main_data
        pass

    def predict(self):
        """

        Returns:

        """
        lm_loader = LanguageModelLoader(ModelArguments.model_name_or_path, self.args.mode[1], self.args,
                                        self.instructed_data, self.instructed_data)
        # --------------------------------------------- Run model -----------------------------------------------
        lm_loader.create_bnb_config()
        base_model, _ = lm_loader.setup_model()
        tokenizer = AutoTokenizer.from_pretrained(ModelArguments.fine_tuned_model_name_or_path, add_bos_token=True, trust_remote_code=True)
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

        peft_model = PeftModel.from_pretrained(base_model,ModelArguments.fine_tuned_model_name_or_path)
        peft_model.eval()
        final_list = list()

        for sample, smpl in tqdm(zip(self.instructed_data, self.main_data)):
            config = {
                # "temperature": 0.01,  # Set temperature to 0 to ensure deterministic output
                # "top_k": 0,  # Set top_k to 0 to force the model to choose the most likely token
                "max_new_tokens": len(tokenizer.encode(sample["instruction"])) + len(tokenizer.encode(smpl['toxic_sentence'])),
                # Set max_length to ensure the output has the same length as input
                "repetition_penalty" : 1
            }
            token_sample = tokenizer(sample["instruction"], return_tensors="pt", max_length=self.args.max_length,
                                     truncation=True).to("cuda:0")
            model_output = peft_model.generate(**token_sample, **config, pad_token_id=tokenizer.eos_token_id)
            with (torch.no_grad()):
                #
                results = [tokenizer.decode(gen, skip_special_tokens=True) for gen in model_output]
                print("**" * 100)
                print("aaaaaaaaaaaaaaaaaaaaaaaaaaaaaall samples", results[0])
                print("**" * 100)
                # processed_sample = results[0].replace("Detoxify the following toxic sample and try generate as same length sa given toxic sample.", "")
                # processed_sample =processed_sample.replace("### Detoxified:", "")
                print(sample["instruction"])
                pattern = r"### Detoxified:\s*(.*?)(?=\s*###|$)"
                processed_sample = re.search(pattern, results[0], re.DOTALL).group(1).strip().lower()
                processed_sample=processed_sample.split('.')[0].strip()
                # post_processor = PostProcess(results[0], sample["instruction"])
                # processed_sample = post_processor.final_process()
                # print("The main sample is:", smpl["ru_neutral_comment"])
                # print("Most Similar Choice to the given generated:", processed_sample.split("\n")[0])
                print("The generated sample:", processed_sample)
                # print("The generated sample  with .split \n:", processed_sample.split("\n"[0][-1]))
                final_list.append({"toxic_sentence": smpl["toxic_sentence"], "neutral_sentence": processed_sample})
                # ,"reference": smpl["ru_neutral_comment"]})
        print(final_list)

    print(FINAL_LIST)

    return FINAL_LIST, INPUT_LIST, PREDICTION_LIST, REFERENCE_LIST


if __name__ == '__main__':
    xx = """
    ### Instruction: As a highly proficient multiple-choice question-answering system, your task is to meticulously select the most appropriate response from the provided choice_list for the following question. Please respond after ### Response: Be cautious, as the question's context may pose a distraction. Think deeply before finalizing your choice. Pay equal attention to both correct and incorrect options to enhance your selection skills.
    ### Input Question:
    Everyone called him "Batman," but he knew nothing about bats and thought they were disgusting. He still cherished being referred to as Batman! How is this possible?
    and here is choice lists:
    ### ChoiceList:
    ['He tries to be friendly.', 'He is afraid others will laugh at him.', 'He was the star baseball player.', 'None of above.']
    ### Response:  He was the star baseball player.  ### End Response ### Response:  ### End Response ... (rest of your input)"""  # y = """ Instruction: As a highly proficient multiple-choice question-answering system, your task is to meticulously select the most appropriate response from the provided choice_list for the following question. Please respond after ### Response: Be cautious, as the question's context may pose a distraction. Think deeply before finalizing your choice. Pay equal attention to both correct and incorrect options to enhance your selection skills. """  #  # postprocessor = PostProcess(x, y)  #  # most_similar_choice, most_similar_index = postprocessor.process_generated_output()  # print("Most Similar Choice to the given generated:", most_similar_choice)  # print("Most Similar Index to the given generated:", most_similar_index)  # filtered_text = """  #  ### Response:  ### End.   ### Response:  #  FIVE. Remove the 2 letters F and E from five and you have in which is the Roman numeral for four.  ### End.   ### Response:  #  Take the 5 and subtract 2 from it. This results in the number 3. Now, remove the vertical top part of the digit "3" and you are left with the digit "4."   ### End.   ### Response:  #  Imagine"""  # """  # print("filtered_output is::::::::::::::::::::::\n\n", filtered_text)  #  # # Use a regular expression to find all occurrences of the pattern between '### Response:' and '### End'  #  # extracted_template = re.findall(r'### Response:(.*?)### End', filtered_text, re.DOTALL)  # if not extracted_template:  #     print("The list is empty")  # else:  #     for sample in extracted_template:  #         if not sample:  #             print("Selected sample Null", sample)  #             break  #         else:  #             extracted_response = sample.strip()  #             print("Extracted Response:\n", extracted_response)  #  #  # if extracted_templates:  #     # Extracted response is the first match  #     if len(extracted_templates) > 1:  #         if extracted_templates[0]:  #             extracted_response = extracted_templates[0].strip()  #         else:  #             extracted_templates = extracted_templates[1].strip()  #     else:  #         extracted_response = extracted_templates[0].strip()  #  # print("Extracted Response:\n", extracted_response)  # else:  #     print("ERROR: No match found.")  #     y = """  #      ### Response: ### Response:  #  Chocolate.  ### End.  ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End
# Extracted Response:
#     """
#     x = """
#      ### Response: ### Response:
#  See OH DREfford  ### End.  ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End.   ### End
#     """  # extracted_templates = re.findall(r'### Response:(.*?)### End', xx, re.DOTALL)  #  # # If no matches are found, try the pattern without '### End'  # if not extracted_templates:  #     extracted_templates = re.findall(r'### Response:(.*?)###', xx, re.DOTALL)  #  # # Strip whitespace from the extracted content  # extracted_templates = [template.strip() for template in extracted_templates]  #  # import regex  # pattern = r'### Response:(?:[^#]+|(?R))*### End'  # extracted_templates = regex.findall(pattern, filtered_text, flags=regex.DOTALL)  # print(type(extracted_templates))  # print((extracted_templates))  # xxx= " ".join(extracted_templates)  # cleaned_text = xxx.replace('### Response:', '').replace('### End', '').strip()  # print("ddd",cleaned_text)  #
