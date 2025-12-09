from cell2sentence.prompt_formatter import PromptFormatter, get_cell_sentence_str
import numpy as np
from anndata import AnnData
import random
from datasets import Dataset

input_prompt_delta = """The following is a list of up to {delta_length} gene names ordered by descending log-fold-change expression for {num_cells} different {organism} cells, relative to the centroid of {tissue}. Your task is to provide the cell type to which these cells belong based on their gene expression.\n
{multi_cell_sentences}
"""
input_prompt_centroid = """The following is a list of up to {num_genes} gene names ordered by descending log-fold-change expression for the centroid of the {tissue} tissue. Your task is to provide the cell type to which this cell belongs based on its gene expression.\n
{multi_cell_sentences}
"""
response_prompt = "{cell_type}."

class DeltaPromptFormatter(PromptFormatter):
    def __init__(self, num_genes: int = 500, delta_length: int = 100, num_cells: int = 10, random_seed: int = 42):
        random.seed(random_seed)
        
        self.task = "tissue_prediction"
        self.num_genes = num_genes
        self.num_cells = num_cells
        self.delta_length = delta_length
        self.input_prompt_delta = input_prompt_delta
        self.input_prompt_centroid = input_prompt_centroid
        self.response_prompt = response_prompt
        self.input_keys = ["multi_cell_sentences", "num_cells", "num_genes", "tissue", "delta_length", "organism"]
        self.response_keys = ["cell_type"]
        
    def format_hf_ds(
        self, 
        hf_ds,
        multi_cell_indices_ds,
        delta_pos,
        delta_neg,
        centroid_ds,
        tissue_names,
    ):
        model_inputs_list = []
        responses_list = []

        for cell_idx in range(multi_cell_indices_ds.num_rows):
            multi_cell_sample = multi_cell_indices_ds[cell_idx]
            multi_cell_indices = multi_cell_sample["multi_cell_groupings"]
            tissue = multi_cell_sample["tissue"]
            
            multi_cell_str = ""
            for idx, cell_idx in enumerate(multi_cell_indices):
                delta_pos_vector = delta_pos[cell_idx]
                delta_neg_vector = delta_neg[cell_idx]
                pos_cell_sentence, _ = get_cell_sentence_str(delta_pos_vector, num_genes=self.delta_length)
                neg_cell_sentence, _ = get_cell_sentence_str(delta_neg_vector, num_genes=self.delta_length)
                        
                multi_cell_str += f"Cell {idx + 1} delta:\n"
                multi_cell_str += "Positive deltas: " + pos_cell_sentence + ".\n"
                multi_cell_str += "Negative deltas: " + neg_cell_sentence + ".\n"
                        
            multi_cell_sample["multi_cell_sentences"] = multi_cell_str
            multi_cell_sample["num_genes"] = self.num_genes
            multi_cell_sample["num_cells"] = len(multi_cell_indices)
            multi_cell_sample["delta_length"] = self.delta_length

            model_input_str = self.input_prompt_delta.format(**{key: multi_cell_sample[key] for key in self.input_keys})
            response_str = self.response_prompt.format(**{key: multi_cell_sample[key] for key in self.response_keys})

            model_inputs_list.append(model_input_str)
            responses_list.append(response_str)

        for cell_idx in range(centroid_ds.num_rows):
            centroid = centroid_ds[cell_idx]
            centroid_cell_str = get_cell_sentence_str(centroid, num_genes=self.num_genes)

            multi_cell_sample["multi_cell_sentences"] = centroid_cell_str
            multi_cell_sample["num_genes"] = self.num_genes
            multi_cell_sample["num_cells"] = 1
            multi_cell_sample["delta_length"] = self.delta_length
            multi_cell_sample["tissue"] = tissue_names[cell_idx]


            model_input_str = self.input_prompt_centroid.format(**{key: multi_cell_sample[key] for key in self.input_keys})
            response_str = self.response_prompt.format(**{key: multi_cell_sample[key] for key in self.response_keys})

            model_inputs_list.append(model_input_str)
            responses_list.append(response_str)


        # Create formatted Huggingface dataset
        ds_split_dict = {
            "sample_type": [self.task] * len(model_inputs_list),
            "model_input": model_inputs_list,
            "response": responses_list,
        }
        ds = Dataset.from_dict(ds_split_dict)
        return ds