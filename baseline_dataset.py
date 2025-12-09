import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
os.environ["WORLD_SIZE"] = "1"

import random
from datasets import DatasetDict
from argparse import ArgumentParser
import numpy as np
from cell2sentence.prompt_formatter import C2SMultiCellPromptFormatter
from cell2sentence.utils import train_test_split_arrow_ds

from lib import get_multi_cell_groupings_cell_type, get_multi_cell_arrow_ds_cell_type, load_data

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)


def format_prompts(num_cells, num_genes, arrow_ds, c2s_save_dir):
	split_ds_dict, _ = train_test_split_arrow_ds(arrow_ds)
	task_name = "tissue_prediction"
	prompt_formatter = C2SMultiCellPromptFormatter(
		task=task_name,
		top_k_genes=num_genes
	)

	def get_cell_sentence_expr(arrow_split, prompt_formatter):
		batch_tissue_to_cell_indices_dict = get_multi_cell_groupings_cell_type(arrow_split)
	
		multi_cell_arrow_ds = get_multi_cell_arrow_ds_cell_type(arrow_split, batch_tissue_to_cell_indices_dict, num_cells)
	
		formatted_ds = prompt_formatter.format_hf_ds(
			hf_ds=arrow_split,
			multi_cell_indices_ds=multi_cell_arrow_ds
		)

		return formatted_ds
	
	train_formatted_ds = get_cell_sentence_expr(split_ds_dict["train"], prompt_formatter)
	val_formatted_ds = get_cell_sentence_expr(split_ds_dict["validation"], prompt_formatter)
	test_formatted_ds = get_cell_sentence_expr(split_ds_dict["test"], prompt_formatter)
 
	formatted = DatasetDict({
		"train": train_formatted_ds,
		"validation": val_formatted_ds,
		"test": test_formatted_ds,
	})

	save_path = f"{c2s_save_dir}/formatted_{num_cells}cells_{num_genes}genes"
	formatted.save_to_disk(save_path)
	return formatted
 

if __name__ == "__main__":
	data_path = "../Cell2Sentence_Datasets/dominguez_conde_immune_tissue_two_donors_preprocessed_tutorial_0.h5ad"
	save_dir = "./c2s_datasets_cell_type/"
	print("Loading data...")
	_, arrow_ds = load_data(data_path, save_dir)

	print("Formatting prompts...")
	print("Formatting 10 cells, 500 genes...")
	format_prompts(10, 500, arrow_ds, c2s_save_dir=save_dir)
	print("Done!")
    
