import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0" 
os.environ["WORLD_SIZE"] = "1"

import random
import anndata
from datasets import DatasetDict
from argparse import ArgumentParser
import numpy as np
from cell2sentence.utils import train_test_split_arrow_ds
from cell2sentence.prompt_formatter import get_cell_sentence_str

from lib import get_multi_cell_groupings_cell_type, get_multi_cell_arrow_ds_cell_type, load_data, calculate_leiden_clusters, find_medoids_from_memberships, findDeltaExpr, get_highly_variable_genes, get_tissue_to_cells, find_centroids
from delta_prompt_formatter import DeltaPromptFormatter
import cell2sentence as cs

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)

def split_to_adata_view(adata, split_ds):
    """
    Build an AnnData view aligned with the split order (LOCAL indices thereafter).
    Requires the split dataset to include a 'row_id' column of global AnnData indices.
    """
    row_ids = split_ds["row_id"]  # global indices into the original AnnData
    return adata[row_ids].copy()


def format_prompts(adata, arrow_ds, args):
    split_ds_dict, _ = train_test_split_arrow_ds(arrow_ds)
    prompt_formatter = DeltaPromptFormatter(
        num_genes=args.num_genes,
        delta_length=args.num_delta,
        random_seed=SEED,
    )

    def get_delta_expr(arrow_split, prompt_formatter):
        adata_view = split_to_adata_view(adata, arrow_split)
        
        tissue_to_cells = get_tissue_to_cells(adata_view)
        tissue_to_centroid = find_centroids(adata_view, tissue_to_cells)

        multi_cell_groups = get_multi_cell_groupings_cell_type(arrow_split)
        multi_cell_ds = get_multi_cell_arrow_ds_cell_type(arrow_split, multi_cell_groups, args.num_cells)
        
        # find delta expressions
        print("Finding delta expressions...")
        delta_pos = findDeltaExpr(
            adata_view, 
            tissue_to_cells, 
            tissue_to_centroid, 
            pos=True,
        )
        delta_neg = findDeltaExpr(
            adata_view, 
            tissue_to_cells, 
            tissue_to_centroid, 
            pos=False,
        )

        # c2s processing
        print("c2s processing")
        num_centroids = len(tissue_to_centroid.values())
        centroids = np.stack(list(tissue_to_centroid.values()), axis=0)

        centroid_adata = anndata.AnnData(
            X=centroids,
            var=adata.var.copy()
        )
        centroid_ds, _ = cs.CSData.adata_to_arrow(
            adata=centroid_adata,
            random_state=SEED,
            sentence_delimiter=" ",      
        )
        delta_pos_ds, _ = cs.CSData.adata_to_arrow(
            adata=delta_pos,
            random_state=SEED,
            sentence_delimiter=" ",
            label_col_names=list(adata_view.obs.columns), 
        )
        delta_neg_ds, _ = cs.CSData.adata_to_arrow(
            adata=delta_neg,
            random_state=SEED,
            sentence_delimiter=" ",
            label_col_names=list(adata_view.obs.columns), 
        )
        
        # prompt formatting
        print("Prompt formatting...")
        formatted_ds = prompt_formatter.format_hf_ds(
            hf_ds=arrow_split,
            multi_cell_indices_ds=multi_cell_ds,
            delta_pos=delta_pos_ds,
            delta_neg=delta_neg_ds,
            centroid_ds=centroid_ds,
            tissue_names=list(tissue_to_centroid.keys())
        )

        print("Finished formatting.")
        
        return formatted_ds
    
    train_formatted_ds = get_delta_expr(split_ds_dict["train"], prompt_formatter)
    val_formatted_ds = get_delta_expr(split_ds_dict["validation"], prompt_formatter)
    test_formatted_ds = get_delta_expr(split_ds_dict["test"], prompt_formatter)

    formatted = DatasetDict({
        "train": train_formatted_ds,
        "validation": val_formatted_ds,
        "test": test_formatted_ds,
    })
    

    save_path = f"{args.save_dir}formatted_{args.num_cells}cells_{args.num_genes}genes_{args.num_delta}delta"
    formatted.save_to_disk(save_path)

    print(save_path)
    return formatted
 

if __name__ == "__main__":
    args = ArgumentParser()
    args.add_argument("--num_cells", type=int, default=10, help="Number of cells per prompt.")
    args.add_argument("--num_genes", type=int, default=500, help="Number of genes to include in each prompt.")
    args.add_argument("--num_delta", type=int, default=50, help="Number of delta genes to include in each prompt.")
    args.add_argument("--save_dir", type=str, default="./c2s_datasets_cell_type/", help="Directory to save Cell2Sentence formatted datasets.")
    args.add_argument("--data_path", type=str, default="../Cell2Sentence_Datasets/dominguez_conde_immune_tissue_two_donors_preprocessed_tutorial_0.h5ad", help="Path to the input data file.")
    args.add_argument("--cluster_id", type=str, default="cell_type", help="Cluster ID to use for delta calculations.")
    args = args.parse_args()
    
    print("Loading data...")
    adata, arrow_ds = load_data(args.data_path, args.save_dir)
    
    print("Formatting prompts...")
    formatted = format_prompts(
        adata, 
        arrow_ds,
        args,
    )
    print("Done!")
    
    ex = formatted["train"][0]
    with open(f"{args.save_dir}/formatted_{args.num_cells}cells_{args.num_genes}genes_{args.num_delta}delta_example_prompt.txt", "w") as f:
        print(ex, file=f)                    
    
    