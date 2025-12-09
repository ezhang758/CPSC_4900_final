# from tqdm import tqdm
from datasets import Dataset, load_from_disk
import os
import anndata
import cell2sentence as cs
import random
import numpy as np
import scanpy as sc
from typing import Dict, Iterable, Optional, List, Tuple
from anndata import AnnData
from scipy import sparse    
from collections import defaultdict

SEED = 1234
random.seed(SEED)
np.random.seed(SEED)


def normalize_data(adata: AnnData) -> AnnData:
    sc.pp.filter_cells(adata, min_genes=200)
    sc.pp.filter_genes(adata, min_cells=3)
    # Count normalization
    sc.pp.normalize_total(adata)
    # Lop1p transformation with base 10 - base 10 is important for C2S transformation!
    sc.pp.log1p(adata, base=10)  
    return adata
    
    
def load_data(input_path, c2s_save_dir, c2s_save_name="dominguez_immune_tissue_dataset"):
    save_dir = os.path.join(c2s_save_dir, c2s_save_name)
    try:
        print("Loading existing C2S arrow dataset from disk...")
        adata = anndata.read_h5ad(f"{save_dir}.h5ad")
        arrow_ds = load_from_disk(save_dir)
    except Exception:
        print("Creating C2S arrow dataset from AnnData...")
        adata = anndata.read_h5ad(input_path)
        adata.obs = adata.obs[["cell_type","tissue","batch_condition","organism","sex"]]
        adata.obs["row_id"] = np.arange(adata.n_obs, dtype=int)
        # normalization already done in preprocessing step

        arrow_ds, vocabulary = cs.CSData.adata_to_arrow(
            adata=adata,
            random_state=SEED,
            sentence_delimiter=" ",
            label_col_names=list(adata.obs.columns),  # includes row_id
        )
        cs.CSData.csdata_from_arrow(
            arrow_dataset=arrow_ds,
            vocabulary=vocabulary,
            save_dir=c2s_save_dir,
            save_name=c2s_save_name,
            dataset_backend="arrow",
        )
        adata.write_h5ad(f"{save_dir}.h5ad")
        
    return adata, arrow_ds


def get_multi_cell_groupings(hf_ds):
    batch_tissue_to_cell_indices_dict = {}
    for sample_idx in range(hf_ds.num_rows):
        # Load sample, get batch sample and tissue type
        sample = hf_ds[sample_idx]
        batch_sample = sample["batch_condition"]
        tissue_type = sample["tissue"]

        # If new batch sample and tissue type combination is found, add to dictionary
        if (batch_sample, tissue_type) not in batch_tissue_to_cell_indices_dict:
            batch_tissue_to_cell_indices_dict[(batch_sample, tissue_type)] = []

        # Add sample index to dictionary
        batch_tissue_to_cell_indices_dict[(batch_sample, tissue_type)].append(sample_idx)
    return batch_tissue_to_cell_indices_dict


def get_multi_cell_groupings_cell_type(hf_ds):
    celltype_tissue_to_cell_indices_dict = {}
    for sample_idx in range(hf_ds.num_rows):
        # Load sample, get batch sample and tissue type
        sample = hf_ds[sample_idx]
        cell_type = sample["cell_type"]
        tissue_type = sample["tissue"]

        # If new batch sample and tissue type combination is found, add to dictionary
        if (cell_type, tissue_type) not in celltype_tissue_to_cell_indices_dict:
            celltype_tissue_to_cell_indices_dict[(cell_type, tissue_type)] = []

        # Add sample index to dictionary
        celltype_tissue_to_cell_indices_dict[(cell_type, tissue_type)].append(sample_idx)
    return celltype_tissue_to_cell_indices_dict



def get_multi_cell_arrow_ds(hf_ds, batch_tissue_to_cell_indices_dict, num_cells, skip_small_samples=False):
    """
    Function to take in a Huggingface cell sentence arrow dataset and a dictionary 
    mapping a tuple of (batch sample, tissue type) to a list of cell indices, and 
    return a new arrow dataset containing the multi-cell groupings.
    """
    # Initialize list to store multi-cell groupings, each element is a list of n cell indices
    multi_cell_groupings_list = []
    batch_sample_labels = []
    tissue_type_labels = []
    organism_labels = []

    # Loop through each sample in original dataset - keeps number of overall samples (roughly) the same
    for sample_idx in range(hf_ds.num_rows):
        sample = hf_ds[sample_idx]
        batch_sample = sample["batch_condition"]
        tissue_type = sample["tissue"]

        # Retrieve list of cell indices for this batch sample and tissue type
        sample_key = (batch_sample, tissue_type)
        all_cell_indices = batch_tissue_to_cell_indices_dict[sample_key]
        if len(all_cell_indices) <= num_cells:
            # If there are less than n cells for this batch sample and tissue type, we will sample with replacement.
            #  Note that another option here would be to just skip this sample.
            if skip_small_samples:
                continue
            sampled_cell_indices = random.choices(all_cell_indices, k=num_cells)
        else:
            # If there are n or more cells for this batch sample and tissue type, we will sample without replacement
            sampled_cell_indices = random.sample(all_cell_indices, k=num_cells)

        # Add list of sampled cell indices to multi-cell groupings list
        multi_cell_groupings_list.append(sampled_cell_indices)
        batch_sample_labels.append(sample["batch_condition"])
        tissue_type_labels.append(sample["tissue"])
        organism_labels.append(sample["organism"])  # all cells should be of the same organism

    multi_cell_groupings_ds = Dataset.from_dict({
        "multi_cell_groupings": multi_cell_groupings_list,
        "batch_label": batch_sample_labels,
        "tissue": tissue_type_labels,
        "organism": organism_labels,
    })
    return multi_cell_groupings_ds


def get_multi_cell_arrow_ds_cell_type(hf_ds, cluster_tissue_to_cell_indices_dict, num_cells, skip_small_samples=False):
    """
    Function to take in a Huggingface cell sentence arrow dataset and a dictionary 
    mapping a tuple of (cell type, cluster id, tissue type) to a list of cell indices, and 
    return a new arrow dataset containing the multi-cell groupings.
    """
    # Initialize list to store multi-cell groupings, each element is a list of n cell indices
    multi_cell_groupings_list = []
    cell_type_labels = []
    tissue_type_labels = []
    organism_labels = []

    # Loop through each sample in original dataset - keeps number of overall samples (roughly) the same
    for sample_idx in range(hf_ds.num_rows):
        sample = hf_ds[sample_idx]
        cell_type = sample["cell_type"]
        tissue_type = sample["tissue"]

        # Retrieve list of cell indices for this batch sample and tissue type
        sample_key = (cell_type, tissue_type)
        all_cell_indices = cluster_tissue_to_cell_indices_dict[sample_key]
        if len(all_cell_indices) <= num_cells:
            # If there are less than n cells for this batch sample and tissue type, we will sample with replacement.
            #  Note that another option here would be to just skip this sample.
            if skip_small_samples:
                continue
            sampled_cell_indices = random.choices(all_cell_indices, k=num_cells)
        else:
            # If there are n or more cells for this batch sample and tissue type, we will sample without replacement
            sampled_cell_indices = random.sample(all_cell_indices, k=num_cells)

        # Add list of sampled cell indices to multi-cell groupings list
        multi_cell_groupings_list.append(sampled_cell_indices)
        cell_type_labels.append(cell_type)
        tissue_type_labels.append(tissue_type)
        organism_labels.append(sample["organism"])  # all cells should be of the same organism

    multi_cell_groupings_ds = Dataset.from_dict({
        "multi_cell_groupings": multi_cell_groupings_list,
        "cell_type": cell_type_labels,
        "tissue": tissue_type_labels,
        "organism": organism_labels,
    })
    return multi_cell_groupings_ds


def get_multi_cell_arrow_ds_cell_type_n_samples(
    hf_ds,
    cell_to_cluster,
    cluster_tissue_to_cell_indices_dict,
    num_cells,
    n_samples: int = 50000,
    skip_small_samples=False,
):
    """
    Make a Dataset of multi-cell groupings, sampling FAIRLY ACROSS CELL TYPES ONLY.

    Fairness:
      - each cell_type is selected ~equally often
      - within a cell_type, (cluster_id, tissue) keys are chosen uniformly at random

    Args:
      hf_ds: HuggingFace dataset with fields incl. cell_type, tissue, organism
      cell_to_cluster: dict mapping global cell idx -> cluster id
      cluster_tissue_to_cell_indices_dict:
          dict mapping (cell_type, cluster_id, tissue) -> list[int] cell indices
      num_cells: number of cells per multi-cell grouping
      n_samples: number of multi-cell groupings to generate
      skip_small_samples: if True, remove keys with < num_cells cells
      seed: RNG seed for reproducibility

    Returns:
      Dataset with n_samples rows.
    """
    rng = random.Random(SEED)

    # ---- group keys by cell type ----
    ct_to_keys = defaultdict(list)
    for key, idxs in cluster_tissue_to_cell_indices_dict.items():
        ct, clust, tissue = key
        if skip_small_samples and len(idxs) < num_cells:
            continue
        ct_to_keys[ct].append(key)

    cell_types = list(ct_to_keys.keys())
    if len(cell_types) == 0:
        raise ValueError("No cell types available after filtering.")

    # ---- fair cell-type picks: round-robin over shuffled cell types ----
    rng.shuffle(cell_types)
    ct_picks = [cell_types[i % len(cell_types)] for i in range(n_samples)]

    # ---- build outputs ----
    multi_cell_groupings_list = []
    cell_type_labels = []
    cluster_id_labels = []
    tissue_type_labels = []
    organism_labels = []

    for ct in ct_picks:
        keys_for_ct = ct_to_keys[ct]
        if len(keys_for_ct) == 0:
            # shouldn't happen, but be safe
            continue

        # pick a (cluster, tissue) key within this cell type uniformly
        key = rng.choice(keys_for_ct)
        cell_type, cluster_id, tissue_type = key
        all_cell_indices = cluster_tissue_to_cell_indices_dict[key]

        if len(all_cell_indices) < num_cells:
            sampled_cell_indices = rng.choices(all_cell_indices, k=num_cells)
        else:
            sampled_cell_indices = rng.sample(all_cell_indices, k=num_cells)

        multi_cell_groupings_list.append(sampled_cell_indices)
        cell_type_labels.append(cell_type)
        cluster_id_labels.append(cluster_id)
        tissue_type_labels.append(tissue_type)
        organism_labels.append(hf_ds[int(sampled_cell_indices[0])]["organism"])

    return Dataset.from_dict({
        "multi_cell_groupings": multi_cell_groupings_list,
        "cell_type": cell_type_labels,
        "cluster_id": cluster_id_labels,
        "tissue": tissue_type_labels,
        "organism": organism_labels,
    })


def get_multi_cell_arrow_ds_cell_type_n_samples_uniform(
    hf_ds,
    cell_to_cluster,
    cluster_tissue_to_cell_indices_dict,
    num_cells,
    n_samples,
    skip_small_samples=False,
    seed: int = 0,
):
    """
    Make a Dataset of multi-cell groupings.

    Args:
      hf_ds: HuggingFace dataset with fields: cell_type, tissue, organism, etc.
      cell_to_cluster: dict mapping global cell idx -> cluster id
      cluster_tissue_to_cell_indices_dict:
          dict mapping (cell_type, cluster_id, tissue) -> list[int] cell indices
      num_cells: number of cells per multi-cell grouping
      n_samples: number of multi-cell groupings to generate
      skip_small_samples: if True, skip groups with < num_cells cells (no replacement)
      seed: RNG seed for reproducibility

    Returns:
      Dataset with n_samples rows.
    """
    rng = random.Random(seed)

    # All available groups
    sample_keys = list(cluster_tissue_to_cell_indices_dict.keys())
    if len(sample_keys) == 0:
        raise ValueError("cluster_tissue_to_cell_indices_dict is empty.")

    # Optionally filter out too-small groups entirely
    if skip_small_samples:
        sample_keys = [
            k for k in sample_keys
            if len(cluster_tissue_to_cell_indices_dict[k]) >= num_cells
        ]
        if len(sample_keys) == 0:
            raise ValueError("No groups left after skip_small_samples filtering.")

    # Fair group selection: round-robin over shuffled keys
    picks = []
    # shuffle once for randomness, then cycle
    rng.shuffle(sample_keys)
    for i in range(n_samples):
        picks.append(sample_keys[i % len(sample_keys)])

    # Build outputs
    multi_cell_groupings_list = []
    cell_type_labels = []
    cluster_id_labels = []
    tissue_type_labels = []
    organism_labels = []

    for key in picks:
        cell_type, cluster_id, tissue_type = key
        all_cell_indices = cluster_tissue_to_cell_indices_dict[key]

        if len(all_cell_indices) < num_cells:
            # sample with replacement unless skipping is enforced (already filtered above)
            sampled_cell_indices = rng.choices(all_cell_indices, k=num_cells)
        else:
            sampled_cell_indices = rng.sample(all_cell_indices, k=num_cells)

        multi_cell_groupings_list.append(sampled_cell_indices)
        cell_type_labels.append(cell_type)
        cluster_id_labels.append(cluster_id)
        tissue_type_labels.append(tissue_type)

        # organism: take from any cell in the group (all should match)
        # easiest: look up the first cell index in hf_ds
        organism_labels.append(hf_ds[int(sampled_cell_indices[0])]["organism"])

    return Dataset.from_dict({
        "multi_cell_groupings": multi_cell_groupings_list,
        "cell_type": cell_type_labels,
        "cluster_id": cluster_id_labels,
        "tissue": tissue_type_labels,
        "organism": organism_labels,
    })

def calculate_leiden_clusters(
    adata: AnnData,
    cluster_id: str,
    id: str,
    cluster_to_cells: Dict[Tuple[str, str], List[int]],
    cell_to_cluster: Dict[int, int],
    n_neighbors: int = 15,
    n_pcs: int = 20,
    metric: str = "cosine",
    resolution: float = 0.1,
    min_cells_for_leiden: int = 10,
) -> None:
    """
    Run neighbors + Leiden on cells with adata.obs[cluster_id] == id
    Mutates:
      - cluster_to_cells[(id, cluster_label)] = [GLOBAL adata row indices]
      - cell_to_cluster[global_idx] = int(cluster_label)
    Returns: None (in-place updates).
    """
    mask = (adata.obs[cluster_id].astype(str).values == str(id))
    idx_global = np.where(mask)[0]
    n = int(idx_global.size)
    if n == 0:
        return

    if n < min_cells_for_leiden:
        cluster_to_cells[(id, "0")] = idx_global.tolist()
        for g in idx_global:
            cell_to_cluster[int(g)] = 0
        return

    adata_mask = adata[idx_global].copy()

    sc.pp.neighbors(adata_mask, n_neighbors=n_neighbors, n_pcs=n_pcs, metric=metric)
    sc.tl.leiden(adata_mask, resolution=resolution, key_added="leiden")
    labels_local = adata_mask.obs["leiden"].astype(str).to_numpy()

    # Aggregate memberships and fill mappings
    for lab in np.unique(labels_local):
        local_idx = np.where(labels_local == lab)[0]
        global_idxs = idx_global[local_idx].tolist()
        cluster_to_cells[(id, lab)] = global_idxs
        ilab = int(lab)  # Leiden labels are strings like "0","1",...
        for g in global_idxs:
            cell_to_cluster[int(g)] = ilab
    return 


def get_highly_variable_genes(
    adata: AnnData,
    cells: List[int],
    n_genes: int = 2000,
):
    '''
    Input: 
    - adata
    - list of cell idxs of cells within the same cell type cluster
    - number of genes to return
    Output: list of top n_genes variable gene names
    '''
    if len(cells) == 0:
        return []

    # Subset to selected cells
    X_sub = adata.X[cells, :]

    # Compute variance per gene
    X_sub = X_sub.tocsc().astype(np.float64)
    nnz = np.diff(X_sub.indptr)  # nonzeros per gene

    mean_nz = np.zeros(X_sub.shape[1], dtype=np.float64)
    mean_sq_nz = np.zeros(X_sub.shape[1], dtype=np.float64)

    for j in range(X_sub.shape[1]):
        start, end = X_sub.indptr[j], X_sub.indptr[j+1]
        if start == end:
            continue
        data = X_sub.data[start:end]
        mean_nz[j] = data.mean()
        mean_sq_nz[j] = (data**2).mean()

    var = mean_sq_nz - mean_nz**2

    # Get indices of top-variance genes
    top_idx = np.argsort(var)[::-1][:n_genes]

    return adata.var_names[top_idx].tolist()


def find_medoids_from_memberships(
    adata: AnnData,
    cluster_to_cells: Dict[Tuple[str, str], List[int]],   
    embedding_key: str = "X_pca",
    skip_labels: Optional[Iterable[str]] = ("-1",),
) -> Dict[Tuple[str, str], int]:
    """
    Update cluster_to_medoids with medoids computed from memberships.
    Medoid = cell (GLOBAL index) closest to centroid in `adata.obsm[embedding_key]`.
    """
    E = adata.obsm[embedding_key]
    if hasattr(E, "toarray"):  # handle sparse embeddings
        E = E.toarray()
    E = np.asarray(E)

    skip = set(skip_labels or ())
    cluster_to_medoids = {}
    for (id, lab), global_idxs in cluster_to_cells.items():
        if lab in skip or not global_idxs:
            continue

        idx = np.asarray(global_idxs, dtype=int)
        M = E[idx]                     
        centroid = M.mean(axis=0)
        d2 = np.sum((M - centroid) ** 2, axis=1)
        j_local = int(np.argmin(d2))
        cluster_to_medoids[(id, lab)] = int(idx[j_local]) 

    return cluster_to_medoids


def get_tissue_to_cells(adata: AnnData) -> Dict[str, List[int]]:
    tissue_to_cells = {}

    tissues = adata.obs["tissue"].astype(str).values
    for tissue in np.unique(tissues):
        idxs = np.where(tissues == tissue)[0].tolist()
        tissue_to_cells[tissue] = idxs

    return tissue_to_cells


def find_centroids(
    adata: AnnData,
    tissue_to_cells: Dict[str, List[int]],  
) -> Dict[str, np.ndarray]:
    """
    Update cluster_to_medoids with medoids computed from memberships.
    Medoid = cell (GLOBAL index) closest to centroid in `adata.obsm[embedding_key]`.
    """
    X = adata.X
    tissue_to_centroid: Dict[str, np.ndarray] = {}

    for tissue, idxs in tissue_to_cells.items():
        idx = np.asarray(idxs, dtype=int)
        X_sub = X[idx, :]

        if sparse.issparse(X_sub):
            centroid = np.asarray(X_sub.mean(axis=0)).ravel()
        else:
            centroid = np.asarray(X_sub).mean(axis=0)

        tissue_to_centroid[tissue] = centroid

    return tissue_to_centroid


def findDeltaExpr(
    adata: AnnData,
    tissue_to_cells: Dict[str, List[int]],
    tissue_to_centroid: Dict[str, np.ndarray],
    pos: bool = True,
) -> AnnData:
    """
    Compute per-cell delta expression relative to the cluster medoid, per (cell_type, cluster_idx).
    For each cluster, we keep only positive deltas and then threshold each gene by
    mean + stddev * std computed over the cluster's delta rows.
    cluster_to_cells: (cell_type, cluster_idx) -> list[cell_idx]
    cluster_to_medoid: (cell_type, cluster_idx) -> medoid_cell_idx
    
    If highly_variable_genes is provided, only keep deltas for those genes per cluster.
    """
    X = adata.X
    n_cells_total, n_genes_total = X.shape

    out = sparse.lil_matrix((n_cells_total, n_genes_total),
                            dtype=getattr(X, "dtype", np.float32))

    for tissue, cells in tissue_to_cells.items():
        centroid = tissue_to_centroid[tissue]
        # print(centroid.shape)

        # Build submatrix for this cluster's cells
        X_sub = X[cells]
        centroid_tile = sparse.csr_matrix(np.tile(centroid, (len(cells), 1)))
        sub = (X_sub - centroid_tile) if pos else (centroid_tile - X_sub)

        # Zero out negatives
        sub = sub.tocsr()
        sub.data[sub.data < 0.0] = 0.0
        sub.eliminate_zeros()

        # Write back
        out[cells, :] = sub.tocsr()

    adata_delta = out.tocsr()

    ad = anndata.AnnData(X=adata_delta,
                         obs=adata.obs.copy(),
                         var=adata.var.copy())
    ad.uns = dict(adata.uns)
    ad.obsm = dict(adata.obsm)
    ad.varm = dict(adata.varm)

    return ad
