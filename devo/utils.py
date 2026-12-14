import torch
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import os
import math
import numpy as np
from time import time
from copy import deepcopy
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
from devo.script_util import get_default_args
from devo.helper import resample,logger,dist_util
from devo.helper.resample import create_named_schedule_sampler

from devo.diffusion import create_diffusion

from devo.train_utils import TrainLoop
from devo.model import get_models
from devo import dataset, sample_utils
from . import dataset
import anndata as ad
import random
import torch
from torch.utils.data import DataLoader, Dataset
import pickle
import os
import zarr
import pandas as pd
from collections import defaultdict
import scanpy as sc
from scipy.stats import pearsonr, wasserstein_distance
from sklearn.metrics import r2_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LinearRegression
from tqdm import tqdm
from numcodecs import Blosc, VLenBytes
import time
import zarr
from zarr.storage import MemoryStore, LocalStore




def _row_chunk(arr, default=1024):
    """Rows per chunk of a test zarr (2026-10-12). The writers below used chunks of ONE row: one file per cell and array (~20,000 files for a 2,500-cell
    pair), and a first read of such files costs ~0.15 s each on this file system. Readers are chunk-agnostic; DEVO_TESTZARR_CHUNK overrides."""
    import os as _os
    return max(1, min(len(arr), int(_os.environ.get('DEVO_TESTZARR_CHUNK', default))))


def interpolate_baseline(frame_id, baseline_dict):
    available_ids = sorted(baseline_dict.keys())

    if frame_id in baseline_dict:
        return baseline_dict[frame_id]  # Exact match

    # Extrapolate left
    if frame_id < available_ids[0]:
        left, right = available_ids[0], available_ids[1]
    # Extrapolate right
    elif frame_id > available_ids[-1]:
        left, right = available_ids[-2], available_ids[-1]
    else:
        # Interpolation
        for i in range(1, len(available_ids)):
            if available_ids[i-1] < frame_id < available_ids[i]:
                left, right = available_ids[i-1], available_ids[i]
                break

    x_left = baseline_dict[left]
    x_right = baseline_dict[right]
    alpha = (frame_id - left) / (right - left)
    x_interp = (1 - alpha) * x_left + alpha * x_right
    return x_interp



def generate_stratified_split_indices(obs, train_frac=0.8, val_frac=0.1, seed=42):
    """
    Generate train/val/test indices with stratification by 'stage'.

    Parameters:
        obs (pd.DataFrame): The obs DataFrame with a 'stage' column
        train_frac (float): Fraction for training set (default: 0.8)
        val_frac (float): Fraction for validation set (default: 0.1)
        seed (int): Random seed (default: 42)

    Returns:
        dict: {
            "train": np.ndarray of indices,
            "val": np.ndarray of indices,
            "test": np.ndarray of indices
        }
    """
    assert "stage" in obs.columns, "'stage' column not found in obs"
    assert train_frac + val_frac < 1.0, "train_frac + val_frac must be < 1.0"

    np.random.seed(seed)
    stage_groups = obs.groupby("stage").groups  # dict of {stage: index array}
    splits = defaultdict(list)

    for stage, idxs in stage_groups.items():
        idxs = np.array(idxs)
        np.random.shuffle(idxs)
        
        n = len(idxs)
        train_end = int(train_frac * n)
        val_end = train_end + int(val_frac * n)

        splits["train"].extend(idxs[:train_end])
        splits["val"].extend(idxs[train_end:val_end])
        splits["test"].extend(idxs[val_end:])

    return {
        "train": np.array(splits["train"]),
        "val": np.array(splits["val"]),
        "test": np.array(splits["test"])
    }

def generate_split_indices(n_obs, train_frac=0.8, val_frac=0.1, seed=42):
    """
    Generate train/val/test indices given total sample size.

    Parameters:
        n_obs (int): Total number of observations
        train_frac (float): Fraction for training set (default: 0.8)
        val_frac (float): Fraction for validation set (default: 0.1)
        seed (int): Random seed (default: 42)

    Returns:
        dict: {
            "train": np.ndarray of indices,
            "val": np.ndarray of indices,
            "test": np.ndarray of indices
        }
    """
    assert train_frac + val_frac < 1.0, "train_frac + val_frac must be < 1.0"

    np.random.seed(seed)
    indices = np.random.permutation(n_obs)

    train_size = int(train_frac * n_obs)
    val_size = int(val_frac * n_obs)

    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size + val_size]
    test_idx = indices[train_size + val_size:]

    return {
        "train": train_idx,
        "val": val_idx,
        "test": test_idx
    }


def save_splits(split_dict, save_path):
    """
    save splits as .npz
    param:
        split_dict: {"train": [...], "val": [...], "test": [...]}
        save_path: 
    """
    np.savez(save_path, train=split_dict["train"], val=split_dict["val"], test=split_dict["test"])
    print(f"Splits saved to {save_path}")
    
def load_splits(split_path):
    data = np.load(split_path)
    return {"train": data["train"], "val": data["val"], "test": data["test"]}

def create_zarr(data_, output_dir, file_type, unique_stages, index_array, 
                batch_size=500, 
                total_cells=150000, 
                file_name_offset=0,
                shift = 6,
                start_num=0,
                unknown=True
               ):

    obs_df = data_.obs
    stage_series = obs_df["stage"].loc[index_array]
    stage_series.index = index_array
    
    grouped = stage_series.groupby(stage_series).groups
    stage_to_indices = {stage: grouped[stage].tolist() for stage in unique_stages if stage in grouped}

    C = data_.shape[1]  # features
    F = len(unique_stages)  # frames
    total_batches = total_cells // batch_size

    for batch_num in range(total_batches):
        video_array = np.zeros((batch_size, F, C), dtype=np.float32)
        stage_array = np.empty((batch_size, F), dtype='U500')
        
        species_array = np.empty((batch_size, F), dtype='U500')
        drug_array = np.empty((batch_size, F), dtype='U500')
        disease_array = np.empty((batch_size, F), dtype='U500')
        growth_factor_array = np.empty((batch_size, F), dtype='U500')
        video_name_array = np.empty((batch_size,), dtype='U500')
        real_cell_type_array = np.empty((batch_size,F), dtype='U500')
        neigh_graph_array = np.empty((batch_size,F), dtype='U500')


        for i in range(batch_size):
            for frame_idx, stage in enumerate(unique_stages):
                candidates = stage_to_indices.get(stage, [])
                if not candidates:
                    continue
                sampled_idx = random.choice(candidates)
                expr = data_[sampled_idx].X.toarray().flatten() if hasattr(data_[sampled_idx].X, "toarray") else data_[sampled_idx].X
                meta = data_.obs.loc[sampled_idx]

                video_array[i, frame_idx] = expr
                stage_array[i, frame_idx] = meta["stage"]
                species_array[i, frame_idx] = meta["species"]
                drug_array[i, frame_idx] = meta["drug"]
                disease_array[i, frame_idx] = meta["disease"]
                growth_factor_array[i, frame_idx] = meta["growth_factor"]
                real_cell_type_array[i, frame_idx] = meta["real_cell_type"]
                neigh_graph_array[i, frame_idx] = meta["neigh_graph"]
                video_name_array[i] = f"{file_type}_video_{batch_num * batch_size + i}"

        # Save this batch to Zarr
        batch_index =start_num+ batch_num * shift  + file_name_offset *2 +0 
        file_name = os.path.join(output_dir, f"batch_{str(batch_index).zfill(4)}.zarr")
        store = zarr.DirectoryStore(file_name)
        root = zarr.group(store=store, overwrite=True)

        root.create_dataset("video", data=video_array, chunks=(_row_chunk(video_array), F, C), dtype=np.float32)
        root.create_dataset("stage", data=stage_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("species", data=species_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("drug", data=drug_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("disease", data=disease_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("growth_factor", data=growth_factor_array, chunks=(_row_chunk(video_array), F), dtype='U200')
        root.create_dataset("real_cell_type", data=real_cell_type_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("video_name", data=video_name_array, chunks=(_row_chunk(video_array),), dtype='U500')
        root.create_dataset("neigh_graph", data=neigh_graph_array, chunks=(_row_chunk(video_array), F), dtype='U500')
       

        print(f"Saved Zarr batch to {file_name}")
        
        if unknown:

            video_array = np.zeros((batch_size, F, C), dtype=np.float32)
            stage_array = np.empty((batch_size, F), dtype='U500')
            species_array = np.empty((batch_size, F), dtype='U500')
            drug_array = np.empty((batch_size, F), dtype='U500')
            disease_array = np.empty((batch_size, F), dtype='U500')
            growth_factor_array = np.empty((batch_size, F), dtype='U500')
            video_name_array = np.empty((batch_size,), dtype='U500')
            real_cell_type_array = np.empty((batch_size,F), dtype='U500')
            neigh_graph_array = np.empty((batch_size,F), dtype='U500')


            for i in range(batch_size):
                for frame_idx, stage in enumerate(unique_stages):
                    candidates = stage_to_indices.get(stage, [])
                    if not candidates:
                        continue
                    sampled_idx = random.choice(candidates)
                    expr = data_[sampled_idx].X.toarray().flatten() if hasattr(data_[sampled_idx].X, "toarray") else data_[sampled_idx].X
                    meta = data_.obs.loc[sampled_idx]

                    video_array[i, frame_idx] = expr
                    stage_array[i, frame_idx] = meta["stage"]
                    species_array[i, frame_idx] = meta["species"]
                    drug_array[i, frame_idx] = meta["drug"]
                    disease_array[i, frame_idx] = meta["disease"]
                    growth_factor_array[i, frame_idx] = meta["growth_factor2"]
                    real_cell_type_array[i, frame_idx] = meta["real_cell_type"]
                    neigh_graph_array[i, frame_idx] = meta["neigh_graph"]
                    video_name_array[i] = f"{file_type}_video_{batch_num * batch_size + i}"

            # Save this batch to Zarr
            batch_index = start_num + batch_num * shift + file_name_offset *2 +1
            file_name = os.path.join(output_dir, f"batch_{str(batch_index).zfill(4)}.zarr")
            store = zarr.DirectoryStore(file_name)
            root = zarr.group(store=store, overwrite=True)

            root.create_dataset("video", data=video_array, chunks=(_row_chunk(video_array), F, C), dtype=np.float32)
            root.create_dataset("stage", data=stage_array, chunks=(_row_chunk(video_array), F), dtype='U50')
            root.create_dataset("species", data=species_array, chunks=(_row_chunk(video_array), F), dtype='U50')
            root.create_dataset("drug", data=drug_array, chunks=(_row_chunk(video_array), F), dtype='U50')
            root.create_dataset("disease", data=disease_array, chunks=(_row_chunk(video_array), F), dtype='U50')
            root.create_dataset("growth_factor", data=growth_factor_array, chunks=(_row_chunk(video_array), F), dtype='U50')
            root.create_dataset("real_cell_type", data=real_cell_type_array, chunks=(_row_chunk(video_array), F), dtype='U500')
            root.create_dataset("video_name", data=video_name_array, chunks=(_row_chunk(video_array),), dtype='U50')
            root.create_dataset("neigh_graph", data=neigh_graph_array, chunks=(_row_chunk(video_array), F), dtype='U500')

            print(f"Saved Zarr batch to {file_name}")
        
def get_trained_model(model_path,tahoe=False,llama=True):
    args = get_default_args()
    args.update({
        #'data_dir': '/hpc/projects/group.quake/siyu/vio_test_set/',
        #'resume_checkpoint':'pretrain_all2',
        #'lr_anneal_steps': 1e8,
        #'log_interval':50,
        'batch_size': 16,
        'save_interval':1e3,
        'model':'Latte_gene',
        'learn_sigma':True,
        'gene_size':  1925,#1909,#4403,#11992,
        'use_embedding': False,
        'hidden_sizes': 2048,
        'num_heads': 8,
        'num_layers':3,
        'model_path':model_path,#best_model.pt' pretrain_all2/model.pt
        'tahoe':tahoe,
        'llama':llama

    })
    model = get_models(args).to(dist_util.dev())

    #ema = deepcopy(model)
    #for p in ema.parameters():
    #        p.requires_grad_(False)

    diffusion = create_diffusion(timestep_respacing="")


    #model.load_state_dict(torch.load(args['model_path']))


    model.load_state_dict(
        dist_util.load_state_dict(args['model_path'])
    )


    model.to(dist_util.dev())
    if args['use_fp16']:
        model.convert_to_fp16()
    model.eval()
    
    return model, diffusion

def get_train_data(output_dir,output_name,disease=False, tahoe=False, llm_model=None,max_samples=2000):
    zarr_dir = output_dir + output_name
    data_ = dataset.MultiZarrDataset(zarr_dir=zarr_dir, use_emd=False, train_mode=False, disease=disease,tahoe = tahoe,llm_model=llm_model)


    sampled_items = []

    
    for i, item in enumerate(data_):
            sampled_items.append(item)
            if len(sampled_items) >= max_samples:
                break

    print('reservoir done')
    videos, frames = [], []
    stage_embs, species_embs, gf_embs, disease_embs, drug_embs, stage_us = [], [], [], [], [], []
    drugs, gfs, diseases, speciess, stages, frame_s, real_cell_types = [], [], [], [], [], [], []


    for item in tqdm(sampled_items, desc="Processing sampled items"):
        video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb, stage_u, drug, gf, disease, species, stage, frame_, real_cell_type = item
        
        videos.append(video)
        frames.append(frame)
        stage_embs.append(stage_emb)
        species_embs.append(species_emb)
        gf_embs.append(gf_emb)
        disease_embs.append(disease_emb)
        drug_embs.append(drug_emb)
        drugs.append(drug)
        gfs.append(gf)
        diseases.append(disease)
        speciess.append(species)
        stages.append(stage)
        frame_s.append(frame_)
        real_cell_types.append(real_cell_type)
        #gene_exps.append(gene_exp)
        stage_us.append(stage_u)

    #print(videos)
    videos = torch.stack(videos).float().to('cuda')          # [B, T, D]
    frames = torch.stack(frames).long().to('cuda')           # [B, T]
    stage_embs = torch.stack(stage_embs).float().to('cuda')          # [B, T, 4096]
    species_embs = torch.stack(species_embs).float().to('cuda')        # [B, T, 4096]
    gf_embs = torch.stack(gf_embs).float().to('cuda')                # [B, T, 4096]
    disease_embs = torch.stack(disease_embs).float().to('cuda')      # [B, T, 4096]
    drug_embs = torch.stack(drug_embs).float().to('cuda')            # [B, T, 4096]
    stage_us = torch.stack(stage_us).float().to('cuda')            # [B, T, 4096]

    drugs = np.stack(drugs)         # [B, T, 4096]
    gfs = np.stack(gfs)          # [B, T, 4096]
    diseases = np.stack(diseases)           # [B, T, 4096]
    speciess = np.stack(speciess)          # [B, T, 4096]
    stages = np.stack(stages)           # [B, T, 4096]
    frame_s = np.stack(frame_s)          # [B, T, 4096]
    real_cell_types = np.stack(real_cell_types)            # [B, T, 4096]
    #gene_exps = np.stack(gene_exps)            # [B, T, 4096]
    
    return videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs, stage_us, drugs , gfs, diseases, speciess, stages, frame_s, real_cell_types#, gene_exps

def get_test_data(output_dir,output_name,disease=False, tahoe=False, llm_model=None):
    zarr_dir = output_dir + output_name
    data_ = dataset.MultiZarrDataset(zarr_dir=zarr_dir, use_emd=False, train_mode=False, disease=disease,tahoe = tahoe,llm_model=llm_model)
    
    videos = []
    frames = []
    stage_embs = []
    stage_us= []
    species_embs = []
    gf_embs = []
    disease_embs = []
    drug_embs = []
    drugs = []
    gfs = []
    diseases = []
    
    speciess = []
    stages = []
    frame_s = []
    real_cell_types = []
    #gene_exps = []
    

    for i,(video, frame, stage_emb, species_emb, gf_emb, disease_emb, drug_emb, stage_u, drug, gf, disease, species, stage, frame_, real_cell_type) in enumerate(data_):

        videos.append(video)
        frames.append(frame)
        stage_embs.append(stage_emb)
        stage_us.append(stage_u)
        species_embs.append(species_emb)
        gf_embs.append(gf_emb)
        disease_embs.append(disease_emb)
        drug_embs.append(drug_emb)
        drugs.append(drug)
        gfs.append(gf)
        diseases.append(disease)
        speciess.append(species)
        stages.append(stage)
        frame_s.append(frame_)
        real_cell_types.append(real_cell_type)
        #gene_exps.append(gene_exp)

    #print(videos)
    videos = torch.stack(videos).float().to('cuda')          # [B, T, D]
    frames = torch.stack(frames).long().to('cuda')           # [B, T]
    stage_embs = torch.stack(stage_embs).float().to('cuda')          # [B, T, 4096]
    stage_us = torch.stack(stage_us).float().to('cuda')          # [B, T,get_test_data 4096]
    species_embs = torch.stack(species_embs).float().to('cuda')        # [B, T, 4096]
    gf_embs = torch.stack(gf_embs).float().to('cuda')                # [B, T, 4096]
    disease_embs = torch.stack(disease_embs).float().to('cuda')      # [B, T, 4096]
    drug_embs = torch.stack(drug_embs).float().to('cuda')            # [B, T, 4096]
    

    drugs = np.stack(drugs)         # [B, T, 4096]
    gfs = np.stack(gfs)          # [B, T, 4096]
    diseases = np.stack(diseases)           # [B, T, 4096]
    speciess = np.stack(speciess)          # [B, T, 4096]
    stages = np.stack(stages)           # [B, T, 4096]
    frame_s = np.stack(frame_s)          # [B, T, 4096]
    real_cell_types = np.stack(real_cell_types)            # [B, T, 4096]
    #gene_exps = np.stack(gene_exps)
    return videos, frames, stage_embs, species_embs, gf_embs, disease_embs, drug_embs,stage_us, drugs , gfs, diseases, speciess, stages, frame_s, real_cell_types#, gene_exps



def create_test_zarr(data_,
                     output_dir,
                     output_name,
                     unique_stages,
                     batch_size
                    ):


    obs_df = data_.obs
    
    stage_series = obs_df["stage"]
    
    grouped = stage_series.groupby(stage_series).groups
    stage_to_indices = {stage: grouped[stage].tolist() for stage in unique_stages if stage in grouped}

    C = data_.shape[1]  # features
    F = len(unique_stages)  # frames

    video_array = np.zeros((batch_size, F, C), dtype=np.float32)
    #gene_exp_array = np.zeros((batch_size, F, data_.shape[1]), dtype=np.float32)

    
    stage_array = np.empty((batch_size, F), dtype='U500')
    species_array = np.empty((batch_size, F), dtype='U500')
    drug_array = np.empty((batch_size, F), dtype='U500')
    disease_array = np.empty((batch_size, F), dtype='U500')
    growth_factor_array = np.empty((batch_size, F), dtype='U500')
    video_name_array = np.empty((batch_size,), dtype='U500')
    real_cell_type_array = np.empty((batch_size,F), dtype='U500')
    neigh_graph_array = np.empty((batch_size,F), dtype='U500')


    # DEVO_EXACT_FRAME0=1: fill frame 0 by walking its candidate pool IN ORDER instead of
    # drawing with replacement. Default (unset) is the historical random.choice path, so no
    # existing caller changes behaviour. Added 2026-08-15: when the caller has already built an
    # exactly balanced frame-0 pool (the T3/T4 seed: 1,000 real E12.5 cells per cell type), the
    # per-row random.choice below re-randomises it -- 12,000 rows collapse to 7,626 distinct
    # cells with Poisson(1) multiplicities and per-type counts scatter 953-1041. Frames >= 1 keep
    # the random path: their expression is overwritten by the model at inference and only their
    # metadata is read, and for ordinary (non-balanced) zarrs the random draw IS the intent.
    _exact0 = os.environ.get("DEVO_EXACT_FRAME0", "").strip() == "1"
    _pool0 = stage_to_indices.get(unique_stages[0], []) if _exact0 else []
    if _exact0 and len(_pool0) != batch_size:
        raise ValueError(
            f"DEVO_EXACT_FRAME0=1 needs frame-0 pool == batch_size, got "
            f"{len(_pool0)} candidates for {batch_size} rows")

    for i in range(batch_size):
        for frame_idx, stage in enumerate(unique_stages):
            candidates = stage_to_indices.get(stage, [])
            
            if not candidates:
                continue
            if _exact0 and frame_idx == 0:
                sampled_idx = _pool0[i]
            else:
                sampled_idx = random.choice(candidates)
            expr = data_[sampled_idx].X.toarray().flatten() if hasattr(data_[sampled_idx].X, "toarray") else data_[sampled_idx].X


            meta = data_.obs.iloc[sampled_idx]

            video_array[i, frame_idx] = expr
            #gene_exp_array[i, frame_idx] = data_.obsm['counts'][sampled_idx].tolist()

            
            stage_array[i, frame_idx] = meta["stage"]
            species_array[i, frame_idx] = meta["species"]
            drug_array[i, frame_idx] = meta["drug"]
            disease_array[i, frame_idx] = meta["disease"]
            growth_factor_array[i, frame_idx] = meta["growth_factor"]
            real_cell_type_array[i, frame_idx] = meta["real_cell_type"]
            neigh_graph_array[i, frame_idx] = meta["neigh_graph"]
            #video_name_array[i] = f"{file_type}_video_{batch_num * batch_size + i}"

    # Save this batch to Zarr
    #batch_index =start_num+ batch_num * shift  + file_name_offset *2 +0 
    file_name = os.path.join(output_dir, f"{output_name}.zarr")
    store = LocalStore(file_name)
    root = zarr.group(store=store, overwrite=True)
    compressor = zarr.codecs.BloscCodec(cname='zstd', clevel=5, shuffle=zarr.codecs.BloscShuffle.shuffle)

    root.create_array("video", 
                      data=video_array, 
                      chunks=(1, F, C), 
                      #dtype=np.float32
                      compressor=compressor
                     )
    #root.create_array("gene_exp", 
   #                   data=gene_exp_array, 
   #                   chunks=(1, F, data_.shape[1]), 
                      #compressor=compressor
                      #dtype=np.float32
                     #)
    root.create_array("stage", data=stage_array, chunks=(1, F))
    root.create_array("species", data=species_array, chunks=(1, F))
    root.create_array("drug", data=drug_array, chunks=(1, F))
    root.create_array("disease", data=disease_array, chunks=(1, F))
    root.create_array("growth_factor", data=growth_factor_array, chunks=(1, F))
    root.create_array("real_cell_type", data=real_cell_type_array, chunks=(1, F))
    root.create_array("video_name", data=video_name_array, chunks=(1,))
    root.create_array("neigh_graph", data=neigh_graph_array, chunks=(1, F))


    print(f"Saved Zarr batch to {file_name}")

    
    
def create_zarr_disease_testsets(data_, 
                                 output_dir, 
                                 file_type, 
                                 fixed_stage, 
                                 fixed_celltype, 
                                 unique_diseases, 
                                 index_array, 
                                 batch_size=500, 
                                 total_cells=150000, 
                                 file_name_offset=0):

    obs_df = data_.obs

    # Filter for fixed stage and cell type
    condition_mask = (obs_df["stage"] == fixed_stage) & (obs_df["real_cell_type"] == fixed_celltype)
    filtered_indices = index_array[condition_mask.loc[index_array].values]

    disease_series = obs_df["disease"].loc[filtered_indices]
    disease_series.index = filtered_indices

    grouped = disease_series.groupby(disease_series).groups
    disease_to_indices = {disease: grouped[disease].tolist() for disease in unique_diseases if disease in grouped}

    C = data_.shape[1]  # features
    F = len(unique_diseases)  # frames (disease conditions)
    total_batches = total_cells // batch_size

    for batch_num in range(total_batches):
        video_array = np.zeros((batch_size, F, C), dtype=np.float32)
        stage_array = np.full((batch_size, F), fixed_stage, dtype='U500')
        species_array = np.empty((batch_size, F), dtype='U500')
        drug_array = np.empty((batch_size, F), dtype='U500')
        disease_array = np.empty((batch_size, F), dtype='U500')
        growth_factor_array = np.empty((batch_size, F), dtype='U500')
        video_name_array = np.empty((batch_size,), dtype='U500')
        real_cell_type_array = np.empty((batch_size,F), dtype='U500')
        neigh_graph_array = np.empty((batch_size,F), dtype='U500')

        for i in range(batch_size):
            for frame_idx, disease in enumerate(unique_diseases):
                candidates = disease_to_indices.get(disease, [])

                if not candidates:
                    continue
                sampled_idx = random.choice(candidates)
                expr = data_[sampled_idx].X.toarray().flatten() if hasattr(data_[sampled_idx].X, "toarray") else data_[sampled_idx].X
                meta = data_.obs.loc[sampled_idx]

                video_array[i, frame_idx] = expr
                species_array[i, frame_idx] = meta["species"]
                drug_array[i, frame_idx] = meta["drug"]
                disease_array[i, frame_idx] = meta["disease"]
                growth_factor_array[i, frame_idx] = meta["growth_factor"]
                video_name_array[i] = f"{file_type}_video_{batch_num * batch_size + i}"
                real_cell_type_array[i, frame_idx] = meta["real_cell_type"]
                neigh_graph_array[i, frame_idx] = meta["neigh_graph"]

        # Save this batch to Zarr
        batch_index = batch_num #* 3 + file_name_offset 
        file_name = os.path.join(output_dir, f"{unique_diseases[1].replace(' ','_').replace('-','_').replace('’','')}_{fixed_celltype.replace(' ','_').replace('-','_')}_batch_{str(batch_index).zfill(4)}.zarr")
        store = zarr.DirectoryStore(file_name)
        root = zarr.group(store=store, overwrite=True)

        root.create_dataset("video", data=video_array, chunks=(_row_chunk(video_array), F, C), dtype=np.float32)
        root.create_dataset("stage", data=stage_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("species", data=species_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("drug", data=drug_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("real_cell_type", data=real_cell_type_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("disease", data=disease_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("growth_factor", data=growth_factor_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("video_name", data=video_name_array, dtype='U500')
        root.create_dataset("neigh_graph", data=neigh_graph_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        print(f"✅ Saved disease-focused Zarr batch to {file_name}")
        
        
        
        
def create_zarr_morphogen_comparison(data_, output_dir, file_type, fixed_stage, 
                                   unique_gf, index_array, 
                                   batch_size=500, 
                                   total_cells=150000, 
                                   file_name_offset=0):

    obs_df = data_.obs

    # Filter for fixed stage and cell type
    condition_mask = obs_df["stage"] == fixed_stage
    filtered_indices = index_array[condition_mask.loc[index_array].values]

    disease_series = obs_df["growth_factor"].loc[filtered_indices]
    disease_series.index = filtered_indices

    grouped = disease_series.groupby(disease_series).groups
    disease_to_indices = {disease: grouped[disease].tolist() for disease in unique_gf if disease in grouped}

    #print(disease_to_indices)
    C = data_.shape[1]  # features
    F = len(unique_gf)  # frames (disease conditions)
    total_batches = total_cells // batch_size

    for batch_num in range(total_batches):
        video_array = np.zeros((batch_size, F, C), dtype=np.float32)
        stage_array = np.full((batch_size, F), fixed_stage, dtype='U500')
        species_array = np.empty((batch_size, F), dtype='U500')
        drug_array = np.empty((batch_size, F), dtype='U500')
        disease_array = np.empty((batch_size, F), dtype='U500')
        growth_factor_array = np.empty((batch_size, F), dtype='U500')
        video_name_array = np.empty((batch_size,), dtype='U500')
        real_cell_type_array = np.empty((batch_size,F), dtype='U500')
        neigh_graph_array = np.empty((batch_size,F), dtype='U500')

        
        for i in range(batch_size):
            for frame_idx, disease in enumerate(unique_gf):
                candidates = disease_to_indices.get(disease, [])
                #print(candidates)
                if not candidates:
                    continue
                sampled_idx = random.choice(candidates)
                expr = data_[sampled_idx].X.toarray().flatten() if hasattr(data_[sampled_idx].X, "toarray") else data_[sampled_idx].X
                meta = data_.obs.loc[sampled_idx]

                video_array[i, frame_idx] = expr
                species_array[i, frame_idx] = meta["species"]
                #print( meta["species"])
                drug_array[i, frame_idx] = meta["drug"]
                disease_array[i, frame_idx] = meta["disease"]
                growth_factor_array[i, frame_idx] = meta["growth_factor"]
                video_name_array[i] = f"{file_type}_video_{batch_num * batch_size + i}"
                real_cell_type_array[i, frame_idx] = meta["real_cell_type"]
                neigh_graph_array[i, frame_idx] = meta["neigh_graph"]

        # Save this batch to Zarr
        batch_index = batch_num #* 3 + file_name_offset 
        file_name = os.path.join(output_dir, f"{unique_gf[1].replace('/','_').replace('+','_')}_batch_{str(batch_index).zfill(4)}.zarr")
        store = zarr.DirectoryStore(file_name)
        root = zarr.group(store=store, overwrite=True)

        #print(species_array)
        #print(species_array.shape)
        
        root.create_dataset("video", data=video_array, chunks=(_row_chunk(video_array), F, C), dtype=np.float32)
        root.create_dataset("stage", data=stage_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("species", data=species_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("drug", data=drug_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("real_cell_type", data=real_cell_type_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("disease", data=disease_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("growth_factor", data=growth_factor_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("video_name", data=video_name_array, dtype='U500')
        root.create_dataset("neigh_graph", data=neigh_graph_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        print(f"✅ Saved disease-focused Zarr batch to {file_name}")


        
def create_disease_zarr(data_, 
                        output_dir, 
                        index_array, 
                        batch_size=500, 
                        total_cells=150000, 
                       ):
    obs_df = data_.obs

    C = data_.shape[1]  # features
    F = 2
    total_batches = total_cells // batch_size
    # Split indices by disease state
    healthy_indices = index_array[obs_df.loc[index_array, "disease"] == "healthy"]
    disease_indices = index_array[obs_df.loc[index_array, "disease"] != "healthy"]
    
    for batch_num in range(total_batches):
        video_array = np.zeros((batch_size, F, C), dtype=np.float32)
        stage_array = np.empty((batch_size, F), dtype='U500')
        species_array = np.empty((batch_size, F), dtype='U500')
        drug_array = np.empty((batch_size, F), dtype='U500')
        disease_array = np.empty((batch_size, F), dtype='U500')
        growth_factor_array = np.empty((batch_size, F), dtype='U500')
        video_name_array = np.empty((batch_size,), dtype='U500')
        real_cell_type_array = np.empty((batch_size,F), dtype='U500')
        neigh_graph_array = np.empty((batch_size,F), dtype='U500')


        for i in range(batch_size):
            try:
                healthy_idx = random.choice(healthy_indices)
                healthy_expr = data_[healthy_idx].X.toarray().flatten() if hasattr(data_[healthy_idx].X, "toarray") else data_[healthy_idx].X
                healthy_meta = obs_df.loc[healthy_idx]

                disease_idx = random.choice(disease_indices)
                disease_expr = data_[disease_idx].X.toarray().flatten() if hasattr(data_[disease_idx].X, "toarray") else data_[disease_idx].X
                disease_meta = obs_df.loc[disease_idx]


                # Fill frame 0: healthy
                video_array[i, 0] = healthy_expr
                stage_array[i, 0] = healthy_meta["stage"]
                species_array[i, 0] = healthy_meta["species"]
                drug_array[i, 0] = healthy_meta["drug"]
                disease_array[i, 0] = healthy_meta["disease"]
                growth_factor_array[i, 0] = healthy_meta["growth_factor"]
                real_cell_type_array[i, 0] = healthy_meta["real_cell_type"]
                neigh_graph_array[i, 0] = healthy_meta["neigh_graph"]

                # Fill frame 1: diseased
                video_array[i, 1] = disease_expr
                stage_array[i, 1] = disease_meta["stage"]
                species_array[i, 1] = disease_meta["species"]
                drug_array[i, 1] = disease_meta["drug"]
                disease_array[i, 1] = disease_meta["disease"]
                growth_factor_array[i, 1] = disease_meta["growth_factor"]
                real_cell_type_array[i, 1] = disease_meta["real_cell_type"]
                neigh_graph_array[i, 1] = disease_meta["neigh_graph"]

                video_name_array[i] = f"disease_video_{batch_num * batch_size + i}"
            except IndexError as e:
                print(f"[WARN] Skipped sample {i} in batch {batch_num} due to insufficient data")
                continue

        # Save this batch to Zarr
        batch_index =  batch_num
        file_name = os.path.join(output_dir, f"batch_{str(batch_index).zfill(4)}.zarr")
        store = zarr.DirectoryStore(file_name)
        root = zarr.group(store=store, overwrite=True)

        root.create_dataset("video", data=video_array, chunks=(_row_chunk(video_array), F, C), dtype=np.float32)
        root.create_dataset("stage", data=stage_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("species", data=species_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("drug", data=drug_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("disease", data=disease_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("growth_factor", data=growth_factor_array, chunks=(_row_chunk(video_array), F), dtype='U200')
        root.create_dataset("real_cell_type", data=real_cell_type_array, chunks=(_row_chunk(video_array), F), dtype='U500')
        root.create_dataset("video_name", data=video_name_array, chunks=(_row_chunk(video_array),), dtype='U500')
        root.create_dataset("neigh_graph", data=neigh_graph_array, chunks=(_row_chunk(video_array), F), dtype='U500')
       

        print(f"Saved Zarr batch to {file_name}")




def evaluate_metrics(x_pred, x_true, baseline_name, frame_id, dataset_name, metric_type, metrics_list):

    pearson, _ = pearsonr(x_pred, x_true)
    cosine = cosine_similarity(x_pred.reshape(1, -1), x_true.reshape(1, -1))[0][0]
    r2 = r2_score(x_true, x_pred)
    wd = wasserstein_distance(x_pred, x_true)

    metrics_list.append({
        'dataset': dataset_name,
        'frame_idx': frame_id,
        'baseline': baseline_name,
        'metric_type': metric_type,
        'cosine_similarity': cosine,
        'pearson_correlation': pearson,
        'wasserstein_distance': wd,
        'r2_score': r2,
    })
    return pearson



def evaluate_devo(llama,model_path,metric_species=None,max_idx=None,metrics=None):
    model, diffusion= get_trained_model(
            model_path=model_path,
            llama = llama
    )
    if llama:
        llm_model= 'Bio-Medical-Llama-3-8B'
    else:
        llm_model= 'GPT'

    videos, frames, stages, species, gfs, diseases, drugs, stage_u, drug_label, gf_label, disease_label, species_label, stage_label, frame_label, cell_type_label = get_test_data(
            output_dir='../datasets/devo_testsets/',
            output_name=f'devo_{metric_species}_test_data.zarr',
            disease = False,
            llm_model = llm_model
        )
    N = videos.shape[0]
    subset_size = 2000
    num_subsets = 1

    assert N >= subset_size * num_subsets, f"Not enough samples ({N}) for {num_subsets} subsets of {subset_size}"

    all_indices = np.arange(N)
    np.random.shuffle(all_indices)

    # Split into subsets
    subset_indices = []
    for i in range(num_subsets):
        idx = all_indices[i*subset_size:(i+1)*subset_size]
        subset_indices.append(idx)


    for i, idx in enumerate(subset_indices):

        videos_ = videos[idx]
        frames_ = frames[idx]
        stages_ = stages[idx]
        stages_u_ = stage_u[idx]
        species_ = species[idx]
        gfs_ = gfs[idx]
        diseases_ = diseases[idx]
        drugs_ = drugs[idx]
        drug_label_ = drug_label[idx]
        gf_label_ = gf_label[idx]
        disease_label_ = disease_label[idx]
        species_label_ = species_label[idx]
        stage_label_ = stage_label[idx]
        frame_label_ = frame_label[idx]
        cell_type_label_ = cell_type_label[idx]


        #gene_exp_ = gene_exp[idx]
        generated_video = []
        start_stage = 0
        #for start_stage in range(max_idx):
            
    
        generated_video = sample_utils.sample_sequence(
            model=model,
            start_scvideo=videos_[:, start_stage, :],
            start_stage=stages_[:, start_stage, :],
            start_stage_u=stages_u_[:, start_stage, :],
            start_frame=frames_[:, start_stage],
            start_species=species_[:, start_stage, :],
            start_growthfactor=gfs_[:, start_stage, :],
            start_disease=diseases_[:, start_stage, :],
            start_drug=drugs_[:, start_stage, :],
            to_generate_frame=frames_[:, start_stage + 1:start_stage + max_idx + 1],
            to_generate_stage=stages_[:, start_stage + 1:start_stage + max_idx + 1, :],
            to_generate_stage_u=stages_u_[:, start_stage + 1:start_stage + max_idx + 1, :],
            to_generate_species=species_[:, start_stage + 1:start_stage + max_idx + 1, :],
            to_generate_disease=diseases_[:, start_stage + 1:start_stage + max_idx + 1, :],
            to_generate_growthfactor=gfs_[:, start_stage + 1:start_stage + max_idx + 1, :],
            to_generate_drug=drugs_[:, start_stage + 1:start_stage + max_idx + 1, :],
            #to_generate_frame=frames_[:, start_stage + 1:start_stage  + 2],
            #to_generate_stage=stages_[:, start_stage + 1:start_stage  + 2, :],
            #to_generate_species=species_[:, start_stage + 1:start_stage  + 2, :],
            #to_generate_disease=diseases_[:, start_stage + 1:start_stage  + 2, :],
            #to_generate_growthfactor=gfs_[:, start_stage + 1:start_stage  + 2, :],
            #to_generate_drug=drugs_[:, start_stage + 1:start_stage  + 2, :],
            diffusion=diffusion,
            num_steps=1000,
            use_ddim=True,
        )
            #generated_video.append(generated_video_)

            
        #generated_video = torch.cat(generated_video, dim=1)
        #print(generated_video.shape)
        #print(stage_label_.shape)
        expr = generated_video.reshape([-1,1925]).detach().cpu().numpy()
        obs = pd.DataFrame({
            'condition': stage_label_[:,1:].reshape(-1) # or any other label, e.g., cell type
        })
        
        #print(expr.shape)
        #print(obs)
        adata = ad.AnnData(X=expr, obs=obs)
        if metric_species=='mouse':
            frame_ids = [0, 1, 1.5, 
             2,3,4, 4.5,
             5,6,7,8,9,10,11,#11.5,
             12,13,14,15,16
            ]
            adata.obs['frame_ids'] = adata.obs['condition'].map({
                        'embryonic day 3.5':0,
                        'embryonic day 4.5':1,
                         'embryonic day 5.25':1.5,
                         'embryonic day 5.5':2,
                         'embryonic day 6.25':3,
                         'embryonic day 6.5':4,
                         'embryonic day 6.75':4.5,
                         'embryonic day 7':5,
                         'embryonic day 7.25':6,
                         'embryonic day 7.5':7,
                         'embryonic day 7.75':8,
                         'embryonic day 8':9,
                         'embryonic day 8.25':10,
                         'embryonic day 8.5a':11,
                         #'embryonic day 8.5b':11.5,
                         'embryonic day 9.5':12,
                        'embryonic day 10.5':13,
                         'embryonic day 11.5':14,
                         'embryonic day 12.5':15,
                         'embryonic day 13.5':16,
            })
            adata.obs['frame_ids'] = pd.Categorical(adata.obs['frame_ids'])

        elif metric_species=='zebrafish':
            frame_ids = [0, 1,1.5, 
             2,3,4,
             4.33,4.66,
             5,6,7,8,
             8.33,8.66,
             9]
            adata.obs['frame_ids'] = adata.obs['condition'].map({
            'hours postfertilization 3.3':0, 
            'hours postfertilization 3.8':1,
            'hours postfertilization 4.3':1.5,
            'hours postfertilization 4.8':2,
            'hours postfertilization 5.3':3, 
            'hours postfertilization 6':4,
            'hours postfertilization 7':4.33, 
            'hours postfertilization 8':4.66,
            'hours postfertilization 9':5, 
            'hours postfertilization 10':6,
            'hours postfertilization 11':7, 
            'hours postfertilization 12':8,
            'hours postfertilization 14':8.33,
            'hours postfertilization 18':8.66,
            'hours postfertilization 24':9
        })
            adata.obs['frame_ids'] = pd.Categorical(adata.obs['frame_ids'])

        elif metric_species=='human':
            frame_ids = [0, 1,2 ]
            adata.obs['frame_ids'] = adata.obs['condition'].map({
            'carnegie stage 12':0, 
            'carnegie stage 13-14':1,
            'carnegie stage 15-16':2
        })
            adata.obs['frame_ids'] = pd.Categorical(adata.obs['frame_ids'])

            
        true_adata = ad.AnnData(X=videos_[:,1:,:].reshape(-1,videos_.shape[2]),obs=obs)
        
        true_adata.obs = adata.obs.copy()

        true_adata.layers['counts'] =true_adata.X 
        true_adata.obs['library'] = 1
        true_adata.obs['batch'] = 0

        
        synthetic_genes = generated_video.detach().cpu().numpy()
        #synthetic_genes = np.log1p(synthetic_genes*1e4)
        
        print("Synthetic gene expression shape:", synthetic_genes.shape)  # (n_cells, n_genes)

        true_data = videos_.copy()
        synthetic_genes = synthetic_genes.reshape([2000,-1,1925])



        top_50_genes_per_group = {}
        
        sc.tl.rank_genes_groups(true_adata, groupby='frame_ids', method='wilcoxon', n_genes=adata.shape[1])
        gene_names = true_adata.uns['rank_genes_groups']['names']  # shape: [n_genes, n_groups]
        for group in true_adata.obs['frame_ids'].unique():
            group_str = str(group)
            top_gene_names = true_adata.uns['rank_genes_groups']['names'][group_str][:50]

            # Convert gene names to indices using var_names
            gene_indices = [true_adata.var_names.get_loc(gene) for gene in top_gene_names]
            top_50_genes_per_group[group] = gene_indices


        #true_data = videos_.detach().cpu().numpy()
        
        
        #true_data = np.log1p((gene_exp_/(gene_exp_.sum(axis=2).reshape([2000,-1,1]))) *1e4 )
    
        if llama:
            model_label = 'devo-llama'
        else:
            model_label = 'devo-gpt'
            
        for idx_ in range(max_idx):
            frame_id = frame_ids[idx_ + 1]
            print(frame_id)

            gf_label_t = gf_label[:,idx_ +1]
            # --- vio ---
            y_t = true_data[:, idx_ + 1, :]#.mean(axis=0)
            y_t_minus_1 = true_data[:, idx_, :]#.mean(axis=0)

            x_vio = synthetic_genes[:, idx_, :]#.detach().cpu().numpy().mean(axis=0)
            
            topk_indices = top_50_genes_per_group[frame_id]
            
            for type__ in np.unique(gf_label_t):
                dataset_name = f'{metric_species}_gf_type_{type__}'

                y_t_ = y_t[gf_label_t==type__]#.mean(axis=0)
                y_t_minus_1_ = y_t_minus_1[gf_label_t==type__]#.mean(axis=0)

                delta_true_ = (y_t_ - y_t_minus_1_).mean(axis=0)
                x_vio_ = x_vio[gf_label_t==type__]#.mean(axis=0)
                delta_vio_ = (x_vio_ - y_t_minus_1_).mean(axis=0)

                x_vio_ = x_vio_.mean(axis=0)
                y_t_minus_1_ = y_t_minus_1_.mean(axis=0)
                y_t_ = y_t_.mean(axis=0)
                

                x_vio_ = torch.tensor(x_vio_).to('cuda')
                y_t_ = torch.tensor(y_t_).to('cuda')
                delta_vio_ = torch.tensor(delta_vio_).to('cuda')
                delta_true_ = torch.tensor(delta_true_).to('cuda')
                        
                evaluate_metrics(x_vio_, y_t_, model_label, frame_id, dataset_name, 'all_gene', metrics)
                evaluate_metrics(delta_vio_, delta_true_, model_label, frame_id, dataset_name, 'delta_all', metrics)
                evaluate_metrics(x_vio_[topk_indices], y_t_[topk_indices], model_label, frame_id, dataset_name, 'DE_top50_scanpy', metrics)
                evaluate_metrics(delta_vio_[topk_indices], delta_true_[topk_indices], model_label, frame_id, dataset_name, 'delta_DE_top50_scanpy', metrics)

            
    return metrics


def get_inferred_data(file_name,model_path, llama=True): 
        
    model, diffusion= get_trained_model(
                model_path=model_path,
                llama = llama
        )
    if llama:
        llm_model= 'Bio-Medical-Llama-3-8B'
    else:
        llm_model= 'GPT'
    

    if llama:
        llm_model= 'Bio-Medical-Llama-3-8B'
    else:
        llm_model= 'GPT'

    videos, frames, stages, species, gfs, diseases, drugs, stage_us, drug_label, gf_label, disease_label, species_label, stage_label, frame_label, cell_type_label = get_test_data(
            output_dir='../datasets/devo_testsets/',
            output_name=file_name,
            disease = False,
            llm_model = llm_model
        )


    max_idx = 1
    start_stage = 0
    generated_video = sample_utils.sample_sequence(
        model=model,
        start_scvideo=videos[:, start_stage, :],
        start_stage=stages[:, start_stage, :],
        start_stage_u=stage_us[:, start_stage, :],
        start_frame=frames[:, start_stage],
        start_species=species[:, start_stage, :],
        start_growthfactor=gfs[:, start_stage, :],
        start_disease=diseases[:, start_stage, :],
        start_drug=drugs[:, start_stage, :],
        to_generate_frame=frames[:, start_stage + 1:start_stage + max_idx + 1],
        to_generate_stage=stages[:, start_stage + 1:start_stage + max_idx + 1, :],
        to_generate_stage_u=stage_us[:, start_stage + 1:start_stage + max_idx + 1, :],
        to_generate_species=species[:, start_stage + 1:start_stage + max_idx + 1, :],
        to_generate_disease=diseases[:, start_stage + 1:start_stage + max_idx + 1, :],
        to_generate_growthfactor=gfs[:, start_stage + 1:start_stage + max_idx + 1, :],
        to_generate_drug=drugs[:, start_stage + 1:start_stage + max_idx + 1, :],
        diffusion=diffusion,
        num_steps=1000,
        use_ddim=True,
    )
    return generated_video, videos, gf_label, cell_type_label
