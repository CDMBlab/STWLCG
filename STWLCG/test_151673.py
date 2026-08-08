from matplotlib import pyplot as plt
from STWLCG_Model import STWLCG
import os
import torch
import pandas as pd
import scanpy as sc
from sklearn import metrics
import numpy as np
import warnings
from preprecess import *
from utils import clustering

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

res_dir = '/tmp/0a-STWLCG/results'
os.makedirs(res_dir, exist_ok=True)

sample_name = 151673
file_fold = '/tmp/0a-STWLCG/data/DLPFC/151673' 
n_clusters = 7

print(f"Loading data from {file_fold}...")
adata = sc.read_visium(file_fold, count_file='filtered_feature_bc_matrix.h5', load_images=True)
adata.var_names_make_unique()

df_meta = pd.read_csv(file_fold + "/metadata.tsv", sep="\t")
de_meta_layer = df_meta['layer_guess']
adata.obs['ground_truth'] = de_meta_layer.values
adata = adata[~pd.isnull(adata.obs['ground_truth'])]

print(f"Data shape: {adata.shape}")
print(f"Number of spots: {adata.n_obs}")

print("\nInitializing STWLCG with adaptive weight control...")
model = STWLCG(
    adata=adata,
    device=device,
    epochs=500,
    dim_output=64,
    n_top_genes=3000,
    n_neighbors=6,
    semantic_neighbors=10,
    edge_dropout=0.1,
    alpha=10,
    beta=0.5,
    gamma=0.5,
    use_semantic_pca=True,
    random_seed=2025
)


print("\nTraining model...")
adata = model.train()


print("\nPerforming clustering...")
clustering(
    adata,
    n_clusters=n_clusters,
    method='mclust',
    radius=50,
    refinement=True,
    key='emb'  
)


ARI = metrics.adjusted_rand_score(adata.obs['STWLCG'], adata.obs['ground_truth'])
NMI = metrics.normalized_mutual_info_score(adata.obs['STWLCG'], adata.obs['ground_truth'])

print(f"\n=== Evaluation Results ===")
print(f"  ARI: {ARI:.4f}")
print(f"  NMI: {NMI:.4f}")


print("\nGenerating visualizations...")


plt.figure(figsize=(8, 6))
sc.pl.spatial(adata, color='STWLCG', show=False, size=1.5,
              title=f'Adaptive STWLCG (ARI={ARI:.3f}, NMI={NMI:.3f})')
plt.axis('off')
plt.savefig(os.path.join(res_dir, 'spatial_clusters.png'), dpi=600, bbox_inches='tight')
plt.close()


plt.figure(figsize=(8, 6))
sc.pl.spatial(adata, color='ground_truth', show=False, size=1.5,
              title='Ground Truth')
plt.axis('off')
plt.savefig(os.path.join(res_dir, 'spatial_ground_truth.png'), dpi=600, bbox_inches='tight')
plt.close()
