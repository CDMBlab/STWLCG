import os
import ot
import torch
import random
import numpy as np
import scanpy as sc
import scipy.sparse as sp
from torch.backends import cudnn
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
from sklearn.neighbors import kneighbors_graph
from sklearn.decomposition import PCA


def permutation(feature):
    ids = np.arange(feature.shape[0])
    ids = np.random.permutation(ids)
    feature_permutated = feature[ids]
    return feature_permutated


def preprocess(adata, n_top_genes):
    sc.pp.highly_variable_genes(adata, flavor="seurat_v3", n_top_genes=n_top_genes)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=False, max_value=10)


def get_feature(adata):
    adata_Vars = adata[:, adata.var['highly_variable']]
    if isinstance(adata_Vars.X, csc_matrix) or isinstance(adata_Vars.X, csr_matrix):
        feat = adata_Vars.X.toarray()[:, ]
    else:
        feat = adata_Vars.X[:, ]
    adata.obsm['feat'] = feat


def construct_interaction(adata, n_neighbors=6, edge_dropout=0.05):

    position = adata.obsm['spatial']

    distance_matrix = ot.dist(position, position, metric='euclidean')
    n_spot = distance_matrix.shape[0]
    adata.obsm['distance_matrix'] = distance_matrix

    interaction = np.zeros([n_spot, n_spot])

    for i in range(n_spot):
        vec = distance_matrix[i, :]
        distance = vec.argsort()

        for t in range(1, n_neighbors + 1):
            y = distance[t]
            interaction[i, y] = 1

    adj_struct = interaction
    adj_struct = adj_struct + adj_struct.T
    adj_struct = np.where(adj_struct > 1, 1, adj_struct)

    adj_struct_aug = perturb_adjacency(adj_struct.copy(), edge_dropout=edge_dropout)

    adata.obsm['adj_struct'] = adj_struct
    adata.obsm['adj_struct_aug'] = adj_struct_aug

    return adj_struct, adj_struct_aug


def perturb_adjacency(adj, edge_dropout=0.05):


    n = adj.shape[0]
    adj_aug = adj.copy()

    edges = np.argwhere(adj_aug > 0)
    np.random.shuffle(edges)

    drop_num = int(len(edges) * edge_dropout)

    for i in range(min(drop_num, len(edges))):
        u, v = edges[i]

        adj_aug[u, v] = 0
        adj_aug[v, u] = 0

    return adj_aug


def construct_semantic_graph(
        adata,
        n_neighbors=6,
        use_pca=True,
        pca_components=30,
        sim_threshold=0.6):



    from sklearn.metrics.pairwise import cosine_similarity

    if 'feat' not in adata.obsm.keys():
        get_feature(adata)

    feat = adata.obsm['feat']

    if use_pca and feat.shape[1] > pca_components:
        pca = PCA(n_components=min(pca_components, feat.shape[1]))
        feat = pca.fit_transform(feat)

    knn_graph = kneighbors_graph(
        feat,
        n_neighbors=n_neighbors,
        metric='cosine',
        include_self=False,
        mode='distance'
    ).toarray()

    sim_matrix = cosine_similarity(feat)

    adj_semantic = np.zeros_like(knn_graph)

    rows, cols = np.where(knn_graph > 0)

    for i, j in zip(rows, cols):
        if sim_matrix[i, j] > sim_threshold:
            adj_semantic[i, j] = 1
            adj_semantic[j, i] = 1

    adata.obsm['adj_semantic'] = adj_semantic

    return adj_semantic


def normalize_adj(adj):

    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    adj = adj.dot(d_mat_inv_sqrt).transpose().dot(d_mat_inv_sqrt)
    return adj.toarray()


def preprocess_adj(adj):

    adj_normalized = normalize_adj(adj) + np.eye(adj.shape[0])
    return adj_normalized


def preprocess_all_adjacencies(adata):

    if 'adj_struct' in adata.obsm.keys():
        adj_struct = preprocess_adj(adata.obsm['adj_struct'])
        adata.obsm['adj_struct_norm'] = adj_struct


    if 'adj_struct_aug' in adata.obsm.keys():
        adj_struct_aug = preprocess_adj(adata.obsm['adj_struct_aug'])
        adata.obsm['adj_struct_aug_norm'] = adj_struct_aug


    if 'adj_semantic' in adata.obsm.keys():
        adj_semantic = preprocess_adj(adata.obsm['adj_semantic'])
        adata.obsm['adj_semantic_norm'] = adj_semantic

    return adata


def fix_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cudnn.deterministic = True
    cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
