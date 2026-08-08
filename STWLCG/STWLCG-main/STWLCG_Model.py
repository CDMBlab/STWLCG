import torch
import time
import random
import numpy as np
import sys
import copy
from preprecess import *
from model import *
from tqdm import tqdm
from torch import nn, cdist
import torch.nn.functional as F
from scipy.sparse.csc import csc_matrix
from scipy.sparse.csr import csr_matrix
import pandas as pd
import matplotlib.pyplot as plt
import scanpy as sc
from sklearn.cluster import KMeans
import datetime
from sklearn.neighbors import kneighbors_graph


class STWLCG():
    def __init__(self,
                 adata,
                 device=torch.device('cuda'),
                 learning_rate=0.001,
                 weight_decay=0.000,
                 epochs=500,
                 n_top_genes=3000,
                 dim_output=64,
                 random_seed=2025,
                 n_neighbors=5,
                 semantic_neighbors=10,
                 edge_dropout=0.1,
                 alpha=10,  
                 beta=0.5, 
                 gamma=0.5,
                 use_semantic_pca=True,
                 tau=0.5
                 ):

        self.device = device
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.n_top_genes = n_top_genes
        self.alpha = alpha  
        self.beta = beta  
        self.gamma = gamma  

        self.random_seed = random_seed
        self.n_neighbors = n_neighbors
        self.semantic_neighbors = semantic_neighbors
        self.edge_dropout = edge_dropout
        self.use_semantic_pca = use_semantic_pca
        self.adata = adata
        self.tau = tau

        self.train_loss_history = []




        fix_seed(self.random_seed)


        if 'highly_variable' not in adata.var.keys():
            preprocess(self.adata, self.n_top_genes)

        if 'feat' not in adata.obsm.keys():
            get_feature(self.adata)

        print("Constructing three views...")


        if 'adj_struct' not in adata.obsm.keys():
            adj_struct, adj_struct_aug = construct_interaction(
                self.adata,
                n_neighbors=self.n_neighbors,
                edge_dropout=self.edge_dropout
            )
        else:
            adj_struct = adata.obsm['adj_struct']
            adj_struct_aug = adata.obsm.get('adj_struct_aug', adj_struct.copy())

        if 'adj_semantic' not in adata.obsm.keys():
            adj_semantic = construct_semantic_graph(
                self.adata,
                n_neighbors=self.semantic_neighbors,
            )
        else:
            adj_semantic = adata.obsm['adj_semantic']



        preprocess_all_adjacencies(self.adata)

        self.features = torch.FloatTensor(self.adata.obsm['feat'].copy()).to(self.device)
        self.adj_struct = torch.FloatTensor(adata.obsm['adj_struct_norm']).to(self.device)
        self.adj_struct_aug = torch.FloatTensor(adata.obsm['adj_struct_aug_norm']).to(self.device)
        self.adj_semantic = torch.FloatTensor(adata.obsm['adj_semantic_norm']).to(self.device)

        self.dim_input = self.features.shape[1]
        self.dim_output = dim_output


    def train(self):

        coords = torch.tensor(self.adata.obsm["spatial"]).float().to(self.device)

        dist = torch.cdist(coords, coords)

        sigma = torch.mean(dist)

        spatial_weight = torch.exp(-(dist ** 2) / (sigma ** 2))

        self.model = STWLCG_Encoder(
            in_features=self.dim_input,
            out_features=self.dim_output,  # 最终 64
            dropout=0.1,
            tau= self.tau
        ).to(self.device)



        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )

        print('Begin training with adaptive weight control...')
        print(f'Using three views: structure, augmented structure, and semantic')
        print(f'Reconstruction weight (fixed): α = {self.alpha}')
        print(f'Contrastive base weight: γ = {self.gamma}')
        print(f'Semantic base weight: β = {self.beta}')


        for epoch in tqdm(range(self.epochs)):
            self.model.current_epoch = epoch
            self.model.train()


            outputs = self.model(
                self.features,
                self.adj_struct,
                self.adj_struct_aug,
                self.adj_semantic
            )


            (hidden_struct, rec_struct, emb_struct, A_rec_struct,  # 0-3
             dec_struct, dec_struct_aug,  # 4-5
             ret_struct, ret_struct_aug,  # 6-7
             emb_semantic,  # 8
             ) = outputs  # 9-11

            loss_rec = F.mse_loss(self.features, rec_struct)+ 0.5*F.mse_loss(self.adj_struct, A_rec_struct)


            loss_contrast = self.model.contrastive_loss(
                dec_struct,
                dec_struct_aug,
                self.adj_struct,spatial_weight
            )



            loss_semantic = self.model.compute_semantic_loss(
                emb_struct,
                emb_semantic,
                self.adj_semantic
            )

            total_loss = (
                    self.alpha * loss_rec
                    + self.gamma * loss_contrast
                    + self.beta * loss_semantic
            )

            self.train_loss_history.append({
                'epoch': epoch,
                'total': total_loss.item(),
                'reconstruction': loss_rec.item(),
                'contrastive': loss_contrast.item(),
                'semantic': loss_semantic.item(),
            })


            self.optimizer.zero_grad()
            total_loss.backward()
            self.optimizer.step()

    
            if epoch % 10 == 0:
                print(f'Epoch {epoch}: '
                      f'Loss={total_loss.item():.4f}, '
                      f'Rec={loss_rec.item():.4f}, '
                      f'Contrast={loss_contrast.item():.4f}, '
                      f'Semantic={loss_semantic.item():.4f}, ')

        print("Training completed!")

 
        with torch.no_grad():
            self.model.eval()


            outputs = self.model(
                self.features,
                self.adj_struct,
                self.adj_struct_aug,
                self.adj_semantic
            )


            hidden_struct = outputs[0].detach().cpu().numpy()  
            rec_struct = outputs[1].detach().cpu().numpy()  
            emb_struct = outputs[2].detach().cpu().numpy()  
            emb_semantic = outputs[8].detach().cpu().numpy() 




            self.emb_fused = self.gamma * emb_struct + self.beta * emb_semantic


  
            self.adata.obsm['emb'] = hidden_struct  
            self.adata.obsm['rec'] = rec_struct  
            self.adata.obsm['emb_struct'] = emb_struct
            self.adata.obsm['emb_semantic'] = emb_semantic
            self.adata.obsm['emb_fused'] = self.emb_fused

            return self.adata
