import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parameter import Parameter
from torch.nn.modules.module import Module
import numpy as np
from sklearn.cluster import KMeans


class InnerProductDecoder(nn.Module):

    def __init__(self, dropout, act=torch.sigmoid):
        super(InnerProductDecoder, self).__init__()
        self.dropout = dropout
        self.act = act

    def forward(self, z):
        z = F.dropout(z, self.dropout, training=self.training)
        adj = self.act(torch.mm(z, z.t()))
        return adj


class AvgReadout(nn.Module):

    def __init__(self):
        super(AvgReadout, self).__init__()

    def forward(self, emb, mask=None):
        vsum = torch.mm(mask, emb)
        row_sum = torch.sum(mask, 1)
        row_sum = row_sum.to_dense()
        row_sum = row_sum.expand((vsum.shape[1], row_sum.shape[0])).T
        global_emb = vsum / row_sum
        return F.normalize(global_emb, p=2, dim=1)


class GCNEncoder(Module):
    """
    独立GCN编码器
    """

    def __init__(self, in_features, out_features, dropout=0.0, act=F.relu):
        super(GCNEncoder, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.act = act

        self.weight1 = Parameter(torch.FloatTensor(in_features, out_features))
        self.weight2 = Parameter(torch.FloatTensor(out_features, in_features))

        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.xavier_uniform_(self.weight1)
        torch.nn.init.xavier_uniform_(self.weight2)

    def forward(self, feat, adj):

        z = F.dropout(feat, self.dropout, self.training)
        z = torch.mm(z, self.weight1)
        z = torch.mm(adj, z)

        hidden = z

        h = torch.mm(z, self.weight2)
        h = torch.mm(adj, h)

        emb = self.act(z)

        return hidden, h, emb


class STWLCG_Encoder(Module):

    def __init__(self, in_features, out_features, dropout=0.1, tau=0.5):

        super(STWLCG_Encoder, self).__init__()

        self.tau = tau


        self.struct_encoder = GCNEncoder(in_features, out_features, dropout)
        self.semantic_encoder = GCNEncoder(in_features, out_features, dropout)

        # -------- decoder --------
        self.decoder = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(out_features, out_features),
            nn.ReLU(),
            nn.Linear(out_features, out_features)
        )

        self.dc = InnerProductDecoder(0.1, nn.Sigmoid())

        self.read = AvgReadout()

        self.community_labels = None
        self.cluster_interval = 10

    # ------------------------------------------------
    # forward
    # ------------------------------------------------

    def forward(self, feat, adj_struct, adj_struct_aug, adj_semantic):
        hidden_struct, rec_struct, emb_struct = self.struct_encoder(feat, adj_struct)

        A_rec_struct = self.dc(emb_struct)

        dec_struct = self.decoder(emb_struct)
        hidden_struct_aug, rec_struct_aug, emb_struct_aug = self.struct_encoder(feat, adj_struct_aug)

        dec_struct_aug = self.decoder(emb_struct_aug)

        hidden_semantic, rec_semantic, emb_semantic = self.semantic_encoder(feat, adj_semantic)

        g_struct = self.read(emb_struct, adj_struct)
        g_struct_aug = self.read(emb_struct_aug, adj_struct_aug)

        ret_struct = torch.sigmoid(g_struct)
        ret_struct_aug = torch.sigmoid(g_struct_aug)

        return (
            hidden_struct,
            rec_struct,
            emb_struct,
            A_rec_struct,
            dec_struct,
            dec_struct_aug,
            ret_struct,
            ret_struct_aug,
            emb_semantic
        )

    # ------------------------------------------------
    # similarity
    # ------------------------------------------------

    def sim(self, z1, z2):

        z1 = F.normalize(z1)
        z2 = F.normalize(z2)

        return torch.mm(z1, z2.t())

    # ------------------------------------------------
    # neighbor contrast
    # ------------------------------------------------

    def nei_con_loss(self, z1, z2, adj, spatial_weight):
        # remove self-loop
        adj = adj - torch.diag_embed(adj.diag())

        # continuous neighbor weight
        weight = adj * spatial_weight

        nei_count = torch.sum(weight, 1) * 2 + 1
        nei_count = torch.clamp(nei_count, min=1e-6)

        f = lambda x: torch.exp(x / self.tau)

        intra_view_sim = f(self.sim(z1, z1))
        inter_view_sim = f(self.sim(z1, z2))

        pos = (
                inter_view_sim.diag()
                + (intra_view_sim * weight).sum(1)
                + (inter_view_sim * weight).sum(1)
        )

        neg = (
                intra_view_sim.sum(1)
                + inter_view_sim.sum(1)
                - intra_view_sim.diag()
        )

        loss = pos / neg

        loss = loss / nei_count

        return -torch.log(loss + 1e-8)

    def contrastive_loss(self, z1, z2, adj, spatial_weight):
        l1 = self.nei_con_loss(z1, z2, adj, spatial_weight)
        l2 = self.nei_con_loss(z2, z1, adj, spatial_weight)

        return ((l1 + l2) * 0.5).mean()



    # ------------------------------------------------
    # VICReg loss
    # ------------------------------------------------

    def vicreg_loss(self, z1, z2, sim_coeff=5.0, std_coeff=5.0, cov_coeff=1.0):
        """
        VICReg regularization between two embeddings
        z1: struct embedding
        z2: semantic embedding
        """

        # invariance loss
        sim_loss = F.mse_loss(z1, z2)

        # variance loss
        def variance_loss(z):
            eps = 1e-4
            std = torch.sqrt(z.var(dim=0) + eps)
            return torch.mean(F.relu(1 - std))

        var_loss = variance_loss(z1) + variance_loss(z2)

        # covariance loss
        def covariance_loss(z):
            n, d = z.shape
            z = z - z.mean(dim=0)

            cov = (z.T @ z) / (n - 1)
            off_diag = cov.flatten()[:-1].view(d - 1, d + 1)[:, 1:].flatten()

            return (off_diag ** 2).sum() / d

        cov_loss = covariance_loss(z1) + covariance_loss(z2)

        loss = (
                sim_coeff * sim_loss +
                std_coeff * var_loss +
                cov_coeff * cov_loss
        )

        return loss

    # ------------------------------------------------
    # Laplacian smoothness
    # ------------------------------------------------

    def laplacian_smoothness_loss(self, Z, adj):
        """
        Graph Laplacian smoothness
        """

        deg = torch.diag(adj.sum(1))
        L = deg - adj

        loss = torch.trace(Z.T @ L @ Z) / Z.shape[0]

        return loss

    # ------------------------------------------------
    # semantic loss
    # ------------------------------------------------

    def compute_semantic_loss(self, emb_struct, emb_semantic, adj_semantic):
        """
        New semantic loss (no clustering)
        """

        # normalize embeddings
        z_struct = F.normalize(emb_struct, dim=1)
        z_semantic = F.normalize(emb_semantic, dim=1)

        # VICReg multi-view alignment
        loss_vicreg = self.vicreg_loss(z_struct, z_semantic)

        # Laplacian smoothness on semantic graph
        loss_lap = self.laplacian_smoothness_loss(z_semantic, adj_semantic)

        loss = loss_vicreg + 0.1 * loss_lap

        return loss