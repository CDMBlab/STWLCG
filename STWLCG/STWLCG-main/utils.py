import numpy as np
import pandas as pd
from sklearn import metrics
import scanpy as sc
import ot
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def mclust_R(adata, num_cluster, modelNames='EEE',
             used_obsm='emb_pca', random_seed=2020):

    import numpy as np
    import rpy2.robjects as ro
    from rpy2.robjects import numpy2ri

    np.random.seed(random_seed)
    ro.r['set.seed'](random_seed)


    X = np.asarray(adata.obsm[used_obsm], dtype=np.float64)


    numpy2ri.activate()
    ro.r('library(mclust)')


    r_mclust = ro.r("""
        function(x, k, modelNames){
            x <- as.matrix(x)
            storage.mode(x) <- "double"
            colnames(x) <- NULL
            rownames(x) <- NULL
            res <- Mclust(data = x, G = k, modelNames = modelNames)
            return(res$classification)
        }
    """)


    labels = np.array(r_mclust(X, num_cluster, modelNames), dtype=int)


    adata.obs['mclust'] = labels
    adata.obs['mclust'] = adata.obs['mclust'].astype('category')

    return adata



def clustering(adata, n_clusters=7, radius=50, key='emb', method='mclust', start=0.1, end=3.0, increment=0.01,
               refinement=False):


    pca = PCA(n_components=20, random_state=42)

    embedding = pca.fit_transform(adata.obsm['rec'].copy())
    adata.obsm['emb_pca'] = embedding

    if method == 'mclust':
        adata = mclust_R(adata, used_obsm='emb_pca', num_cluster=n_clusters)
        adata.obs['STWLCG'] = adata.obs['mclust']
    elif method == 'leiden':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.leiden(adata, random_state=0, resolution=res)
        adata.obs['STWLCG'] = adata.obs['leiden']
    elif method == 'louvain':
        res = search_res(adata, n_clusters, use_rep='emb_pca', method=method, start=start, end=end, increment=increment)
        sc.tl.louvain(adata, random_state=0, resolution=res)
        adata.obs['STWLCG'] = adata.obs['louvain']
    elif method =='k-means':
        adata = Kmeans_cluster(adata,num_cluster=n_clusters,used_obsm='emb_pca')
        adata.obs['STWLCG'] = adata.obs['kmeans']

    if refinement:
        new_type = refine_label(adata, radius, key='STWLCG')
        adata.obs['STWLCG'] = new_type


def refine_label(adata, radius=50, key='label'):
    n_neigh = int(radius)
    new_type = []
    old_type = adata.obs[key].values

    # calculate distance
    position = adata.obsm['spatial']
    distance = ot.dist(position, position, metric='euclidean')

    n_cell = distance.shape[0]

    for i in range(n_cell):
        vec = distance[i, :]
        index = vec.argsort()
        neigh_type = []
        for j in range(1, n_neigh + 1):
            neigh_type.append(old_type[index[j]])
        max_type = max(neigh_type, key=neigh_type.count)
        new_type.append(max_type)

    new_type = [str(i) for i in list(new_type)]
    # adata.obs['label_refined'] = np.array(new_type)

    return new_type


def search_res(adata, n_clusters, method='leiden', use_rep='emb', start=0.1, end=3.0, increment=0.01):
    
    print('Searching resolution...')
    label = 0
    sc.pp.neighbors(adata, n_neighbors=50, use_rep=use_rep)
    for res in sorted(list(np.arange(start, end, increment)), reverse=True):
        if method == 'leiden':
            sc.tl.leiden(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['leiden']).leiden.unique())
            print('resolution={}, cluster number={}'.format(res, count_unique))
        elif method == 'louvain':
            sc.tl.louvain(adata, random_state=0, resolution=res)
            count_unique = len(pd.DataFrame(adata.obs['louvain']).louvain.unique())
            print('resolution={}, cluster number={}'.format(res, count_unique))
        if count_unique == n_clusters:
            label = 1
            break

    assert label == 1, "Resolution is not found. Please try bigger range or smaller step!."

    return res

def Kmeans_cluster(adata, num_cluster, used_obsm='emb_pca', key_added_pred="kmeans", random_seed=2024):
    np.random.seed(random_seed)
    cluster_model = KMeans(n_clusters=num_cluster, init='k-means++', n_init=100, max_iter=1000, tol=1e-6)
    cluster_labels = cluster_model.fit_predict(adata.obsm[used_obsm])
    adata.obs[key_added_pred] = cluster_labels
    adata.obs[key_added_pred] = adata.obs[key_added_pred].astype('int')
    adata.obs[key_added_pred] = adata.obs[key_added_pred].astype('category')
    return adata