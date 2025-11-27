#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 25 12:22:28 2025

@author: Federica LARENO FACCINI
"""
import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import os
from scipy.ndimage.filters import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
import matplotlib.gridspec as gridspec
from core.plotting.plotting_toolbox import add_band_to_plot
import pandas as pd
from scipy.stats import ttest_1samp

from matplotlib import cm, colors
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage, set_link_color_palette
from scipy.cluster.vq import kmeans
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.cluster import AgglomerativeClustering
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms
from scipy.stats import sem, zscore
import xarray as xr
def confidence_ellipse(x, y, ax, n_std=2.0, dataset_size=133, facecolor='none', **kwargs):
        
        '''
        
        Create a plot of the covariance confidence ellipse of *x* and *y*.
    
        Parameters
        ----------
        x, y : array-like, shape (n, )
            Input data.
    
        ax : matplotlib.axes.Axes
            The axes object to draw the ellipse into.
    
        n_std : float
            The number of standard deviations to determine the ellipse's radiuses.
    
        **kwargs
            Forwarded to `~matplotlib.patches.Ellipse`
    
        Returns
        -------
        matplotlib.patches.Ellipse
        
        '''
        
        
        if x.size != y.size:
            raise ValueError("x and y must be the same size")
    
        cov = np.cov(x, y)
        pearson = cov[0, 1]/np.sqrt(cov[0, 0] * cov[1, 1])
        
        # Using a special case to obtain the eigenvalues of this
        # two-dimensionl dataset.
        cluster_size = x.size/dataset_size
        centroid_radius_x = np.sqrt(1 + pearson) * cluster_size
        centroid_radius_y = np.sqrt(1 - pearson) * cluster_size
    
        ell_radius_x = np.sqrt(1 + pearson)
        ell_radius_y = np.sqrt(1 - pearson)
        
        ellipse = Ellipse((0, 0), width=ell_radius_x * 2, height=ell_radius_y * 2, facecolor=facecolor, **kwargs)
        centroid = Ellipse((0, 0), width=centroid_radius_x * 2, height=centroid_radius_y * 2, facecolor=facecolor, **kwargs)
    
        # Calculating the stdandard deviation of x from
        # the squareroot of the variance and multiplying
        # with the given number of standard deviations.
        scale_x = np.sqrt(cov[0, 0]) * n_std
        mean_x = np.mean(x)
    
        # calculating the stdandard deviation of y ...
        scale_y = np.sqrt(cov[1, 1]) * n_std
        mean_y = np.mean(y)
    
        transf = transforms.Affine2D() \
            .rotate_deg(45) \
            .scale(scale_x, scale_y) \
            .translate(mean_x, mean_y)
    
        ellipse.set_transform(transf + ax.transData)
        centroid.set_transform(transf + ax.transData)
        
        return ax.add_patch(ellipse), ax.add_patch(centroid)
    
def ClusteringPerformance(df, clustering='hcpc', linkage_method='ward', n_clust=2, graph=True):
    
    if clustering == 'hcpc':
        condensed_dist_matx = pdist(df)
        Z = linkage(condensed_dist_matx, method=f'{linkage_method}')
        Inertia = sorted(Z[:,2], reverse=True)
        
        Model = AgglomerativeClustering(n_clusters = n_clust)
        Clusters = Model.fit_predict(df)

        
    elif clustering == 'kmean':
        K_MAX = int(10)
        KK = range(1,K_MAX+1)
        KM_ = [kmeans(df, k) for k in KK]
        centroids = [cent for (cent, var) in KM_]
        D_k = [cdist(df, cent, 'euclidean') for cent in centroids]
        dist = [np.min(dist_value, axis=1) for dist_value in D_k]
    
        tot_withinss = [sum(d**2) for d in dist]  # Total within-cluster sum of squares
        totss = sum(pdist(df)**2)/df.shape[0]       # The total sum of squares
        betweenss = totss - tot_withinss          # The between-cluster sum of squares
        Inertia = betweenss/totss*100
        
        Model = KMeans(n_clusters = n_clust)
        Clusters = Model.fit_predict(df)

            
    if graph == True:
        fig, ax = plt.subplots(1,3, figsize=(12,4), tight_layout=True)
        
        
        #Figure1: Elbow plot
        ax[0].plot(np.arange(1, len(Inertia) + 1), Inertia, marker='o')
        ax[0].set_xlabel('Number of clusters')
        if clustering == 'kmean':
            ax[0].set_ylabel('Explained variance (%)')
        elif clustering == 'hcpc':
            ax[0].set_ylabel('Inertia')
        ax[0].set_title(f'Elbow plot for {clustering}')
        
        
        #Figure2: Silhouette plot
        silhouette_avg = silhouette_score(df, Clusters)
        sample_silhouette_values = silhouette_samples(df, Clusters)
        print(f'For n_clusters = {n_clust}, the average silhouette_score is : {silhouette_avg}')
        
        y_lower = 10
        for i in range(n_clust):
            ith_cluster_silhouette_values = sample_silhouette_values[Clusters == i]
            ith_cluster_silhouette_values.sort()
        
            size_cluster_i = ith_cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster_i
        
            color_ = viridis_colors(n_clust)[i]
            ax[1].fill_betweenx(np.arange(y_lower, y_upper), 0, ith_cluster_silhouette_values,
                                facecolor=color_, edgecolor=color_, alpha=0.7)
            ax[1].text(-0.05, y_lower + 0.5 * size_cluster_i, str(i))
            
            y_lower = y_upper + 10  # Compute the new y_lower for next plot (10 for the 0 samples)
        
        ax[1].set_ylim([0, len(df) + (n_clust + 1) * 10])
        ax[1].set_title("Silhouette plot")
        ax[1].set_xlabel("Silhouette coefficient")
        ax[1].set_ylabel("Cluster label")
        ax[1].axvline(x=silhouette_avg, color="red", linestyle="--")
        ax[1].set_yticks([])
        
        
        #Figure3: Mean silhouette score against clusters
        num_clusters = np.arange(2,11)
        SILHOUETTES = []
        for i in num_clusters:
            if clustering == 'hcpc':
                Ml = AgglomerativeClustering(n_clusters = i)
            elif clustering == 'kmean':
                Ml = KMeans(n_clusters = i)
            Cl = Ml.fit_predict(df)
            sil_mean = silhouette_score(df, Cl)
            SILHOUETTES.append(sil_mean)
        ax[2].plot(num_clusters, SILHOUETTES, marker='o')
        ax[2].set_title('Silhouette mean plot')
        ax[2].set_ylabel('Silhouette mean coeff')
        ax[2].set_xlabel('Number of clusters')
        
    return Model, Clusters, Inertia

def viridis_colors(num):
    
    '''
    
    Create a list of colors
    
    num: int
        Number of returned colors.
    
    Returns:     clr: list
                    Color names.
                    
    '''
    
    clr = []
    cmap = cm.viridis(np.linspace(0.1,0.85,num))
    for c in range(num):
        rgba = cmap[c]
        clr.append(colors.rgb2hex(rgba))
    return clr


def HierAscClass(df_hc, n_clust, linkage_method='ward', pca_=False, explained_variance=None, plot=True):
    
    '''
    
    Compute Ascending Hierarchical Classification (AHC) using the Ward method on a dataset.
    
    df_hc: DataFrame of shape (n_samples, n_variables)
        
    n_clust: int
        Set the threshold on the dendrogram to get the wanted number of clusters.
    
    pca_: bool, default=False
        If True (resp. False), compute the Kmeans on a PCA-processed (resp. original) dataset.
    
    explained_variance: ndarray, default=None
        Use only if pca_=True. Explained variance for each principal component.
    
    Figures:
        -1: Elbow plot of inertia
        -2: Dendrogram
        -3: 2D scatter plot with clusters
        -4: 3D scatter plot of the clusterized dataset
    
    Returns:    Clusters: ndarray
                    Array of int. Each int is the cluster's label each item belongs to.
                
                df_hc: DataFrame of shape (n_samples, n_variables)
                    df_km with the clusters labels (KM_clusters) as last column.
                    
    '''


    colors = viridis_colors(n_clust)

    #Drop nan rows and set Labels column
    df = df_hc.dropna(axis = 0, how = 'all')
    if 'Labels_' in df.columns:
        df_hc = df.drop(['Labels_'], axis = 1)
        labels = df['Labels_']
        
    condensed_dist_matx = pdist(df_hc)  #Condensed matrix of pairewise euclidean distances
    uncondensed_dist_matx = squareform(condensed_dist_matx)  #Uncondensed matrix of pairewise euclidean distances
    
    Z = linkage(condensed_dist_matx, method=f'{linkage_method}')
    c, coph_dists = cophenet(Z, condensed_dist_matx)
    print(f'Cophenetic Correlation Coefficient: {c}')
    
    Model, Clusters, Inertia = ClusteringPerformance(df_hc, clustering='hcpc', linkage_method=linkage_method, n_clust=n_clust, graph=False)
    
    if plot:
        #Figure1: Dendrogram.
        fig, ax = plt.subplots(figsize=(5,4))
        for i in range(len(Clusters)):
            set_link_color_palette(colors)
        dendrogram(Z, orientation='top', ax=ax, color_threshold=[(Inertia[i]-0.1) for i in range(len(colors)-1)][-1])
        ax.axhline(y = [(Inertia[i]-0.1) for i in range(len(colors)-1)][-1], color='r', linestyle='--')
        ax.set_ylabel('Inertia gain')
    
        if pca_ == True:
            ax.set_title('HCPC dendrogram on PCA')
        else:
            ax.set_title('HCPC dendrogram')
        
    
        #Figure2: 2D scatter plot with clusters.
        fig_scatter, ax_scatter = plt.subplots()
        [ax_scatter.scatter(df_hc.iloc[i,0], df_hc.iloc[i,1], color = colors[Clusters[i]], alpha = 0.5) for i in range(len(Clusters))]
        
        for i in range(n_clust):
            x = [df_hc.iloc[j,0] for j in range(df_hc.shape[0]) if Clusters[j] == i]
            y = [df_hc.iloc[j,1] for j in range(df_hc.shape[0]) if Clusters[j] == i]
            confidence_ellipse(np.array(x), np.array(y), ax=ax_scatter, dataset_size=df_hc.shape[0], edgecolor=colors[i])
        
        # if 'Labels_' in df.columns:
        #     [ax_scatter.annotate(txt, (df_hc.iloc[j,0], df_hc.iloc[j,1])) for j, txt in enumerate(labels)]
        # else:
        #     [ax_scatter.annotate(txt, (df_hc.iloc[j,0], df_hc.iloc[j,1])) for j, txt in enumerate(range(df_hc.shape[0]))]
            
        if pca_ == True:
            ax_scatter.set_xlabel('PC1 ({:.2f}%)'.format(explained_variance[0]*100))
            ax_scatter.set_ylabel('PC2 ({:.2f}%)'.format(explained_variance[1]*100))
            ax_scatter.set_title('HCPC on PCA')
            ax_scatter.axvline(x = 0.0, color = 'k', linestyle = '--')
            ax_scatter.axhline(y = 0.0, color = 'k', linestyle = '--')
        
        else:
            ax_scatter.set_xlabel('{}'.format(df_hc.columns[0]))
            ax_scatter.set_ylabel('{}'.format(df_hc.columns[1]))
            ax_scatter.set_title('HCPC')
            
        
        #Figure3: 3D scatter plot with clusters.
        if df_hc.shape[1] == 2:
            pass
        else:
            plt.figure()
            ax = plt.axes(projection='3d')
            
            [ax.scatter3D(df_hc.iloc[i,0], df_hc.iloc[i,1], df_hc.iloc[i,2], color=colors[Clusters[i]], alpha=0.5) for i in range(len(Clusters))]
            [ax.text(x, y, z, label) for x, y, z, label in zip(df_hc.iloc[:,0], df_hc.iloc[:,1], df_hc.iloc[:,2], range(df_hc.shape[0]))]
            
            if pca_ == True:
                ax.set_xlabel('PC1 ({:.2f}%)'.format(explained_variance[0]*100))
                ax.set_ylabel('PC2 ({:.2f}%)'.format(explained_variance[1]*100))
                ax.set_zlabel('PC3 ({:.2f}%)'.format(explained_variance[2]*100))
                ax.set_title('HCPC on PCA')
            
            else:
                ax.set_xlabel('{}'.format(df_hc.columns[0]))
                ax.set_ylabel('{}'.format(df_hc.columns[1]))
                ax.set_zlabel('{}'.format(df_hc.columns[2]))
                ax.set_title('HCPC')
                
        
        #Figure4: HCPC distance matrix
        fig_matrix = plt.figure(figsize=(6,6))
        ax1 = fig_matrix.add_axes([0.09,0.1,0.2,0.6])
        Z1 = dendrogram(Z, orientation='left', color_threshold=[(Inertia[i]-0.1) for i in range(len(colors)-1)][-1])
        ax2 = fig_matrix.add_axes([0.3,0.71,0.6,0.2])
        Z2 = dendrogram(Z, color_threshold=[(Inertia[i]-0.1) for i in range(len(colors)-1)][-1])
        axmatrix = fig_matrix.add_axes([0.3,0.1,0.6,0.6])
        idx1 = Z1['leaves']
        idx2 = Z2['leaves']
        uncondensed_dist_matx = uncondensed_dist_matx[idx1,:]
        uncondensed_dist_matx = uncondensed_dist_matx[:,idx2]
        im = axmatrix.matshow(uncondensed_dist_matx, aspect='auto', origin='lower', cmap=cm.YlGnBu)
        axcolor = fig_matrix.add_axes([0.91,0.1,0.02,0.6])
        plt.colorbar(im, cax=axcolor)
        ax1.set_xticks([])
        ax1.set_yticks([])
        ax2.set_title(f'Cophenetic coeff: {c}')
        ax2.set_xticks([])
        ax2.set_yticks([])
        axmatrix.set_xticks([])
        axmatrix.set_yticks([])
        
        
    df_hc[f'{n_clust} Clusters'] = Clusters
    
    print('------------------')
    print('HCPC - clusters: {}'.format(n_clust))
    print('------------------')
    # print(df_hc)
    print('------------------')
    
    return Clusters, df_hc

def get_AUC(basedir, pre_reward_duration, shuffle=False):
    
    if shuffle:
        save_name = f'{basedir}_shuffle.nc'
    else:
        save_name = fr'{basedir}.nc'
        
    if os.path.exists(save_name):
        allAUC = xr.open_dataarray(save_name)
    else:
        files = os.listdir(basedir)
        # remove a weird hidden file that is selected but shouldn't
        efs = [False if f.startswith('.') else True for f in files]
        files = [b for a, b in zip(efs,files) if a]
        unit_name = []
        
        allAUC = np.empty([180, len(files)])
        spike_rate_no_stim = np.empty([len(files), 180])
        spike_rate_stim = np.empty([len(files), 180])
        for i,file in enumerate(files):
            filename = basedir+'/'+file
            f = h5py.File(filename,'r')
            fr = np.array(f['firing_rate'])
            fr = gaussian_filter1d(fr, 2, axis=1)
            fr = fr - fr.mean(axis=1, keepdims=True) # normalise the firing in each  trial (prevent slow drift to explain Stim decoding as stim are always done after)
            fr = (fr - fr.mean(axis=1, keepdims=True)) / fr.std(axis=1, keepdims=True)
            labels = np.array(list(f['label']))
            labels = [label.decode('utf-8') for label in labels]
                
            timeBins = np.array(f['time_map'])
            
            spike_rate_no_stim[i] = fr[np.array(labels) == 'no_stim',:].mean(axis=0)
            spike_rate_stim[i] = fr[np.array(labels) == 'stim',:].mean(axis=0)
        
            # Create labels vector and prepare models (out of loops for efficiency)
            y = np.array([1 if labels[i] == 'stim' else 0 for i in range(len(labels))])
            if shuffle:
                np.random.shuffle(y)
                
            # Define the pipeline: StandardScaler + Logistic Regression
            pipeline = make_pipeline(
                StandardScaler(),
                LogisticRegression(solver='liblinear')) 
            
            # Cross-validation evaluation with AUROC
            cv = StratifiedKFold(n_splits=2, shuffle=True)
            
            if len(np.unique(y)) < 2 or np.min(np.bincount(y)) < cv.get_n_splits():
                print(f"File {file} skipped: not enough samples per class for {cv.get_n_splits()} splits.")
                allAUC[:, i] = np.nan
                continue
            
            unit_name.append(int(file.split('nb')[-1].split('.')[0]))
            for s in range(len(fr[1])):
                X = fr[:,s]
                X = np.array(X).reshape(-1, 1)
                auc_scores = cross_val_score(pipeline, X, y, scoring='roc_auc', cv=cv)
                allAUC[s,i] = auc_scores.mean() # average AUC from the cross validation
            
        mask = ~np.isnan(allAUC).all(axis=0)
        # Keep only columns without NaNs
        allAUC = allAUC[:, mask]
        
        allAUC = xr.DataArray(
            allAUC,
            dims=('times', 'units'),
            coords={'times': timeBins,
                    'units': unit_name,
                    },
            attrs={'pre_reward_duration': pre_reward_duration},
        )
        
        allAUC.to_netcdf(save_name)
        
    return allAUC

def sort_units(allAUC, methods='max', pre_reward_duration=None):
    
    if methods == 'max':
        max_indices = allAUC.argmax(dim='times')
        max_indices = max_indices.sortby(max_indices)
        sorted_allAUC = allAUC.sel(units=max_indices.units)
    elif methods == 'min':
        min_indices = allAUC.argmin(dim='times')
        min_indices = min_indices.sortby(min_indices)
        sorted_allAUC = allAUC.sel(units=min_indices.units)
    elif methods == 'cluster':
        cluster_df = pd.read_excel(fr"D:/PaperFede/processed_data/spike/unit_cluster_{'Fixed Delay' if pre_reward_duration==500 else 'Random Delay'}_{pre_reward_duration}_pearson_corr.xlsx")
        cluster_df['best_component'] = np.where(
                                        cluster_df['pearson_coef'] >= 0,
                                        cluster_df['best_component'],          # keep as is if positive
                                        -cluster_df['best_component']          # negate if negative
                                    )
        
        sorted_allAUC_list = []
        cluster_list = []
        for cluster, current_cluster_df in cluster_df.groupby(['best_component']):
            sorted_allAUC = allAUC.sel(units=[unit for unit in current_cluster_df['unit'].tolist() if unit in allAUC.units])
            max_indices = sorted_allAUC.argmax(dim='times')
            max_indices = max_indices.sortby(max_indices)
            sorted_allAUC = sorted_allAUC.sel(units=max_indices.units)
            sorted_allAUC_list.append(sorted_allAUC)
            cluster_list = cluster_list + [cluster[0]]*len(sorted_allAUC.units)
        sorted_allAUC = xr.concat(sorted_allAUC_list, dim='units')
        sorted_allAUC = sorted_allAUC.assign_coords(cluster=('units', cluster_list))
        
    return sorted_allAUC

def PCA_clustring(allAUC, methods, orientation, pre_reward_duration, n_components=10, save=None):

    pca = PCA(n_components=n_components)
    if orientation == 'units':
        X_pca = pca.fit_transform(allAUC.t.data)
        pca.fit(allAUC.t.data)
        main_dim = allAUC.units
    else:
        X_pca = pca.fit_transform(allAUC.data)
        pca.fit(allAUC.data)
        main_dim = allAUC.times
    
    # KMeans clustering
    if pre_reward_duration == 500:
        n_clusters = 4
    elif pre_reward_duration == 900:
        n_clusters = 3
    elif pre_reward_duration == 400:
        n_clusters = 4
        
    # kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    # clus = kmeans.fit_predict(X_pca)
    
    clus, _ = HierAscClass(pd.DataFrame(X_pca), 
                               n_clusters, 
                               linkage_method='ward', 
                               pca_=False, 
                               explained_variance=None, 
                               plot=False)
    
    clustered_PCA = xr.DataArray(
        X_pca,
        dims=(methods, 'PC'),
        coords={methods: main_dim,
                'cluster': (methods, clus),
                'PC': range(n_components),
                },
        attrs={'n_components': n_components,
               'n_clusters': n_clusters},
    )
    
    if orientation == 'times':
        allAUC = allAUC.assign_coords(PCA_times_cluster=(methods, clus))
        allAUC = allAUC.assign_coords(PCA_units_cluster=('units', allAUC.PCA_times_cluster[allAUC.argmax(dim='times')].data))    
    else:
        allAUC = allAUC.assign_coords(PCA_units_cluster=('units', clus))
    
    if save is not None:
        allAUC.to_netcdf(fr'{save}.nc')
    
    return clustered_PCA, allAUC
       

def plot_clustering(path, sorting_methods, orientation, abs_auROC=False, shuffle=False):
    
    for pre_reward_duration in [
                                500, 
                                400, 
                                900
                                ]:
        
        allAUC = get_AUC(rf'{path}\{pre_reward_duration}', pre_reward_duration, shuffle=shuffle) 
        if abs_auROC:
            allAUC = abs(allAUC - 0.5)
        
        # allAUC = (allAUC - allAUC.mean(dim='times')) / allAUC.std(dim='times')
        # allAUC = allAUC.sel(times=slice(0.25, 4))
        allAUC = sort_units(allAUC, methods=sorting_methods, pre_reward_duration=pre_reward_duration)
            
        clustered_PCA, allAUC = PCA_clustring(allAUC, 
                                              methods=orientation, 
                                              orientation=orientation,
                                              pre_reward_duration=pre_reward_duration,
                                              # save=rf'{path}\{pre_reward_duration}'
                                              )
           
        fig = plt.figure(figsize=(16, 8))
        gs = gridspec.GridSpec(2, 3, figure=fig)
        
        ax00 = fig.add_subplot(gs[0, 0])
        if orientation == 'neuron':
            scatter = ax00.scatter(clustered_PCA[:, 0], clustered_PCA[:, 1], 
                                   cmap='Paired')
        else:
            scatter = ax00.scatter(clustered_PCA[:, 0], clustered_PCA[:, 1], 
                                   c=allAUC.times, 
                                   cmap='Paired')
            plt.colorbar(scatter, label='Time interval')
            ax00.plot(clustered_PCA[np.where(allAUC.times>= (2+(pre_reward_duration/1000)))[0][0], 0], clustered_PCA[np.where(allAUC.times>= (2+(pre_reward_duration/1000)))[0][0], 1], 'o', color='r')
            ax00.plot(clustered_PCA[np.where(allAUC.times>=2.4)[0][0], 0], clustered_PCA[np.where(allAUC.times>=2.4)[0][0], 1], 'o', color='orange')
            
        ax00.title.set_text('Kmeans clusters on the PCA space')
        ax00.set_xlabel('PC1')          
        ax00.set_ylabel('PC2')
        fig.suptitle(pre_reward_duration)
        
        ax10 = fig.add_subplot(gs[1, 0])
        
        if abs_auROC:
            ax10.imshow(allAUC.T.data, 
                        extent=(allAUC.T.times[0], allAUC.T.times[-1], allAUC.T.data.shape[0], 0), 
                        aspect='auto',
                        origin='upper', 
                        interpolation='gaussian',
                        vmin=0, vmax=0.5
                        )
        else:
            ax10.imshow(allAUC.T.data, 
                        extent=(allAUC.T.times[0], allAUC.T.times[-1], allAUC.T.data.shape[0], 0), 
                        aspect='auto',
                        origin='upper', 
                        interpolation='gaussian',
                        cmap=cm.get_cmap('PRGn', 256),
                        vmin=0, vmax=1
                        )
        
        if sorting_methods == 'cluster':
            cluster_line_pos = 0
            for cluster, cluster_dataaray in allAUC.groupby('cluster'):
                ax10.axhline(len(cluster_dataaray.units) + cluster_line_pos, alpha=0.3, color='r', linestyle='--')
                cluster_line_pos += len(cluster_dataaray.units)
        ax10.invert_yaxis()
        ax10.title.set_text('auROC profile of individual neurons')
        ax10.set_xlabel('Time (s)')
        ax10.set_ylabel('Sorted neurons')
        add_band_to_plot(ax10,
                         False, 
                         pre_reward_duration, delay='Fixed Delay' if pre_reward_duration==500 else 'Random Delay',
                         plot_cues=True, 
                         plot_stim=True, 
                         plot_reward=False,
                         alpha=0.1, 
                         reward_style='span')
        ax10.axvline(2.4,color='r',linestyle='--', alpha=0.25)
        # if pre_reward_duration == 500:
        #     ax10.axvline(2.4,color='r',linestyle='--', alpha=0.1)
        #     ax10.axvline(2.9,color='r',linestyle='--', alpha=0.1)
        # elif pre_reward_duration == 900:
        #     ax10.axvline(2.4,color='r',linestyle='--', alpha=0.1)
        # elif pre_reward_duration == 400:
        #     ax10.axvline(2.9,color='r',linestyle='--', alpha=0.1)
            
        ax01 = fig.add_subplot(gs[0, 1])     
        scatter = ax01.scatter(clustered_PCA[:, 0], clustered_PCA[:, 1], c=clustered_PCA.cluster, cmap='viridis', )
        plt.colorbar(scatter, label='Clusters')
        # ax01.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], 
        #             s=200, c='red', marker='X', label='Centers')
        ax01.title.set_text('PCA space')
        ax01.set_xlabel('PC1')
        ax01.set_ylabel('PC2')
        ax01.title.set_text('Average auROC profile')
        ax01.set_xlabel('Time (s)')
        ax01.set_ylabel('auROC')
        
        ax11 = fig.add_subplot(gs[1, 1])    
        
        if sorting_methods == 'cluster':
            cluster_line_pos = 0
            for cluster, cluster_dataaray in allAUC.groupby('cluster'):
                if sorting_methods == 'max':
                    ridge = [np.argmax(arr) for arr in cluster_dataaray.T.data]
                elif sorting_methods == 'min':
                    ridge = [np.argmin(arr) for arr in cluster_dataaray.T.data]
                ax11.plot(cluster_dataaray.times[ridge], range(cluster_line_pos, len(ridge)+cluster_line_pos), label=cluster)
                ax11.axhline(len(cluster_dataaray.units) + cluster_line_pos, color='r', alpha=0.3, linestyle='--')
                cluster_line_pos += len(cluster_dataaray.units)
            ax11.legend()
        else:
            if sorting_methods == 'max':
                ridge = [np.argmax(arr) for arr in allAUC.T.data]
            elif sorting_methods == 'min':
                ridge = [np.argmin(arr) for arr in allAUC.T.data]
            ax11.plot(allAUC.times[ridge], range(len(ridge)))
            ax11.axline((0, 0), slope=allAUC.T.data.shape[0]/allAUC.times[-1], color='r', linestyle='--', alpha=0.25)
        ax11.set(xlim=(0,9))
        ax11.axvline(2.4,color='r',linestyle='--', alpha=0.25)
        add_band_to_plot(ax11,
                         False, 
                         pre_reward_duration, delay='Fixed Delay' if pre_reward_duration==500 else 'Random Delay',
                         plot_cues=True, 
                         plot_stim=True, 
                         plot_reward=False,
                         alpha=0.2, 
                         reward_style='span')
    
        # if pre_reward_duration == 500:
        #     ax11.axvline(2.4,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        #     ax11.axvline(2.9,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        # elif pre_reward_duration == 900:
        #     ax11.axvline(2.4,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        # elif pre_reward_duration == 400:
        #     ax11.axvline(2.9,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        ax11.title.set_text('auROC ridge')
        ax11.set_xlabel('Time (s)')
        ax11.set_ylabel('Sorted neurons')
    
        ax3d = fig.add_subplot(gs[0, 2], projection='3d') 
        ax3d.scatter(clustered_PCA[:, 0], clustered_PCA[:, 1], clustered_PCA[:, 2], c=clustered_PCA.cluster, cmap='viridis')
        # ax3d.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], kmeans.cluster_centers_[:, 2], 
        #             s=200, c='red', marker='X', label='Centers')
        ax3d.title.set_text('PCA space')
        ax3d.set_xlabel('PC1')
        ax3d.set_ylabel('PC2')
        ax3d.set_zlabel('PC3')
        
        
        # reward_cluster_indx = int(clustered_PCA.cluster[np.where(clustered_PCA.times >= 2.4)[0][0]])
        # allAUC = allAUC.sel(times=allAUC.PCA_times_cluster==reward_cluster_indx)
        
        ax12 = fig.add_subplot(gs[1, 2]) 
        mean_auROC = allAUC.mean(dim='units')
        sem_auROC = allAUC.reduce(sem, dim='units')
        ax12.plot(allAUC.times, mean_auROC)
        ax12.fill_between(allAUC.times,
                          mean_auROC-sem_auROC,
                          mean_auROC+sem_auROC,
                          alpha=0.2)
        ax12.set(xlim=(0,9))
        add_band_to_plot(ax12,
                         False, 
                         pre_reward_duration, delay='Fixed Delay' if pre_reward_duration==500 else 'Random Delay',
                         plot_cues=True, 
                         plot_stim=True, 
                         alpha=0.2, 
                         reward_style='span')
    
        if pre_reward_duration == 500:
            ax12.axvline(2.4,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
            ax12.axvline(2.9,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        elif pre_reward_duration == 900:
            ax12.axvline(2.4,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
        elif pre_reward_duration == 400:
            ax12.axvline(2.9,color='r',linestyle='--', alpha=0.1,label='_nolegend_')
            
            
        mean_auROC = allAUC.mean(dim='times')
        stat, p_val = ttest_1samp(mean_auROC, popmean=0.5)
        ax12.title.set_text(f'Average auROC profile\nmean:{round(float(mean_auROC.mean()), 3)}, std:{round(float(mean_auROC.std()), 3)}\np_val:{p_val}, stat:{round(stat, 3)}')
        ax12.set_xlabel('Time (s)')
        ax12.set_ylabel('auROC')
        
        if abs_auROC:
            ax12.set_ylim(0.075, 0.18)
        else:
            ax12.set_ylim(0.46, 0.62)
            
        # ax3d = fig.add_subplot(gs[1, 2], projection='3d') 
        # scatter = ax3d.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], c=timeBins, cmap='Paired')
        # plt.colorbar(scatter, label='Time interval')
        # ax3d.title.set_text('Kmeans clusters on the PCA space')
        # ax3d.set_xlabel('PC1')          
        # ax3d.set_ylabel('PC2')
        # ax3d.set_zlabel('PC3')
        # plt.suptitle(pre_reward_duration)
        
        plt.tight_layout()
  
def plot_final_fig(path, sorting_methods, abs_auROC=False, shuffle=False):
    
    fig, ax = plt.subplots(3, 3, figsize=(12, 12))
    for idx, (pre_reward_duration, color) in enumerate([
                                                        [500, 'orange'], 
                                                        [400, 'blue'], 
                                                        [900, 'green']
                                                        ]):
                
        delay = 'Fixed Delay' if pre_reward_duration==500 else 'Random Delay'
        
        allAUC = get_AUC(rf'{path}\{pre_reward_duration}', pre_reward_duration, shuffle=False)
        allAUC_shuffle = get_AUC(rf'{path}\{pre_reward_duration}', pre_reward_duration, shuffle=True)
        if abs_auROC:
            allAUC = abs(allAUC - 0.5)
        
        # allAUC = (allAUC - allAUC.mean(dim='times')) / allAUC.std(dim='times')
        # allAUC = allAUC.sel(times=slice(0.25, 4))
        allAUC = sort_units(allAUC, methods=sorting_methods, pre_reward_duration=pre_reward_duration)
        clustered_PCA, allAUC = PCA_clustring(allAUC, 
                                              methods='times', 
                                              orientation='times',
                                              pre_reward_duration=pre_reward_duration,
                                              )
        
        reward_cluster_indx = int(clustered_PCA.cluster[np.where(clustered_PCA.times >= 2.4)[0][0]])
        reward_time_cluster = np.where(clustered_PCA.cluster==reward_cluster_indx)[0]
        
        if abs_auROC:
            im = ax[0, idx].imshow(allAUC.T.data, 
                        extent=(allAUC.T.times[0], allAUC.T.times[-1], allAUC.T.data.shape[0], 0), 
                        aspect='auto',
                        origin='upper', 
                        interpolation='gaussian',
                        vmin=0, vmax=0.5
                        )
        else:
            im = ax[0, idx].imshow(allAUC.T.data, 
                        extent=(allAUC.T.times[0], allAUC.T.times[-1], allAUC.T.data.shape[0], 0), 
                        aspect='auto',
                        origin='upper', 
                        interpolation='gaussian',
                        cmap=cm.get_cmap('PRGn', 256),
                        vmin=0, vmax=1
                        )
        
        plt.colorbar(im, ax=ax[0, idx])
        
        if sorting_methods == 'cluster':
            cluster_line_pos = 0
            for cluster, cluster_dataaray in allAUC.groupby('cluster'):
                ax[0, idx].axhline(len(cluster_dataaray.units) + cluster_line_pos, alpha=0.3, color='r', linestyle='--')
                cluster_line_pos += len(cluster_dataaray.units)
        ax[0, idx].invert_yaxis()
        ax[0, idx].title.set_text(pre_reward_duration)
        ax[0, idx].set_xlabel('Time (s)')
        ax[0, idx].set_ylabel('Sorted neurons')
        add_band_to_plot(ax[0, idx],
                         False, 
                         pre_reward_duration, delay='Fixed Delay' if pre_reward_duration==500 else 'Random Delay',
                         plot_cues=True, 
                         plot_stim=True, 
                         plot_reward=False,
                         alpha=0.1, 
                         reward_style='span')
        if pre_reward_duration == 900:
            ax[0, idx].axvline(2.4,color='r',linestyle='--', alpha=0.25)
        ax[0, idx].axvspan((2+(pre_reward_duration/1000)), (2.15+(pre_reward_duration/1000)), color='r', alpha=0.1, linewidth=0)
        
        
        

        mean_data = allAUC.mean(dim='units')
        sem_data = allAUC.reduce(sem, dim='units')
        ax[1, idx].plot(allAUC.times, mean_data, linewidth=2, color=color, label='original data')
        ax[1, idx].fill_between(allAUC.times, 
                                mean_data-sem_data, 
                                mean_data+sem_data, 
                                linewidth=0, color=color, alpha=0.2)
        # ax[1, idx].plot(allAUC.times[reward_time_cluster], allAUC.mean(dim='units')[reward_time_cluster], linewidth=2, color='r')
        # ax[1, idx].fill_between(allAUC.times[reward_time_cluster], 
        #                         mean_data[reward_time_cluster]-sem_data[reward_time_cluster], 
        #                         mean_data[reward_time_cluster]+sem_data[reward_time_cluster], 
        #                         linewidth=0, color='r', alpha=0.2)
        
        
        mean_data = allAUC_shuffle.mean(dim='units')
        sem_data = allAUC_shuffle.reduce(sem, dim='units')
        ax[1, idx].plot(allAUC.times, mean_data, linewidth=2, color='grey', label='Shuffle data')
        ax[1, idx].fill_between(allAUC.times, 
                                mean_data-sem_data, 
                                mean_data+sem_data, 
                                linewidth=0, color='grey', alpha=0.2)
        
        current_data_test = allAUC.mean(dim='times')
        current_data_shuffle_test = allAUC_shuffle.mean(dim='times')
        assert (current_data_test.units == current_data_shuffle_test.units).all()
        current_data_test = pd.DataFrame({'data': current_data_test.data, 'label': ['not_shuffle']*len(current_data_test)})
        current_data_shuffle_test = pd.DataFrame({'data': current_data_shuffle_test.data, 'label': ['shuffle']*len(current_data_shuffle_test)})
        import pingouin as pg
        results = pg.ttest(current_data_test["data"], current_data_shuffle_test["data"], paired=False)
        if results['p-val'].iloc[0] < 0.05:
            ax[1, idx].set_title(results['p-val'])
        
        if pre_reward_duration == 900:
            ax[1, idx].axvline(2.4,color='r',linestyle='--', alpha=0.25)
        ax[1, idx].axvspan((2+(pre_reward_duration/1000)), (2.15+(pre_reward_duration/1000)), color='r', alpha=0.25, linewidth=0)
            
        add_band_to_plot(ax[1, idx],
                         False, 
                         pre_reward_duration, delay='Fixed Delay' if pre_reward_duration==500 else 'Random Delay',
                         plot_cues=True, 
                         plot_stim=True, 
                         plot_reward=False,
                         alpha=0.2, 
                         reward_style='span')
        
        # ax[1, idx].title.set_text(pre_reward_duration)
        ax[1, idx].set_xlabel('Time (s)')
        ax[1, idx].set_ylabel('Sorted neurons')
        ax[1, idx].set(xlim=(0, 9), ylim=(0.43, 0.625))
        ax[1, idx].legend()
        
        cluster_df = pd.read_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{delay}_{pre_reward_duration}_pearson_corr.xlsx')
        cluster_df['PC'] = np.where(
                                    cluster_df['pearson_coef'] >= 0,
                                    "PC" + cluster_df['best_component'].astype(str) + " pos",
                                    "PC" + cluster_df['best_component'].astype(str) + " neg"
                                    )
        auROC_cluster = allAUC.sel(units=allAUC.PCA_units_cluster == reward_cluster_indx).units.data       
        slected_cluster_df = cluster_df[(cluster_df['unit'].isin(auROC_cluster)) & (cluster_df['delay'] == delay)]
        
        pourcetage_list = []
        neuron_nb_list = []
        PC_list = []
        for PC, PC_df in cluster_df.groupby('PC'):
            PC_list.append(PC)
            curent_slected_cluster_df = slected_cluster_df[slected_cluster_df['PC'] == PC]
            pourcetage_list.append((len(curent_slected_cluster_df)/len(PC_df))*100)
            neuron_nb_list.append([len(curent_slected_cluster_df), len(PC_df)])
        
        ax[2, idx].set_title(pre_reward_duration)
        bars = ax[2, idx].bar(PC_list, pourcetage_list)
        ax[2, idx].set_ylim(0, 100)
        for label in ax[2, idx].get_xticklabels():
            label.set_rotation(45)
            
        for bar_indx, bar in enumerate(bars):
            height = bar.get_height()
            ax[2, idx].text(
                bar.get_x() + bar.get_width()/2,  # x position (center of bar)
                height,                           # y position (top of bar)
                f'{neuron_nb_list[bar_indx][0]}/{neuron_nb_list[bar_indx][1]}',                  # text (format to 2 decimals)
                ha='center', va='bottom',         # horizontal and vertical alignment
                fontsize=10
                )
        
    fig.tight_layout()
    
path = r'D:\PaperFede\processed_data\auROC\pre_stim'
# path = r'D:\PaperFede\processed_data\auROC\pre_stim_normalised'
sorting_methods = 'max' #cluster, max, min
orientation = 'times' # units, time
abs_auROC = False
shuffle = True

plot_final_fig(path, sorting_methods, abs_auROC=abs_auROC)
plot_clustering(path, sorting_methods, orientation, abs_auROC=abs_auROC, shuffle=shuffle)

