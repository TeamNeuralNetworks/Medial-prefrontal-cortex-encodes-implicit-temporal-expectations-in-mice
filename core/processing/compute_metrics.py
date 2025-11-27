# -*- coding: utf-8 -*-
"""
Created on Wed Aug  7 10:25:14 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
from scipy.stats import linregress, pearsonr, bootstrap
import sklearn.metrics as metrics
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
# import phate
from sklearn.manifold import TSNE
import numpy as np
import xarray as xr
from scipy.stats import ttest_1samp, t


def permutation_stats(stim, baseline, alpha=0.05, nperm=5000, times=None, random_state=0):
    """
    stim, baseline : array (n_sujets, n_times)
    times : optionnel, array (n_times,) avec les temps en s, ms, etc.
    """
    stim, baseline = xr.align(stim, baseline, exclude=["times"])
    individue_stim = np.unique(stim.individue.data)
    individue_baseline = np.unique(stim.individue.data)
    individue = np.intersect1d(individue_stim, individue_baseline)
    stim = stim.sel(individue = individue)
    baseline = baseline.sel(individue = individue)
    stim = stim.sortby("individue")
    baseline = baseline.sortby("individue")
    # différences intra-sujet
    D = stim - baseline                          # shape (n_sujets, n_times)

    # test t à un échantillon à chaque pas de temps
    tvals, pvals = ttest_1samp(D, popmean=0.0, axis=0)
    mask = pvals < alpha                         # seuil non corrigé

    # fonction pour extraire les clusters consécutifs à partir du masque booléen
    def clusters_from_mask(mask_1d):
        clusters, start = [], None
        for i, m in enumerate(mask_1d):
            if m and start is None:
                start = i
            if (not m and start is not None):
                clusters.append((start, i))      # [start, i[  (i exclu)
                start = None
        if start is not None:
            clusters.append((start, len(mask_1d)))
        return clusters

    # clusters observés
    clusters = clusters_from_mask(mask)
    obs_masses = np.array([np.sum(np.abs(tvals[s:e])) for s, e in clusters]) if clusters else np.array([])
    obs_max = np.max(obs_masses) if obs_masses.size > 0 else 0.0

    # permutations (retournement de signe)
    rng = np.random.default_rng(random_state)
    n_subj = D.shape[0]
    df = n_subj - 1
    null_max = np.zeros(nperm)

    for k in range(nperm):
        # tirage aléatoire de signes pour chaque sujet
        flips = rng.choice([-1, 1], size=n_subj)[:, None]
        Dp = D * flips

        # t à un échantillon sur les données permutées
        tperm, _ = ttest_1samp(Dp, popmean=0.0, axis=0)

        # p-valeurs correspondantes (bilatérales)
        pperm = 2 * (1 - t.cdf(np.abs(tperm), df))

        # masque seuillé
        mperm = pperm < alpha

        # clusters sur la permutation
        cl_perm = clusters_from_mask(mperm)
        if cl_perm:
            masses_perm = [np.sum(np.abs(tperm[s:e])) for s, e in cl_perm]
            null_max[k] = np.max(masses_perm)
        else:
            null_max[k] = 0.0

    # p-value de cluster pour chaque cluster observé
    if obs_masses.size > 0:
        cluster_pvals = np.array([
            (np.sum(null_max >= mass) + 1) / (nperm + 1)
            for mass in obs_masses
        ])
    else:
        cluster_pvals = np.array([])

    # structurer le résultat par cluster
    cluster_info = []
    for (s, e), mass, p_clu in zip(clusters, obs_masses, cluster_pvals):
        info = {
            "start_idx": s,
            "end_idx": e,              # comme en Python, e est exclusif
            "mass": mass,
            "p_value": p_clu
        }
        if times is not None:
            info["t_start"] = times[s]
            info["t_end"] = times[e-1]   # dernier point inclus dans le cluster
        cluster_info.append(info)

    # on peut aussi garder la p-valeur du plus gros cluster si tu veux
    p_cluster_max = (np.sum(null_max >= obs_max) + 1) / (nperm + 1) if obs_masses.size > 0 else 1.0

    return {
        "tvals": tvals,
        "pvals": pvals,
        "mask": mask,
        "clusters": clusters,                 # liste de (start_idx, end_idx)
        "cluster_masses": obs_masses,
        "cluster_pvals": cluster_pvals,
        "cluster_info": cluster_info,         # liste de dictionnaires détaillés
        "null_max": null_max,
        "p_max_cluster": p_cluster_max
    }

def compute_slope(individue_array, axis, times, individue_axe):
    slope_array = np.zeros(individue_array.shape[individue_axe])
    for individue_indx in range(individue_array.shape[individue_axe]):
        slope, *_ = linregress(times, individue_array[individue_indx,:])
        slope_array[individue_indx] = slope
    return slope_array

def compute_auc(individue_array, axis, times, individue_axe):
    auc_array = np.zeros(individue_array.shape[individue_axe])
    for individue_indx in range(individue_array.shape[individue_axe]):
        auc_array[individue_indx] = metrics.auc(times, individue_array[individue_indx,:])
    return auc_array


def bootstrapt_metric_df(metric_df, metric_list, n_boot=1000):
    botstrap_data_dict = {}
    for metric in metric_list:
        bootstrap_ci = bootstrap((metric_df[metric],), np.mean, confidence_level=0.95, random_state=1, method='percentile', n_resamples=n_boot)
        bt = bootstrap_ci.bootstrap_distribution
        botstrap_data_dict[metric] = bt
    return pd.DataFrame(botstrap_data_dict)

def add_label_to_df(metric_df, label_dict):
    for label_key, label_value in label_dict.items():
            if isinstance(label_value, (list, tuple)):
                metric_df[label_key] = label_value
            else:
                metric_df[label_key] = [label_value]*len(metric_df)
    return metric_df

def get_metric_list():
    return ['mean', 'median', 'max', 'time of max', 'min', 'time of min', 'slope', 'auc']


def get_time_bin_df(data_ds, bin_size, label, time_bins=None):
    
    if time_bins is None:
        time_bins = np.arange(data_ds.times[0], data_ds.times[-1], bin_size)
        
    data_dict = {'time_bin': [], 'individue': [], 'data': [], 'label': []}
    for individue, current_ds in data_ds.groupby('individue'):
        for time_bin in time_bins:
            data_dict['individue'].append(individue)
            data_dict['label'].append(label)
            data_dict['time_bin'].append(round(float(time_bin), 3))
            data_dict['data'].append(float(current_ds.sel(times=slice(time_bin, time_bin+bin_size)).mean()))
    
    return pd.DataFrame(data_dict)

def compute_metrics(data_ds, 
                    window, 
                    bootstrap_data=False,
                    n_boot=1000,
                    shuffle=False,
                    label_dict=None):
    
    data_ds = data_ds.sel(times=window)
    
    if shuffle:
        vals = data_ds.values.copy()
        time_axis = data_ds.get_axis_num("times")
        
        perm = np.random.permutation(data_ds.sizes["times"])
        shuffled_vals = np.take(vals, perm, axis=time_axis)
        
        data_ds = xr.DataArray(
            shuffled_vals,
            dims=data_ds.dims,
            coords=data_ds.coords
        )
    
    metrics_ds_dict = {}
    
    #compute the different metrics
    metrics_ds_dict['mean'] = data_ds.mean(dim='times')
    metrics_ds_dict['median'] = data_ds.median(dim='times')
    metrics_ds_dict['max'] = data_ds.max(dim='times')
    metrics_ds_dict['min'] = data_ds.min(dim='times')
    
    max_time_indices = data_ds.argmax(dim='times')
    metrics_ds_dict['time of max'] = data_ds.coords['times'][max_time_indices].drop_vars('times')
    
    min_time_indices = data_ds.argmin(dim='times')
    metrics_ds_dict['time of min'] = data_ds.coords['times'][min_time_indices].drop_vars('times')

    metrics_ds_dict['slope'] = data_ds.reduce(compute_slope, dim='times', times=data_ds.times.data, individue_axe=0)
    metrics_ds_dict['auc'] = data_ds.reduce(compute_auc, dim='times', times=data_ds.times.data, individue_axe=0)
    
    metrics_ds = xr.Dataset(metrics_ds_dict)
    
    metric_df = metrics_ds.to_dataframe()
    
    if bootstrap_data:
        metric_df = bootstrapt_metric_df(metric_df, get_metric_list(), n_boot=n_boot)
    else:
        metric_df = metric_df.reset_index()
    
    if label_dict is not None:
        metric_df = add_label_to_df(metric_df, label_dict)

    return metric_df

def compute_ratio_metrics(data_ds, 
                        window_list, 
                        bootstrap_data=False,
                        n_boot=1000,
                        label_dict=None):
    
    if len(window_list) != 2:
        raise ValueError('Ratio cannot only be performed on 2 window')
    
    metric_df_list = []
    for window in window_list:
        metric_df = compute_metrics(data_ds, slice(window[0], window[1]), label_dict=None, bootstrap_data=False)
        metric_df = metric_df.sort_values(by='individue')
        metric_df_list.append(metric_df)
            
    ratio_metric_dict = {'individue': metric_df_list[0]['individue'].tolist()}
    metric_list = []
    for metric in get_metric_list():
      
        metric_first_window = metric_df_list[0][metric]
        metric_second_window = metric_df_list[1][metric]
        
        metric_ratio = metric_second_window / metric_first_window
        
        ratio_metric_dict[f'ratio: {metric}'] = metric_ratio.tolist()
        metric_list.append(f'ratio: {metric}')
    metric_df = pd.DataFrame(ratio_metric_dict)
    
    if bootstrap_data:
        metric_df = bootstrapt_metric_df(metric_df, metric_list, n_boot=n_boot)
    
    if label_dict is not None:
        metric_df = add_label_to_df(metric_df, label_dict)
    
    
    metric_df = metric_df.reset_index(drop=True)
    return metric_df

def compute_dimension_reduction(data_xr, n_components=None, dimension_reduction_method='pca', rotate_data=False):
    
    rate_array = data_xr.data
    if rotate_data:
        rate_array = rate_array.T
        
    scaler = StandardScaler()
    X_standardized = scaler.fit_transform(rate_array)
    
    # if dimension_reduction_method == 'phate':
    #     phate_operator = phate.PHATE(n_jobs=-2)
    #     phate_operator.set_params(knn=5, n_components=n_components, verbose=False)
    #     phate_fit = phate_operator.fit(X_standardized)
    #     principal_components = phate_fit.transform()
    #     ExpVar = None
    
    if dimension_reduction_method == 'pca':
         pca = PCA(n_components=n_components)
         pca_fit = pca.fit(X_standardized)
         ExpVar = pca_fit.explained_variance_ratio_
         ExpVar = pd.DataFrame({'explained_variance': ExpVar, 'component': list(range(0, len(ExpVar)))})
         principal_components = pca.fit_transform(X_standardized)
         weights = pca.components_.T
        
    elif dimension_reduction_method == 'tsne':
        tsne = TSNE(n_components=n_components, perplexity=30, n_iter=1000, random_state=42)
        # Fit and transform the data
        principal_components = tsne.fit_transform(X_standardized)
        ExpVar = None
    
    return principal_components, ExpVar, weights

def correlate_unit_with_PC(PCA_data, n_components, data_xr, method='PCA_weight'):
    
    print(len(data_xr))
    cluster_df = pd.DataFrame()
    for unit_indx, units in enumerate(data_xr.individue):
        current_units_rate = data_xr.sel(individue=units)
        current_unit_dict = {'unit': [int(units.data)]}
        for component_nb in range(n_components):
            if method == 'pearson_corr':
                corr_coef, p_value = pearsonr(current_units_rate, PCA_data[:, component_nb])
                current_unit_dict[f'{component_nb}_{method}'] = [corr_coef]
                current_unit_dict[f'{component_nb}_p_val'] = [p_value]
            elif method == 'PCA_weight':
                current_unit_dict[f'{component_nb}_{method}'] = [PCA_data[unit_indx, component_nb]]
        cluster_df = pd.concat((cluster_df, pd.DataFrame(current_unit_dict)))

    cluster_df = cluster_df.reset_index()
    best_component = cluster_df[[column for column in cluster_df.columns if method in column]].abs().idxmax(axis=1)
    
    if method == 'pearson_corr':
        cluster_df = pd.DataFrame([{'unit': cluster_df.at[i, 'unit'],
                                      'best_component':int( col.strip(f'_{method}')), 
                                      'pearson_coef': cluster_df.at[i, col], 
                                      'p_val': cluster_df.at[i, col.replace('pearson_corr', 'p_val')]} 
                                     for i, col in enumerate(best_component.tolist())])

        cluster_df = cluster_df[cluster_df['p_val'] <= 0.05]
        
    elif method == 'PCA_weight':
        cluster_df = pd.DataFrame([{'unit': cluster_df.at[i, 'unit'],
                                      'best_component':int( col.strip(f'_{method}')), 
                                      'PCA_weight': cluster_df.at[i, col]}
                                     for i, col in enumerate(best_component.tolist())])
    
    return cluster_df


def get_phased_lock_neuron_df(spike_ds, additional_label_dict=None, bands=['Delta', 'Theta', 'Beta', 'Gamma']):
    
    pourcentage_locked_dict = {'band': [], 'pourcenage': []}
    mean_firing_dict = {'band': [], 'locked': [], 'units_id': [], 'firing_rate': []}
    
    # for band in band_param.keys():
    for band in bands:
        unit_locked = spike_ds.where(spike_ds[f"{band}_locked"], drop=True)
        mean_firing_dict['band'] = mean_firing_dict['band'] + [band]*len(unit_locked)
        mean_firing_dict['locked'] = mean_firing_dict['locked'] + [True]*len(unit_locked)
        mean_firing_dict['units_id'] = mean_firing_dict['units_id'] + list(unit_locked.individue.data)
        mean_firing_dict['firing_rate'] = mean_firing_dict['firing_rate'] + list(unit_locked.data)
        if additional_label_dict is not None:
            for additional_label, additional_label_value in additional_label_dict.items():
                if additional_label not in mean_firing_dict.keys():
                    mean_firing_dict[additional_label] = [additional_label_value]*len(unit_locked)
                else:
                    mean_firing_dict[additional_label] = mean_firing_dict[additional_label] + [additional_label_value]*len(unit_locked)
        
        unit_not_locked = spike_ds.where(~spike_ds[f"{band}_locked"], drop=True)
        mean_firing_dict['band'] = mean_firing_dict['band'] + [band]*len(unit_not_locked)
        mean_firing_dict['locked'] = mean_firing_dict['locked'] + [False]*len(unit_not_locked)
        mean_firing_dict['units_id'] = mean_firing_dict['units_id'] + list(unit_not_locked.individue.data)
        mean_firing_dict['firing_rate'] = mean_firing_dict['firing_rate'] + list(unit_not_locked.data)
        if additional_label_dict is not None:
            for additional_label, additional_label_value in additional_label_dict.items():
                if additional_label not in mean_firing_dict.keys():
                    mean_firing_dict[additional_label] = [additional_label_value]*len(unit_not_locked)
                else:
                    mean_firing_dict[additional_label] = mean_firing_dict[additional_label] + [additional_label_value]*len(unit_not_locked)
            
        number_of_unit_locked = len(unit_locked)
        pourcentage_of_unit_locked = (number_of_unit_locked/len(spike_ds))*100
        pourcentage_locked_dict['band'].append(band)
        pourcentage_locked_dict['pourcenage'].append(pourcentage_of_unit_locked)
        if additional_label_dict is not None:
            for additional_label, additional_label_value in additional_label_dict.items():
                if additional_label not in pourcentage_locked_dict.keys():
                    pourcentage_locked_dict[additional_label] = [additional_label_value]
                else:
                    pourcentage_locked_dict[additional_label].append(additional_label_value)
    
    pourcentage_locked_df = pd.DataFrame(pourcentage_locked_dict)
    mean_firing_df = pd.DataFrame(mean_firing_dict)
    mean_firing_df['locked'] = mean_firing_df['locked'].replace({True: 'locked', False: 'not locked'})
    
    return pourcentage_locked_df, mean_firing_df