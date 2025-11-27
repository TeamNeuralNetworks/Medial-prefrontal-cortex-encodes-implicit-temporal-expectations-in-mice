# -*- coding: utf-8 -*-
"""
Created on Thu Oct 24 14:29:34 2024

@author: Pierre.LE-CABEC
"""

import matplotlib.pyplot as plt
from matplotlib import cm, colors
import numpy as np
from scipy.stats import sem
import pandas as pd
from matplotlib.colors import SymLogNorm
import xarray as xr
import pingouin as pg

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.processing.compute_metrics import compute_dimension_reduction, correlate_unit_with_PC, get_time_bin_df
from core.plotting.plotting_toolbox import add_band_to_plot
from core.structure.Expe_parameters import unit_summary_path
from core.plotting.plotting_toolbox import PlottingToolboxGUI


for delay, pre_reward_duration in [
                                   ['Fixed Delay', 500],
                                   ['Random Delay', 400], 
                                   ['Random Delay', 900]
                                   ]:

    n_component = 3
    method = 'pearson_corr'
    display_zscore = True
    unit_summary_df = pd.read_excel(unit_summary_path)
    pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
    
    
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    compute_phase_lock=False,
                                    delay=delay,
                                    )
    
    
    spike_ds_shuffle = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    compute_phase_lock=False,
                                    delay=delay,
                                    shuffle=True
                                    )
    
    spike_ds_shuffle = spike_ds_shuffle.sel(individue=[ind for ind in pyramidal if ind in spike_ds_shuffle.individue.values]) #selecting only pyramidal cell
    spike_ds_shuffle = spike_ds_shuffle.sel(times=slice(0.2, 8.8))
    
    spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    
    # spike_ds = spike_ds.sel(individue=spike_ds.mean(dim='times') > 0.5)
    
    croped_spike_ds = spike_ds.sel(times=slice(0.2, 4))
    # croped_spike_ds = spike_ds
    
    
    spike_ds_zscored = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=True, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    compute_phase_lock=False,
                                    delay=delay,
                                    )
    
    spike_ds_zscored_shuffle = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=True, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    compute_phase_lock=False,
                                    delay=delay,
                                    shuffle=True
                                    )
    # spike_ds_zscored = xr.open_dataarray(r'D:/PaperFede/processed_data/pre_computed_data/spike/OLD/convolved_spike-True_data_set_mode-P0_first_delay-Random Delay_pre_reward_duration-all_reward_center-False_zscore-True.nc')
    spike_ds_zscored_shuffle = spike_ds_zscored_shuffle.sel(individue=spike_ds.individue)
    spike_ds_zscored_shuffle = spike_ds_zscored_shuffle.sel(times=slice(0.2, 8.8))
    
    spike_ds_zscored = spike_ds_zscored.sel(individue=spike_ds.individue)
    spike_ds_zscored = spike_ds_zscored.sel(times=slice(0.2, 8.8))
    
    principal_components, ExpVar, weights = compute_dimension_reduction(croped_spike_ds, rotate_data=True, n_components=n_component)
    cluster_df = correlate_unit_with_PC(principal_components, n_component, croped_spike_ds, method=method)
    cluster_df = cluster_df[cluster_df['unit'].isin(pyramidal)]
    if method == "PCA_weight":
        column_name = 'PCA_weight'
    elif method == "pearson_corr":
        column_name = 'pearson_coef'
        cluster_df = cluster_df[cluster_df['p_val'] <= 0.05]
        cluster_df = cluster_df[(cluster_df['pearson_coef'] > 0.5) | (cluster_df['pearson_coef'] < -0.5)]
        
    cluster_df['correlation_sign'] = np.sign(cluster_df[column_name])
    spike_ds  = spike_ds.reindex(individue=cluster_df['unit'].tolist())
    spike_ds_shuffle = spike_ds_shuffle.reindex(individue=cluster_df['unit'].tolist())
    
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle(f'P0_first, pre reward duration: {pre_reward_duration}')
    
    unit_list = []
    n = 0
    y_positions = []  # Positions where you want ticks on the y-axis
    y_labels = [] 
    
    fig_mean, ax_mean = plt.subplots(2, len(cluster_df['best_component'].unique()), figsize=(12, 8))
    fig_mean.suptitle(pre_reward_duration)
    
    for pc_indx, component in enumerate(sorted(cluster_df['best_component'].unique().tolist())):
        current_ExpVar = round(ExpVar[ExpVar['component'] == component]['explained_variance']*100, 1).iloc[0]
        
        for sign_indx, sign in enumerate(sorted(cluster_df['correlation_sign'].unique().tolist(), reverse=True)):
            current_cluster_df = cluster_df[(cluster_df['best_component']==component) & (cluster_df['correlation_sign']==sign)]
           
            print(component, sign, len(current_cluster_df))
            # if len(current_cluster_df) < 5:
            #     continue
            
            current_units = current_cluster_df['unit'].tolist()
            current_spike_ds_zscored = spike_ds_zscored.sel(individue=current_units)
            current_spike_ds_zscored_shuffle = spike_ds_zscored_shuffle.sel(individue=current_units)
            if sign < 0:
                formated_sign = 'Neg'
                # max_indices = current_spike_ds_zscored.argmin(dim="times")
            else:
                formated_sign = 'Pos'
            max_indices = current_spike_ds_zscored.argmax(dim="times")
                
            current_units =[current_units[index] for index in np.argsort(max_indices).data]
            
            unit_list = unit_list + current_units
            ax.axhline(len(current_cluster_df)+n, color='r', linestyle='--', linewidth=1, alpha=0.5)
            y_positions.append(n+(len(current_cluster_df)/2)+1)
            y_labels.append(f'PC {component+1} {formated_sign}')
            n += len(current_cluster_df)
            
            
            if display_zscore:
                current_selction = current_spike_ds_zscored.sel(individue=current_units).dropna(dim='individue')
                current_selction_shuffle = current_spike_ds_zscored_shuffle.sel(individue=current_units).dropna(dim='individue')
            else:
                current_selction = spike_ds.sel(individue=current_units).dropna(dim='individue')
                current_selction_shuffle = spike_ds_shuffle.sel(individue=current_units).dropna(dim='individue')
            
            ax_mean[sign_indx, pc_indx].set_title(f'{formated_sign} ({current_ExpVar}% variance explain, {len(current_selction)} neurons)')
       
            curent_mean = current_selction.mean(dim='individue')
            curent_sem = current_selction.reduce(sem, dim='individue')
            time_map = current_selction.times
            
            ax_mean[sign_indx, pc_indx].plot(time_map, curent_mean)
            ax_mean[sign_indx, pc_indx].fill_between(time_map, 
                                              curent_mean-curent_sem,
                                              curent_mean+curent_sem,
                                              alpha=0.3
                                              )
    
            curent_mean = current_selction_shuffle.mean(dim='individue')
            curent_sem = current_selction_shuffle.reduce(sem, dim='individue')
            
            ax_mean[sign_indx, pc_indx].plot(time_map, curent_mean, color='grey')
            ax_mean[sign_indx, pc_indx].fill_between(time_map, 
                                              curent_mean-curent_sem,
                                              curent_mean+curent_sem,
                                              alpha=0.3
                                              , color='grey'
                                              )
            
            # ax_mean[sign_indx, pc_indx].axhline((current_selction_shuffle.std()*2)+current_selction_shuffle.mean())
            # ax_mean[sign_indx, pc_indx].axhline((-current_selction_shuffle.std()*2)+current_selction_shuffle.mean())
            
            add_band_to_plot(ax_mean[sign_indx, pc_indx], 
                             reward_centered=False, 
                             pre_reward_duration=pre_reward_duration, 
                             delay=delay, 
                             plot_cues=True, 
                             plot_stim=False)
            
            current_selction_shuffle = current_selction_shuffle.rename('shuffle')
            current_selction = current_selction.rename('not shuffle')
            
            title = ''
            for window in [[0, 1.5], [1.5, 2+(pre_reward_duration/1000)], [2+(pre_reward_duration/1000), 4]]:
                current_data_list = []
                for current_ds in [current_selction, current_selction_shuffle]:
                    current_data = current_ds.sel(times=slice(window[0], window[1])).to_dataframe().reset_index()
                    current_data['data'] = current_data[current_ds.name]
                    current_data['label'] = [current_ds.name]*len(current_data)
                    for column_name in current_data.columns:
                        if column_name not in ['data', 'times', 'label', 'individue']:
                            current_data = current_data.drop(columns=[column_name])
                    current_data_list.append(current_data)
                
                current_data = pd.concat(current_data_list)
                aov = pg.rm_anova(
                        data=current_data,
                        dv='data',                    # dependent variable
                        within=['times', 'label'], # e.g., ['time_bin', 'condition']
                        subject='individue',            # participant ID column
                        detailed=True
                    )
    
                w_inter = current_data.pivot_table(
                    index='individue',
                    columns=['times', 'label'],
                    values='data'
                )
                
                spher_inter = pg.sphericity(w_inter)
                if spher_inter.pval < 0.05:
                    pval_to_use  ='p-GG-corr'
                else:
                    pval_to_use = 'p-unc'
                    
                if aov['p-unc'][1] < (0.05/3) or aov[pval_to_use][2] < (0.05/3):
                    ax_mean[sign_indx, pc_indx].axvspan(window[0], window[1], color='grey', alpha=0.2)
                    p_value1 = aov['p-unc'][1]
                    if p_value1 < 0.0001:
                        p_value1 = "{:e}".format(p_value1)
                    else:
                        p_value1 = round(p_value1, 4)
                        
                    p_value2 = aov['p-unc'][2]
                    if p_value2 < 0.0001:
                        p_value2 = "{:e}".format(p_value2)
                    else:
                        p_value2 = round(p_value2, 4)
                        
                    title = title + f"{window[0]} -> {window[1]}: F{round(aov['F'][1], 2)} p-val{p_value1}; Interaction F:{round(aov['F'][2], 2)} p-val:{p_value2}\n"
            ax_mean[sign_indx, pc_indx].set_title(title)
            
        fig_mean.tight_layout()   
    
    spike_ds_zscored = spike_ds_zscored.sel(individue=unit_list)
    spike_ds_zscored.reindex(individue=unit_list)
    vmin = -2.2
    vmax = 2.2
    
    part1 = np.linspace(0, 0.3, 106)
    part2 = np.linspace(0.3, 0.5, 20)
    part3 = np.full(6, 0.5)
    part4 = np.linspace(0.5, 0.7, 20)
    part5 = np.linspace(0.7, 1, 106)
    new_colormap_values = np.concatenate((part1, part2, part3, part4, part5))
    
    cmap = cm.get_cmap('seismic', 256)
    new_cmap = colors.LinearSegmentedColormap.from_list("modified_seismic", cmap(new_colormap_values))
    
    heat_map = ax.imshow(spike_ds_zscored,
                          cmap=new_cmap, 
                         aspect='auto', origin='upper', 
                           # interpolation='gaussian',
                           interpolation=None,
                          vmin=vmin, 
                          vmax=vmax,
                          
                         extent=[spike_ds_zscored.times.data[0], spike_ds_zscored.times.data[-1], len(spike_ds_zscored), 0], 
                         )
    
    
    cbar = plt.colorbar(heat_map) 
    ax.set_yticks(ticks=y_positions, labels=y_labels)
    add_band_to_plot(ax, 
                     reward_centered=False,
                     pre_reward_duration=pre_reward_duration,
                     delay=delay,
                     plot_cues=True, plot_stim=False,
                     alpha=0.15)
    
    cbar.set_label('Zscored firing rate')
    fig.tight_layout()
    # plt.savefig(r'D:/PaperFede/Figures/Fig4_cluster_heatmap.pdf')
move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=6, nb_of_row=3, change_lim_window=True)
