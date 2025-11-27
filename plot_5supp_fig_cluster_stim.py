# -*- coding: utf-8 -*-
"""
Created on Wed Aug 28 13:55:12 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import pandas as pd
from scipy.stats import sem

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import  color_line_boxplot, add_mean_median_boxplot, add_band_to_plot, get_plot_number_as_letter, sliding_mean
from core.structure.Expe_parameters import unit_summary_path
from core.processing.compute_metrics import compute_dimension_reduction, correlate_unit_with_PC, get_phased_lock_neuron_df


save_path = 'D:\PaperFede\Figures\Fig4.pdf'
save_path = None
min_unit_per_cluster = 1
convolved_spike = True
zscore = False

n_components = 3
clustering_method = 'pearson_corr' #PCA_weight, pearson_corr

display_mean_median = False
share_ylim = True

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
 

cluster_unit_id_df = pd.DataFrame()


for delay, pre_reward_duration, color, color_stim, intresting_unit_list in [
                                                                            ('Random Delay', 400, 'blue', 'brown', [72, 50, 56, 42, 46]), 
                                                                            ('Random Delay', 900, 'green', 'red', [72, 50, 56, 42, 46]), 
                                                                            # ('Random Delay', 'all', 'green', [72, 50, 56, 42, 46]), 
                                                                            ('Fixed Delay', 'all',  'orange', 'purple', [126, 202, 164, 157, 203])
                                                                            ]:
    
    
    fig = plt.figure(figsize=(15, 8))
    gs = GridSpec(2, 6, figure=fig)
    
    fig.suptitle('Fig 4.', fontweight='bold')
    mouse_list = ['6928', '6402', '174', '6456', '6924', '6401', '6457', '6409', '173']
    fig.suptitle('all mice')
    
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True,
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
    
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
    
    spike_ds_stim = compute_spiking_rate(data_set_mode='stim', 
                                    convolved_spike=True,
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds_stim = spike_ds_stim.sel(individue=[individue for individue in spike_ds_stim.individue.data if spike_ds_stim.sel(individue=[individue]).mouse.data[0] in mouse_list])
    
    spike_ds_stim = spike_ds_stim.sel(times=slice(0.2, 8.8))
    spike_ds_stim = spike_ds_stim.sel(individue=[ind for ind in pyramidal if ind in spike_ds_stim.individue.values]) #selecting only pyramidal cell
    
    croped_spike_ds = spike_ds.sel(times=slice(0.25, 4))
    principal_components, ExpVar, weights= compute_dimension_reduction(croped_spike_ds, rotate_data=True, n_components=n_components)
    
    if clustering_method == "pearson_corr":
        cluster_df = correlate_unit_with_PC(principal_components, n_components, croped_spike_ds, method='pearson_corr')
    if clustering_method == "PCA_weight":
        cluster_df = correlate_unit_with_PC(weights, n_components, croped_spike_ds, method='PCA_weight')
    cluster_df['delay'] = delay
    cluster_df.to_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{delay}_{pre_reward_duration}_{clustering_method}.xlsx', index=False)
    
    
    spike_ds = spike_ds - spike_ds.mean(dim='times')
    spike_ds_stim = spike_ds_stim - spike_ds_stim.mean(dim='times')
  

    PC_ylim = [0, 0]
    pc_axes = []
    
    neuron_ylim = [0, 0]
    neuron_axes = []
    
    for indx in range(principal_components.shape[1]):
    
        if clustering_method == "pearson_corr":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['pearson_coef'] > 0.5)
                                            ]
        if clustering_method == "PCA_weight":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['PCA_weight'] > 0)
                                            ]
        if len(current_cluster_df) >= min_unit_per_cluster:
            ax = fig.add_subplot(gs[0, indx])
            ax.set_title(f'Neuron positively correlated\n(n={len(current_cluster_df)})')
            # ax.set_title(f'{chr(indx + 65 + 2)}ii.', loc='left', fontweight='bold')
            
            mean_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_ds.times, mean_firing, color=color)
            ax.fill_between(spike_ds.times, 
                            mean_firing-sem_firing,
                            mean_firing+sem_firing,
                            alpha=0.3, color=color
                            )
            
            mean_firing_stim = spike_ds_stim.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing_stim = spike_ds_stim.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_ds_stim.times, mean_firing_stim, color=color_stim)
            ax.fill_between(spike_ds_stim.times, 
                            mean_firing_stim-sem_firing_stim,
                            mean_firing_stim+sem_firing_stim,
                            alpha=0.3, color=color_stim
                            )
            
            add_band_to_plot(ax, reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay)
            ax.set_ylabel('Firing rate (spikes/s)')
            ax.set_xlabel('Time (s)')
            cluster_unit_id_df = pd.concat([cluster_unit_id_df, pd.DataFrame({'unit_id': current_cluster_df['unit'].tolist(), 
                                                              'PC': [f'PC{indx+1} pos']*len(current_cluster_df['unit'].tolist()),
                                                              'delay': [delay]*len(current_cluster_df['unit'].tolist()),
                                                              'pre_reward_duration': [pre_reward_duration]*len(current_cluster_df['unit'].tolist()),
                                                              })])
            
            neuron_axes.append(ax)
            if neuron_ylim[0] is None or ax.get_ylim()[0] < neuron_ylim[0]:
                neuron_ylim[0] = ax.get_ylim()[0]
            if neuron_ylim[1] is None or ax.get_ylim()[1] > neuron_ylim[1]:
                neuron_ylim[1] = ax.get_ylim()[1]
                
            ax.set_xlim(0, 5)
        else:
            ax = fig.add_subplot(gs[0, indx])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis='x', which='both', bottom=False)
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', which='both', left=False)
            ax.text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')

        if clustering_method == "pearson_corr":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) & (cluster_df['pearson_coef'] < -0.5)]
        if clustering_method == "PCA_weight":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['PCA_weight'] < 0)
                                            ]
        if len(current_cluster_df) >= min_unit_per_cluster:
            ax = fig.add_subplot(gs[1, indx])
            ax.set_title(f'Neuron negatively correlated\n(n={len(current_cluster_df)})')
            # ax.set_title(f'{chr(indx + 65 + 2)}iii.', loc='left', fontweight='bold')
            mean_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_ds.times, spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue'), color=color)
            ax.fill_between(spike_ds.times, 
                            mean_firing-sem_firing,
                            mean_firing+sem_firing,
                            alpha=0.3, color=color
                            )
            
            mean_firing_stim = spike_ds_stim.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing_stim = spike_ds_stim.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_ds_stim.times, spike_ds_stim.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue'), color=color_stim)
            ax.fill_between(spike_ds_stim.times, 
                            mean_firing_stim-sem_firing_stim,
                            mean_firing_stim+sem_firing_stim,
                            alpha=0.3, color=color_stim
                            )
            
            add_band_to_plot(ax, reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay)
            ax.set_ylabel('Firing rate (spikes/s)')
            ax.set_xlabel('Time (s)')
            cluster_unit_id_df = pd.concat([cluster_unit_id_df, pd.DataFrame({'unit_id': current_cluster_df['unit'].tolist(), 
                                                              'PC': [f'PC{indx+1} neg']*len(current_cluster_df['unit'].tolist()),
                                                              'delay': [delay]*len(current_cluster_df['unit'].tolist()),
                                                              'pre_reward_duration': [pre_reward_duration]*len(current_cluster_df['unit'].tolist()),
                                                              })])
            
            neuron_axes.append(ax)
            if neuron_ylim[0] is None or ax.get_ylim()[0] < neuron_ylim[0]:
                neuron_ylim[0] = ax.get_ylim()[0]
            if neuron_ylim[1] is None or ax.get_ylim()[1] > neuron_ylim[1]:
                neuron_ylim[1] = ax.get_ylim()[1]
            ax.set_xlim(0, 5)
        else:
            ax = fig.add_subplot(gs[1, indx])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis='x', which='both', bottom=False)
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', which='both', left=False)
            ax.text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')
    
    if share_ylim:
        for ax in pc_axes:
            ax.set_ylim(-4, 6.5)
        
        for ax in neuron_axes:
            ax.set_ylim(-4, 6.5)
        
    fig.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path)
    
cluster_unit_id_df.to_excel(rf'D:\PaperFede\processed_data\spike\unit_cluster_{clustering_method}.xlsx')
      