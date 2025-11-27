# -*- coding: utf-8 -*-
"""
Created on Mon Jun 16 14:33:46 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import sem
import math
import xarray as xr
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot, PlottingToolboxGUI

def plot_spike_pc(spike_ds_list, cluster_df, title=None, plot=True, labels=None, colors=None, delay=None, pre_reward_duration=None, stim=None):
    
    spike_dict = {}
    for pc_indx in range(len(cluster_df['PC'].unique())):
        for sing_indx, sign in enumerate(['pos', 'neg']):
            PC = f'PC{pc_indx+1} {sign}'
                
            unit_list = cluster_df[cluster_df['PC']==PC]['unit']
            
            not_empty=False
            spikes_list = []
            for indx, current_PC_spike_ds in enumerate(spike_ds_list):
                if color is not None:
                    current_color = colors[indx]
                else:
                    current_color = None
                
                if labels is not None:
                    current_label = labels[indx]
                else:
                    current_label = None
                
                current_PC_spike_ds = current_PC_spike_ds.sel(individue=[unit for unit in unit_list if unit in current_PC_spike_ds.individue.data])
                spikes_list.append([current_PC_spike_ds, current_color, current_label])
                
                if len(current_PC_spike_ds) > 0:
                    not_empty = True
                else:
                    continue
                
            if not_empty:
                spike_dict[PC] = spikes_list
    
    fig, axes = plt.subplots(2, math.ceil(len(spike_dict)/2), figsize=(20, 6))
    if title is not None:
        fig.suptitle(title)
    
    for ax, (PC, spikes_list) in zip(axes.flatten(), spike_dict.items()):
        ax.set_ylabel('Firing rate (spikes/s)')
        ax.set_xlabel('Time (s)')
        ax.set_title(PC)
        
        for current_PC_spike_ds, current_color, current_label in spikes_list:
            if len(current_PC_spike_ds) == 0:
                continue
            random_mean = current_PC_spike_ds.mean(dim='individue')
            random_sem = current_PC_spike_ds.reduce(sem, dim='individue')
            ax.plot(current_PC_spike_ds.times, random_mean, color=current_color, label=f'{current_label} n={len(current_PC_spike_ds.individue)}')
            ax.fill_between(random_mean.times,
                            random_mean-random_sem,
                            random_mean+random_sem,
                            alpha=0.3, color=current_color)
            
        add_band_to_plot(ax, 
                          reward_centered=False,
                          pre_reward_duration=pre_reward_duration, 
                          delay=delay, 
                          plot_stim=stim
                          )
        ax.legend()
    fig.tight_layout()
            
def plot_percentage_of_cluster(cluster_df, current_cluster_df, pre_reward_duration): 
    
    pourcetage_list = []
    PC_list = []
    for PC, PC_df in cluster_df.groupby('PC'):
        PC_list.append(PC)
        curent_current_cluster_df = current_cluster_df[current_cluster_df['PC'] == PC]
        pourcetage_list.append((len(curent_current_cluster_df)/len(PC_df))*100)
    
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(pre_reward_duration)
    ax.bar(PC_list, pourcetage_list)
    ax.set_ylim(0, 100)
        
        

for delay, pre_reward_duration, auROC_cluster_nb, color, stim_color in [
                                                                        ('Random Delay', 400, 0, 'green', 'red'), 
                                                                        ('Random Delay', 900, 2, 'blue', 'red'),
                                                                        ('Fixed Delay', 500, 2, 'orange', 'purple'),
                                                                        ]:
                
    cluster_df = pd.read_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{delay}_{pre_reward_duration}_pearson_corr.xlsx')
    cluster_df['PC'] = np.where(
                                cluster_df['pearson_coef'] >= 0,
                                "PC" + cluster_df['best_component'].astype(str) + " pos",
                                "PC" + cluster_df['best_component'].astype(str) + " neg"
                                )
    
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                            convolved_spike=True,
                                            zscore=False, 
                                            pre_reward_duration=pre_reward_duration, 
                                            reward_center=False, 
                                            compute_phase_lock=False,
                                            delay=delay,
                                            )
    
    spike_stim_ds = compute_spiking_rate(data_set_mode='stim', 
                                            convolved_spike=True,
                                            zscore=False, 
                                            pre_reward_duration=pre_reward_duration, 
                                            reward_center=False, 
                                            delay=delay,
                                            compute_phase_lock=False,
                                            )
    
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    spike_stim_ds = spike_stim_ds.sel(times=slice(0.2, 8.8))
    
    auROC_cluster = xr.open_dataarray(fr'D:\PaperFede\processed_data\auROC\{pre_reward_duration}.nc')
    auROC_cluster = auROC_cluster.sel(units=auROC_cluster.PCA_units_cluster == auROC_cluster_nb).units.data
    
    # auROC_cluster = auROC_cluster.times[auROC_cluster.argmax(dim='times')]
    # auROC_cluster = auROC_cluster[(auROC_cluster.times >= 2.2) & (auROC_cluster.times <= 2.6)].units.data
    
    
    current_cluster_df = cluster_df[(cluster_df['unit'].isin(auROC_cluster)) & (cluster_df['delay'] == delay)]
    # current_cluster_df = cluster_df
    
    plot_spike_pc([spike_ds, 
                   spike_stim_ds
                   ], 
                  current_cluster_df, 
                  title=f'{delay}, {pre_reward_duration}', 
                  labels=['no stim', 'stim'], 
                  colors=[color, stim_color],
                  delay=delay,
                  pre_reward_duration=pre_reward_duration,
                  stim=True
                  )
    plot_percentage_of_cluster(cluster_df, current_cluster_df, pre_reward_duration)
    plt.tight_layout()

# move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=3, nb_of_row=1, change_lim_window=True)
