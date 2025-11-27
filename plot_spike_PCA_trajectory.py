# -*- coding: utf-8 -*-
"""
Created on Mon Jun 23 14:11:40 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.structure.Expe_parameters import unit_summary_path
from core.processing.compute_metrics import compute_dimension_reduction

convolved_spike = True
zscore = False

plot_3d = True

n_components = 6

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
 

cluster_unit_id_df = pd.DataFrame()

for delay, pre_reward_duration, color, intresting_unit_list in [
                                            ('Random Delay', 400, 'green', [72, 50, 56, 42, 46]), 
                                            ('Random Delay', 900, 'blue', [72, 50, 56, 42, 46]), 
                                            # ('Random Delay', 'all', 'green', [72, 50, 56, 42, 46]), 
                                            ('Fixed Delay', 'all',  'orange', [126, 202, 164, 157, 203])
                                            ]:
    
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                    bins_size_s=0.05, 
                                    convolved_spike=convolved_spike, 
                                    zscore=zscore, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    
    mean_spike_ds = spike_ds.mean(dim='times')
    mean_spike_ds = mean_spike_ds.sel(individue=[ind for ind in pyramidal if ind in mean_spike_ds.individue.values]) #selecting only pyramidal cell
    
    spike_to_display_ds = spike_ds.sel(times=slice(0.25, 8.8))
    # spike_to_display_ds = spike_ds.sel(times=slice(0.25, 4))
    principal_components, ExpVar, weights= compute_dimension_reduction(spike_to_display_ds, rotate_data=True, n_components=n_components)
    
    
    
    target_val = 2.5 if pre_reward_duration == 'all' and delay ==  'Fixed Delay' else 2+(pre_reward_duration)/1000
    idx = np.argmin(np.abs(spike_to_display_ds.times.data - target_val))
    
    fig = plt.figure(figsize=(8,6))
    if plot_3d:
        ax = fig.add_subplot(111, projection='3d')
        ax.set_zlabel('PC3')
        scatter = ax.scatter(principal_components[:, 0], principal_components[:, 1], principal_components[:, 2], c=spike_to_display_ds.times.data, cmap='viridis')
        ax.scatter(principal_components[idx, 0], principal_components[idx, 1], principal_components[idx, 2], marker='x', s=100, color='red', label='Reward')
    else:
        ax = fig.add_subplot(111)
        scatter = ax.scatter(principal_components[:, 0], principal_components[:, 1], c=spike_to_display_ds.times.data, cmap='viridis')
        ax.scatter(principal_components[idx, 0], principal_components[idx, 1], marker='x', s=100, color='red', label='Reward')
        
    fig.suptitle(f'{delay}, {pre_reward_duration}')
    fig.colorbar(scatter, label='Color gradient')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')