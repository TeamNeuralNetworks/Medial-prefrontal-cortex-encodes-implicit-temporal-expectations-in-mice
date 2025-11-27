# -*- coding: utf-8 -*-
"""
Created on Wed Oct 30 15:30:50 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
import matplotlib.pyplot as plt
import os
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.extraction.ephy_data_extraction import extract_raw_sig
from core.structure.Expe_parameters import unit_summary_path, base_ephy_sampling_rate
from core.structure.data_path_iterator import data_path_iterator
from core.structure.get_pre_reward_duration import get_ephy_files_path_metadata_df

delay = 'Random Delay'
data_set_mode = 'P0_first'

band = 'spike'

channel_mode = [0, 1, 2, 3, 4, 5, 6, 7]

spike_display_mode = 'overlay'

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()

spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                bins_size_s=0.05, 
                                convolved_spike=True, 
                                zscore=False, 
                                pre_reward_duration='all', 
                                reward_center=False, 
                                delay=delay,
                                )

mean_spike_ds = spike_ds.mean(dim='times')
mean_spike_ds = mean_spike_ds.sel(individue=[ind for ind in pyramidal if ind in mean_spike_ds.individue.values]) #selecting only pyramidal cell

kappa_function = None
mu_function = None

attribute_dict = None
if band in ['Delta', 'Theta', 'Beta', 'Gamma']:
    if band == 'Delta':
        # mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Delta_locked)
        mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Delta_kappa > 0.2)
        kappa_function = lambda x,y: float(x.sel(individue=y).Delta_kappa)
        mu_function = lambda x,y: float(x.sel(individue=y).Delta_mu)
    elif band == 'Theta':
        # mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Theta_locked)
        mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Theta_kappa > 0.2)
        kappa_function = lambda x,y: float(x.sel(individue=y).Theta_kappa)
        mu_function = lambda x,y: float(x.sel(individue=y).Theta_mu)
    elif band == 'Beta':
        # mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Beta_locked)
        kappa_function = lambda x,y: float(x.sel(individue=y).Beta_kappa)
        mu_function = lambda x,y: float(x.sel(individue=y).Beta_mu)
    elif band == 'Gamma':
        # mean_spike_ds = mean_spike_ds.sel(individue=mean_spike_ds.Gamma_locked)
        kappa_function = lambda x,y: float(x.sel(individue=y).Gamma_kappa)
        mu_function = lambda x,y: float(x.sel(individue=y).Gamma_mu)
elif band == 'spike':
    attribute_dict = {'low_freq': 500, 
                      'high_freq': 2000,
                      'sampling_rate': base_ephy_sampling_rate}

for unit in mean_spike_ds.individue.data:
    
    if unit != 50:
        continue
    
    if kappa_function is not None:
        kappa = kappa_function(mean_spike_ds, unit)
    else:
        kappa = None
        
    if mu_function is not None:
        mu = mu_function(mean_spike_ds, unit)
    else:
        mu = None
    
    if isinstance(channel_mode, str):
        if channel_mode == 'highest':
            channel_list = list(set(unit_summary_df[(unit_summary_df['unit_id']==unit)]['higher_channel'].tolist()))
            assert len(channel_list) == 1
            
    elif isinstance(channel_mode, (list, tuple)):
        channel_list = channel_mode
    
    elif isinstance(channel_mode, int):
        channel_list = [channel_mode]
    
    fig, ax = plt.subplots(len(channel_list), 1, figsize=(10, 6), sharex=True, sharey=True)
    
    if len(channel_list) == 1:
        ax = [ax]
        
    for ax, channel in zip(ax, channel_list):
        iteration_function = data_path_iterator(data_set_mode, delay=delay)
        trace_list = []
        map_time_list = []
        cue1_start_time = []
        cue1_stop_time = []
        cue2_start_time = []
        cue2_stop_time = []
        reward_on_time = []
        reward_off_time = []
        
        spike_time = []
        
        time_to_add = 0
        for iteration_path_dict in iteration_function:
            ephy_folder_path, behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['ephy_folder_path'], iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']
            
            ephy_files_path_metadata_df = get_ephy_files_path_metadata_df(behaviour_folder_path, ephy_folder_path, additional_filter_function_list)
            unit_path_list = [f'{ephy_folder_path}/{f}' for f in os.listdir(ephy_folder_path) if f.endswith('.xlsx') and f'Unit_{unit}' in f]
            if len(unit_path_list) == 0:
                continue
            unit_path = unit_path_list[0]
            spike_df = pd.read_excel(unit_path)
            
            for indx, row in ephy_files_path_metadata_df.iterrows():
                raw_sig_path = row['ephy_file_path']
                if 'Empty' in os.path.basename(raw_sig_path):
                    continue
                trial_nb = row['trial_number']
                
                if trial_nb <= 60:
                    current_spike_list = spike_df[spike_df['trial_number'] == trial_nb]['time'] + time_to_add
                else:
                    current_spike_list = spike_df[spike_df['trial_number'] == trial_nb-60]['time'] + time_to_add
                
                raw_sig, map_times, _ = extract_raw_sig(raw_sig_path, band, channel_list=channel, 
                                                        attribute_dict = attribute_dict
                                                        )
                
                if raw_sig.shape == (180000, 1):
                    raw_sig = raw_sig.ravel()
                
                assert raw_sig.shape == (180000,)
                
                trace_list.append(raw_sig)
                map_time_list.append(map_times+time_to_add)
                spike_time = spike_time + current_spike_list.tolist()
                
                cue1_start_time.append(0+time_to_add)
                cue1_stop_time.append(0.5+time_to_add)
                cue2_start_time.append(1.5+time_to_add)
                cue2_stop_time.append(2+time_to_add)
                reward_on_time.append(row['reward_on']+time_to_add)
                reward_off_time.append(row['reward_off']+time_to_add)
                
                time_to_add += map_times[-1]
                
        
        concatenated_trace = np.concatenate(trace_list)
        concatenated_time = np.concatenate(map_time_list)
        
        title = f'Unit {unit}, channel {channel}'
        if kappa is not None:
            title = f'{title}\nKappa {round(kappa, 3)}'
        if mu is not None:
            title = f'{title}, Mu {round(mu, 3)}'
            
        ax.set_title(title)
        ax.plot(concatenated_time, concatenated_trace, zorder=1)
        
        for cue1_start, cue1_stop, cue2_start, cue2_stop, reward_on, reward_off in zip(cue1_start_time, cue1_stop_time, cue2_start_time, cue2_stop_time, reward_on_time, reward_off_time):
            ax.axvspan(cue1_start, cue1_stop, color='g', alpha=0.2)
            ax.axvspan(cue2_start, cue2_stop, color='g', alpha=0.2)
            ax.axvspan(reward_on, reward_off, color='r', alpha=0.2)
       
            
        # Assume `spike_time`, `concatenated_time`, and `concatenated_trace` are already defined
        # Find the indices of the nearest times in `concatenated_time` for each `spike_time`
        nearest_indices = np.searchsorted(concatenated_time, spike_time, side="left")
        
        # Adjust indices to make sure they point to the closest element, not just the left or right.
        # This checks whether the previous index (nearest_indices - 1) is closer in cases where
        # searchsorted points to the next index.
        nearest_indices = np.clip(nearest_indices, 1, len(concatenated_time) - 1)
        left_indices = nearest_indices - 1
        right_indices = nearest_indices
        
        # Choose the closest between left and right indices
        closest_indices = np.where(
            np.abs(concatenated_time[left_indices] - spike_time) < np.abs(concatenated_time[right_indices] - spike_time),
            left_indices,
            right_indices
        )
       
        if spike_display_mode == 'tick':
            # Extract the values from `concatenated_trace` at these indices
            spike_position_array = concatenated_trace[closest_indices]
              
            ax.scatter(spike_time, spike_position_array, color='red', marker='|', s=1000, zorder=2)
        
        elif spike_display_mode == 'overlay':
            for index in closest_indices:
                curent_spike = concatenated_trace[index-20:index+20]
                curent_time = concatenated_time[index-20:index+20]
                ax.plot(curent_time, curent_spike, color='r', zorder=2)
        plt.tight_layout()