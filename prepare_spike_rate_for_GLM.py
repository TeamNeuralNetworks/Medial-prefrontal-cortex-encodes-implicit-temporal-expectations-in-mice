# -*- coding: utf-8 -*-
"""
Created on Fri Sep  6 11:52:35 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
import numpy as np
import os

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.extraction.licking import compute_average_licking_training_session
from core.extraction.running_speed import compute_average_wheel_speed_training_session

def extract_reward_on(spike_ds, trial_nb):
    current_reward_on = spike_ds.sel(trials=trial_nb).reward_on.data
    current_reward_on = current_reward_on[~np.isnan(current_reward_on)]
    current_reward_on = list(set(current_reward_on))
    assert len(current_reward_on) == 1
    return current_reward_on[0]

def extract_pre_reward_duration(spike_ds, trial_nb):
    current_pre_reward_duration = spike_ds.sel(trials=trial_nb).pre_reward_duration.data
    current_pre_reward_duration = current_pre_reward_duration[~np.isnan(current_pre_reward_duration)]
    current_pre_reward_duration= list(set(current_pre_reward_duration))
    assert len(current_pre_reward_duration) == 1
    return current_pre_reward_duration[0]

save_path = r'D:\PaperFede\processed_data\GLM'

data_set_mode = 'P0_first'
delay = 'Random Delay'
pre_reward_duration = 'all'
bins_size_s = 0.5

# cluster_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_cluster.xlsx')
# unit_list = cluster_df[(cluster_df['delay'] == 'Random Delay')]['unit_id'].tolist()


spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                bins_size_s=bins_size_s,
                                convolved_spike=False,
                                zscore=False, 
                                pre_reward_duration=pre_reward_duration, 
                                reward_center=False, 
                                delay=delay,
                                save=False,
                                return_all_trial=True,
                                compute_phase_lock=False,
                                )
spike_ds = spike_ds.sel(times=slice(0.2, 8.8))

lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                    delay=delay, 
                                                    reward_center=False,
                                                    pre_reward_duration=pre_reward_duration,
                                                    bins_size_s=bins_size_s,
                                                    save=False,
                                                    return_all_trial=True,
                                                    )
lick_ds = lick_ds.sel(times=slice(spike_ds.times[0], spike_ds.times[-1]))

wheel_ds = wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                    delay=delay, 
                                                                    reward_center=False,
                                                                    pre_reward_duration=pre_reward_duration,
                                                                    bins_size_s=bins_size_s,
                                                                    save=False,
                                                                    return_all_trial=True,
                                                                    )
wheel_ds = wheel_ds.sel(times=slice(spike_ds.times[0], spike_ds.times[-1]))

all_spike_dict = {}
for mouse in set(spike_ds.mouse.data):
    
    current_mouse_spike_ds = spike_ds.sel(individue=spike_ds.mouse == mouse)
    
    cue_1_array = current_mouse_spike_ds.times.data < 0.5
    cue_2_array = (current_mouse_spike_ds.times.data >= 1.5) & (current_mouse_spike_ds.times.data < 2)
    cues_array = cue_1_array | cue_2_array
    
    mouse_dict = {'trial_nb': [], 
                  'times': [], 
                  'cue1': [], 
                  'cue2': [], 
                  'cues': [], 
                  'reward': [],
                  'pre_reward_duration': []}
    lick_list = []
    wheel_list = []  
    for trial_nb in current_mouse_spike_ds.trials.data:
        if np.isnan(current_mouse_spike_ds.sel(trials=trial_nb)).data.all() or np.isnan(current_mouse_spike_ds.sel(trials=trial_nb).reward_on.data).all(): #No spike fire for all_unit for current_trial
            continue
        
        mouse_dict['times'] = mouse_dict['times'] + list(current_mouse_spike_ds.times.data)
        mouse_dict['trial_nb'] = mouse_dict['trial_nb'] + [trial_nb]*len(current_mouse_spike_ds.times.data)
        mouse_dict['cue1'] = mouse_dict['cue1'] + list(cue_1_array)
        mouse_dict['cue2'] = mouse_dict['cue2'] + list(cue_2_array)
        mouse_dict['cues'] = mouse_dict['cues'] + list(cues_array)
        
        if mouse not in all_spike_dict.keys():
            all_spike_dict[mouse] = {'trial_nb': [], 
                                      'times': [], 
                                      'cue1': [], 
                                      'cue2': [], 
                                      'cues': [], 
                                      'reward': [],
                                      'pre_reward_duration': []}
        
        all_spike_dict[mouse]['times'].append(list(current_mouse_spike_ds.times.data))
        all_spike_dict[mouse]['trial_nb'].append([trial_nb]*len(current_mouse_spike_ds.times.data))
        all_spike_dict[mouse]['cue1'].append(list(cue_1_array))
        all_spike_dict[mouse]['cue2'].append(list(cue_2_array))
        all_spike_dict[mouse]['cues'].append(list(cues_array))
        
        current_pre_reward_duration = extract_pre_reward_duration(current_mouse_spike_ds, trial_nb)
        current_reward_on = extract_reward_on(current_mouse_spike_ds, trial_nb)
        reward_array = (current_mouse_spike_ds.times.data >= current_reward_on) & (current_mouse_spike_ds.times.data <= current_reward_on+0.15)
        if np.all(reward_array == False): #if bin is too big and no intersection can be find we attribute the closest bin time as the reward bin
            distances = abs(current_mouse_spike_ds.times.data  - current_reward_on)
            # Find the index of the closest point
            closest_index = np.argmin(distances)
            # Get the closest point
            reward_array = np.zeros(len(current_mouse_spike_ds.times.data), dtype=bool)
            reward_array[closest_index] = True

        mouse_dict['reward'] = mouse_dict['reward'] + list(reward_array)
        mouse_dict['pre_reward_duration'] = mouse_dict['pre_reward_duration'] + [current_pre_reward_duration]*len(list(reward_array))
        all_spike_dict[mouse]['reward'].append(list(reward_array))
        all_spike_dict[mouse]['pre_reward_duration'].append(current_pre_reward_duration)
        
        current_lick = lick_ds.sel(individue=mouse).sel(trials=trial_nb).data
        if np.isnan(current_lick).all():
            current_lick = np.zeros(len(current_lick))
        lick_list = lick_list + list(current_lick)
        
        current_wheel = wheel_ds.sel(individue=mouse).sel(trials=trial_nb).data
        if np.isnan(current_wheel).all():
            current_wheel = np.zeros(len(current_wheel))
        wheel_list = wheel_list + list(current_wheel)
        
        for unit in current_mouse_spike_ds.individue.data:
            if f'unit_{unit}' not in mouse_dict.keys():
                mouse_dict[f'unit_{unit}'] = []
                
            if f'unit_{unit}' not in all_spike_dict[mouse].keys():
                all_spike_dict[mouse][f'unit_{unit}'] = []
                
            current_firing_trial = current_mouse_spike_ds.sel(individue=unit).sel(trials=trial_nb).data
            if np.isnan(current_firing_trial).all():
                current_firing_trial = np.zeros(len(current_firing_trial))
            
            mouse_dict[f'unit_{unit}']  = mouse_dict[f'unit_{unit}']  + list(current_firing_trial)
            all_spike_dict[mouse][f'unit_{unit}'].append(list(current_firing_trial))
    
    mouse_dict['lick'] = lick_list
    mouse_dict['wheel'] = wheel_list
    lick_df = pd.DataFrame(mouse_dict)
    
    os.makedirs(f'{save_path}/bin_size_{bins_size_s}/{data_set_mode}/{delay}/{pre_reward_duration}/data/individual_mice', exist_ok=True)
    lick_df.to_excel(f'{save_path}/bin_size_{bins_size_s}/{data_set_mode}/{delay}/{pre_reward_duration}/data/individual_mice/mouse_{mouse}_GLM.xlsx', index=False)

len_mouse_dict = {}
for mouse in all_spike_dict.keys():
    current_len = len(all_spike_dict[mouse]['trial_nb'])
    if current_len not in len_mouse_dict.keys():
        len_mouse_dict[current_len] = []
    len_mouse_dict[current_len].append(str(mouse))


def extract_index_list(master_order_list, pre_reward_duration_list):
    index_list = []
    for pre_reward_duration in master_order_list:
        if not pre_reward_duration in pre_reward_duration_list:
            return index_list
        index = pre_reward_duration_list.index(pre_reward_duration)
        index_list.append(index)
        del pre_reward_duration_list[index]
        if len(pre_reward_duration_list) == 0:
            return index_list
    return index_list

final_combined_dict = {}
for key in sorted([key for key in len_mouse_dict.keys()]):
    for mouse in len_mouse_dict[key]:
        mouse_dict = all_spike_dict[mouse]
        if len(final_combined_dict) == 0:
            master_order_list = mouse_dict['pre_reward_duration']
            final_combined_dict['trial_nb'] = [item for sublist in mouse_dict['trial_nb'] for item in sublist]
            final_combined_dict['times'] = [item for sublist in mouse_dict['times'] for item in sublist]
            final_combined_dict['cue1'] = [item for sublist in mouse_dict['cue1'] for item in sublist]
            final_combined_dict['cue2'] = [item for sublist in mouse_dict['cue2'] for item in sublist]
            final_combined_dict['cues'] = [item for sublist in mouse_dict['cues'] for item in sublist]
            final_combined_dict['reward'] = [item for sublist in mouse_dict['reward'] for item in sublist] 
            for unit in [key for key in mouse_dict.keys() if 'unit_' in key]:
                final_combined_dict[unit] = [item for sublist in mouse_dict[unit] for item in sublist]
        else:
            index_list = extract_index_list(master_order_list, mouse_dict['pre_reward_duration'])
            
            for unit in [key for key in mouse_dict.keys() if 'unit_' in key]:
                final_combined_dict[unit] = []
                for index in index_list:
                    final_combined_dict[unit] = final_combined_dict[unit] + mouse_dict[unit][index]
                if len(final_combined_dict[unit]) < len(final_combined_dict['times']):
                    final_combined_dict[unit] = final_combined_dict[unit] + [np.nan]*(len(final_combined_dict['times'])-len(final_combined_dict[unit]))

combined_spike_df = pd.DataFrame(final_combined_dict)
combined_spike_df.to_excel(f'{save_path}/bin_size_{bins_size_s}/{data_set_mode}/{delay}/{pre_reward_duration}/data/spike_all_mice_GLM.xlsx', index=False)
