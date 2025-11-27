# -*- coding: utf-8 -*-
"""
Created on Fri May  9 17:23:02 2025

@author: Pierre.LE-CABEC
"""

import h5py
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate



delay, pre_reward_duration = 'Fixed Delay', 500
base_save_path = rf'D:\PaperFede\processed_data\auROC\pre-post\{pre_reward_duration}'

spike_stim_ds = compute_spiking_rate(data_set_mode='post_stim', 
                                        convolved_spike=True,
                                        zscore=False, 
                                        pre_reward_duration=pre_reward_duration, 
                                        reward_center=False, 
                                        delay=delay,
                                        return_all_trial=True,
                                        save=False,
                                        compute_phase_lock=False,
                                        )


spike_no_stim_ds = compute_spiking_rate(data_set_mode='pre_stim', 
                                        convolved_spike=True,
                                        zscore=False, 
                                        pre_reward_duration=pre_reward_duration, 
                                        reward_center=False, 
                                        delay=delay,
                                        return_all_trial=True,
                                        save=False,
                                        compute_phase_lock=False,
                                        )

for individue in spike_no_stim_ds.individue.data:
    if individue not in spike_stim_ds.individue:
        continue
    current_indiviude_no_stim = spike_no_stim_ds.sel(individue=[individue])
    current_indiviude_stim = spike_stim_ds.sel(individue=[individue])
    
    assert (spike_no_stim_ds.times == current_indiviude_stim.times).all()
    current_time_map = spike_no_stim_ds.times
    
    assert current_indiviude_no_stim.shape[0] == 1
    curent_no_stim_firing_rate = current_indiviude_no_stim.data[0,:,:].T
    curent_no_stim_firing_rate = curent_no_stim_firing_rate[~np.isnan(curent_no_stim_firing_rate).all(axis=1)] #removing row with nan 
    current_label_no_stim = np.full(curent_no_stim_firing_rate.shape[0], 'pre_stim', dtype=object)
    
    assert current_indiviude_stim.shape[0] == 1
    curent_stim_firing_rate = current_indiviude_stim.data[0,:,:].T
    curent_stim_firing_rate = curent_stim_firing_rate[~np.isnan(curent_stim_firing_rate).all(axis=1)] #removing row with nan 
    current_label_stim = np.full(curent_stim_firing_rate.shape[0], 'post_stim', dtype=object)

    print(curent_no_stim_firing_rate.shape, curent_stim_firing_rate.shape)
    current_firing_rate = np.vstack([curent_no_stim_firing_rate, curent_stim_firing_rate])
    current_label = np.hstack([current_label_no_stim, current_label_stim])
    
    with h5py.File(fr'{base_save_path}\unit_nb{individue}.h5', 'w') as f:
        f.create_dataset('firing_rate', data=current_firing_rate)
        f.create_dataset('label', data=current_label)
        f.create_dataset('time_map', data=current_time_map)
    
    