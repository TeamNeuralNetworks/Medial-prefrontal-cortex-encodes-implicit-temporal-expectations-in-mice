
# -*- coding: utf-8 -*-
"""
Created on Wed Aug 14 15:31:03 2024

@author: Pierre.LE-CABEC
"""
import xarray as xr
import os
import pandas as pd
from elephant import kernels, statistics, signal_processing
from elephant.conversion import BinnedSpikeTrain
import quantities as pq
import neo
import numpy as np

from core.structure.data_path_iterator import data_path_iterator, check_if_already_saved
from core.structure.get_pre_reward_duration import add_pre_reward_duration_to_df



def compute_spiking_rate(data_set_mode, 
                         bins_size_s=0.05, 
                         convolved_spike=False, 
                         zscore=False, 
                         pre_reward_duration='all', 
                         save=True, 
                         reward_center=False, 
                         return_spike_train=False, 
                         **kwargs):
    
    if data_set_mode == 'training':
        raise ValueError('Spike sorting has not been done on training data')
    
    print('\nSpike', data_set_mode, pre_reward_duration, f'{"reward_center" if reward_center else "trial_center"}')
    
    already_saved, saving_path = check_if_already_saved(data_type='spike', 
                                                        data_set_mode=data_set_mode, 
                                                        pre_reward_duration=pre_reward_duration, 
                                                        reward_center=reward_center, 
                                                        convolved_spike=convolved_spike,
                                                        zscore=zscore,
                                                        **kwargs)
    
    if already_saved and save:
        print(f'Saved data found, loading from: {saving_path}')
        return xr.open_dataarray(saving_path)
    else:
        print('No saved data has been found, computing from raw data.')
        
        iteration_function = data_path_iterator(data_set_mode, **kwargs)
        final_spike_data_dict = {}
        
        unit_id_mouse_dict = {}
        
        for iteration_path_dict in iteration_function:
            spike_folder_path, behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['spike_folder_path'], iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']

            if mouse == '6934': #this mouse has only ephy data for the training (don't know what happen there)
                continue
            
            if not os.path.exists(spike_folder_path):
                print(f'No unit found for mouse session: {mouse}_{delay}_{protocol}')
                continue
            
            print(mouse, delay, protocol)
            unit_path_list = [f'{spike_folder_path}/{f}' for f in os.listdir(spike_folder_path) if f.endswith('.xlsx') and 'Unit_' in f]

            for unit_path in unit_path_list:
                unit_df = pd.read_excel(unit_path)
                
                unit_id = unit_df['unit_id'].unique().tolist()
                assert len(unit_id) == 1
                unit_id = unit_id[0]
                
                unit_id_mouse_dict[unit_id] = mouse
                
                unit_df = add_pre_reward_duration_to_df(
                    behaviour_folder_path, unit_df, verbose=False)
        
                if additional_filter_function_list is not None and data_set_mode != 'stim':
                    for additional_filter_function in additional_filter_function_list:
                        unit_df = additional_filter_function(unit_df)
                    
                if pre_reward_duration != 'all':
                    unit_df = unit_df[unit_df['pre_reward_duration']
                                            == pre_reward_duration]
                if len(unit_df) == 0:
                    print(f'\tUnit: {unit_id} ({len(unit_df)} spikes, {len(unit_df["trial_number"].unique())} trial)')
                    continue
                
                
                print(f'\tUnit: {unit_id} ({len(unit_df)} spikes, {len(unit_df["trial_number"].unique())} trial)')
                
                if reward_center:
                    t_start = -2.4
                    t_stop = 6
                    unit_df['time'] = unit_df['time'] - unit_df['reward_on']
                    unit_df = unit_df[(unit_df['time'] >= t_start) & (unit_df['time'] <= t_stop)] #Nececessery as we need to crop value in order to have the same time referential accross all pre_reward_duration
                else:
                    t_start = 0
                    t_stop = 9
                    
                map_times = np.arange(t_start, t_stop+bins_size_s, bins_size_s)
                spike_train_list = []
                trial_number_list = []
                pre_reward_duration_list = []
                reward_on_list = []
                for trial_nb in unit_df['trial_number'].unique():
                    current_trial_spike = unit_df[unit_df['trial_number'] == trial_nb]
                    trial_number_list.append(trial_nb)

                    pre_reward_duration_list.append(np.nan if np.isnan(current_trial_spike['pre_reward_duration'].unique()).all() else int(current_trial_spike['pre_reward_duration'].unique()))
                    
                    reward_on_list.append(np.nan if np.isnan(current_trial_spike['reward_on'].unique()).all() else float(current_trial_spike['reward_on'].unique()))
                    
                    current_trial_spike = neo.SpikeTrain(current_trial_spike['time'], units='sec', t_start=t_start, t_stop=t_stop)
                    spike_train_list.append(current_trial_spike)
                
                if convolved_spike:
                    kernel = kernels.GaussianKernel(sigma=100 * pq.ms)
                    rates = statistics.instantaneous_rate(spike_train_list,
                                                        sampling_period=bins_size_s * pq.s,
                                                        kernel=kernel)
                    if zscore:
                        signal_processing.zscore(rates)
                else:
                    rates = BinnedSpikeTrain(spike_train_list, bin_size=bins_size_s * pq.s,).to_array()
                    rates = rates * 1/bins_size_s #convert to mean firing rate per bin
                    if zscore: 
                        rates = neo.AnalogSignal(rates, units=pq.Hz, t_start=0*pq.s, sampling_period=bins_size_s*pq.s)
                        signal_processing.zscore(rates)
                        
                    rates = rates.T
                    
                if len(map_times) == len(rates)+1:
                    map_times = map_times[:-1]
                elif len(map_times) == len(rates)-1:
                    map_times = np.append(map_times, (map_times[-1]+bins_size_s))
                
                
                rate_xr = xr.DataArray(
                                        rates,
                                        dims=('times', 'trials'),
                                        coords={'trials': trial_number_list, 
                                                'times': map_times},
                                        attrs={'pre_reward_duration':pre_reward_duration, 
                                               'delay': delay,
                                               'protocol': protocol,
                                               'reward_center':reward_center, 
                                               'data_type': 'spike',
                                               'bins_size_s': bins_size_s,
                                               **kwargs},
                                        name=f"{data_set_mode}"
                                    )
                
                if unit_id in final_spike_data_dict: #this is done for P0+first were two protocol session are concatenated into one session (P0 and the first internal control)
                    if return_spike_train:
                        final_spike_data_dict[unit_id] = {'trial_number_list': final_spike_data_dict[unit_id]['trial_number_list'] + trial_number_list,
                                                          'spike_train_list': final_spike_data_dict[unit_id]['spike_train_list'] + spike_train_list,
                                                          'pre_reward_duration_list': final_spike_data_dict[unit_id]['pre_reward_duration_list'] + pre_reward_duration_list,
                                                          'reward_on_list': final_spike_data_dict[unit_id]['reward_on_list'] + reward_on_list,
                                                          'mouse': unit_id_mouse_dict[unit_id]
                                                          }
                    else:
                        final_spike_data_dict[unit_id] = xr.concat([
                                                                    final_spike_data_dict[unit_id], 
                                                                    rate_xr
                                                                    ], dim="trials")
                else:
                    if return_spike_train:
                        final_spike_data_dict[unit_id] = {'trial_number_list': trial_number_list,
                                                          'spike_train_list': spike_train_list,
                                                          'pre_reward_duration_list': pre_reward_duration_list,
                                                          'reward_on_list': reward_on_list,
                                                          'mouse': unit_id_mouse_dict[unit_id]
                                                          }
                    else:
                        final_spike_data_dict[unit_id] = rate_xr
                    
        if return_spike_train:
            return final_spike_data_dict
        
        else:
            #averaging along the trial dimension (one mean trial per session) and storing everything into a single DataArray
            unit_session_list = []
            mouse_session_list = []
            xarray_list = []
            for unit_id in final_spike_data_dict.keys():
                unit_session_list.append(unit_id)
                xarray_list.append(final_spike_data_dict[unit_id].mean(dim='trials', skipna=True, keep_attrs=True))
                mouse_session_list.append(unit_id_mouse_dict[unit_id])
                final_spike_data_dict[unit_id] = None #this is done to empty the dictionary and realese progressivly the memory used for stroing the DataArray
            del final_spike_data_dict
            
            final_spike_data_xr = xr.concat(xarray_list, pd.Index(unit_session_list, name="individue"))
            final_spike_data_xr = final_spike_data_xr.assign_coords(mouse=("individue", mouse_session_list))
    
            if save:
                os.makedirs(os.path.dirname(saving_path), exist_ok=True)
                final_spike_data_xr.to_netcdf(saving_path)
                
            return final_spike_data_xr
                
                
if __name__ == "__main__":
    compute_spiking_rate(data_set_mode='P0_first', bins_size_s=0.05, convolved_spike=True, zscore=False, pre_reward_duration='all', save=True, reward_center=True, delay='Fixed Delay')