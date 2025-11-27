# -*- coding: utf-8 -*-
"""
Created on Wed Aug 14 15:31:03 2024

@author: Pierre.LE-CABEC
"""
import xarray as xr
import os
import pandas as pd
from elephant import kernels, statistics, signal_processing, phase_analysis
from elephant.conversion import BinnedSpikeTrain
from astropy.stats import rayleightest, vonmisesmle
import quantities as pq
import neo
import numpy as np

from core.structure.data_path_iterator import data_path_iterator, check_if_already_saved
from core.structure.get_pre_reward_duration import add_pre_reward_duration_to_df, get_ephy_files_path_metadata_df
from core.structure.Expe_parameters import unit_summary_path, band_param, base_ephy_sampling_rate
from core.extraction.ephy_data_extraction import bandpass_filter



def compute_unit_phase(unit_id, unit_spike_data_dict, reward_center):
    
    higher_channel = pd.read_excel(unit_summary_path)
    higher_channel = higher_channel[higher_channel['unit_id'] == unit_id]['higher_channel'].unique().tolist()
    assert len(higher_channel) == 1
    higher_channel = higher_channel[0]
    
    unit_phase_dict = {}
    for spike_train, reward_on, ephy_path in zip(unit_spike_data_dict['spike_train_list'], unit_spike_data_dict['reward_on_list'], unit_spike_data_dict['ephy_path_list']):
        raw_sig = np.fromfile(ephy_path, dtype=float).reshape(-1, 16)[:, higher_channel]
        
        for band in band_param.keys():
            filtered_signal = bandpass_filter(raw_sig, 
                                              order=8, 
                                              sample_rate=base_ephy_sampling_rate, 
                                              freq_low=band_param[band]['freq_low'],
                                              freq_high=band_param[band]['freq_high'], 
                                              axis=0)
            
            if reward_center:
                t_start = -reward_on
            else:
                t_start = 0
            
            filtered_signal = neo.AnalogSignal(filtered_signal, 
                                               units=pq.V, 
                                               t_start=t_start*pq.s, 
                                               sampling_rate=base_ephy_sampling_rate*pq.Hz)
            
            hilbert_signal = signal_processing.hilbert(filtered_signal)                
            
            if len(spike_train) > 0:
                phases, amps, times = phase_analysis.spike_triggered_phase(hilbert_signal,
                                                                            spike_train,
                                                                            interpolate=True) 
                phases = (np.array(phases) + 2 * np.pi) % (2 * np.pi)
                phases = list(phases[0])
            else:
                phases = []
            
            if band not in unit_phase_dict.keys():
                unit_phase_dict[band] = phases
            else:
                unit_phase_dict[band] = unit_phase_dict[band] + phases
    
    locked = []
    not_locked = []
    for band, phases in unit_phase_dict.items():
        p_value = rayleightest(np.array(phases))
        mu, kappa = vonmisesmle(np.array(phases))
        if p_value < 0.05:
            phase_lock = True
            locked.append(band)
        else:
            phase_lock = False
            not_locked.append(band)
        unit_phase_dict[band] = {'p_value': p_value, 'phase_lock': phase_lock, 'kappa': kappa, 'mu': mu}
    
    print(f'Unit {unit_id}: Locked {locked}, Not Locked {not_locked}')
             
    return unit_phase_dict

def compute_spiking_rate(data_set_mode, 
                         bins_size_s=0.05, 
                         min_spike_per_trial=0,
                         convolved_spike=True, 
                         zscore=False, 
                         pre_reward_duration='all', 
                         save=True, 
                         reward_center=False, 
                         return_spike_train=False, 
                         compute_phase_lock=True,
                         return_all_trial=False,
                         unit_list=None,
                         trial_subset=None,
                         shuffle=False,
                         **kwargs):
    
    if data_set_mode == 'training':
        raise ValueError('Spike sorting has not been done on training data')
    
    print('\nSpike', data_set_mode, pre_reward_duration, f'{"reward_center" if reward_center else "trial_center"}')
    
    
    info_save_name_dict = {'data_type': 'spike', 
                           'data_set_mode': data_set_mode, 
                           'pre_reward_duration': pre_reward_duration, 
                           'reward_center': reward_center, 
                           'convolved_spike': convolved_spike,
                           'zscore': zscore,
                           **kwargs}


    if trial_subset is not None:
        info_save_name_dict['trial_subset'] = trial_subset
    
    if shuffle:
        info_save_name_dict['shuffle'] = shuffle
        
    already_saved, saving_path = check_if_already_saved(**info_save_name_dict)
    
    if already_saved and save:
        print(f'Saved data found, loading from: {saving_path}')
        return xr.open_dataarray(saving_path)
    else:
        print('No saved data has been found, computing from raw data.')
        
        iteration_function = data_path_iterator(data_set_mode, **kwargs)
        final_spike_data_dict = {}
        
        unit_id_mouse_dict = {}
        
        for iteration_path_dict in iteration_function:
            spike_folder_path, ephy_folder_path, behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['spike_folder_path'], iteration_path_dict['ephy_folder_path'], iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']
            
            if mouse == '6934': #this mouse has only ephy data for the training (don't know what happen there)
                continue
            
            if not os.path.exists(spike_folder_path):
                print(f'No unit found for mouse session: {mouse}_{delay}_{protocol}')
                continue
            
            print(mouse, delay, protocol)
            unit_path_list = [f'{spike_folder_path}/{f}' for f in os.listdir(spike_folder_path) if f.endswith('.xlsx') and 'Unit_' in f]
            
            ephy_files_path_metadata_df = get_ephy_files_path_metadata_df(behaviour_folder_path, ephy_folder_path, additional_filter_function_list)

            for unit_path in unit_path_list:
                
                
                unit_df = pd.read_excel(unit_path)
                
                unit_id = unit_df['unit_id'].unique().tolist()
                assert len(unit_id) == 1
                unit_id = unit_id[0]
                
                if unit_list is not None:
                    if unit_id not in unit_list:
                        continue
                
                unit_id_mouse_dict[unit_id] = mouse
                
                unit_df = add_pre_reward_duration_to_df(
                    behaviour_folder_path, unit_df, verbose=False)
        
                if additional_filter_function_list is not None and data_set_mode != 'stim':
                    for additional_filter_function in additional_filter_function_list:
                        unit_df = additional_filter_function(unit_df)
                    
                if pre_reward_duration != 'all':
                    unit_df = unit_df[unit_df['pre_reward_duration'] == pre_reward_duration]
                    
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
                ephy_path_list = []
                for trial_nb in unit_df['trial_number'].unique():
                    if trial_subset is not None:
                        if trial_nb < trial_subset[0] or trial_nb > trial_subset[1]:
                            continue
                    current_trial_spike = unit_df[unit_df['trial_number'] == trial_nb]
                    
                    if len(current_trial_spike) <= min_spike_per_trial:
                        continue
                    
                    ephy_file_path = ephy_files_path_metadata_df[ephy_files_path_metadata_df['trial_number'] == trial_nb]['ephy_file_path'].tolist()
                    assert len(ephy_file_path) == 1
                    ephy_path_list.append(ephy_file_path[0])
                    
                    trial_number_list.append(trial_nb)
                    pre_reward_duration_list.append(np.nan if np.isnan(current_trial_spike['pre_reward_duration'].unique()).all() else int(current_trial_spike['pre_reward_duration'].unique()))
                    reward_on_list.append(np.nan if np.isnan(current_trial_spike['reward_on'].unique()).all() else float(current_trial_spike['reward_on'].unique()))
                    
                    if shuffle:
                        current_trial_spike = np.random.uniform(0, 9, size=len(current_trial_spike['time']))
                    else:
                        current_trial_spike = current_trial_spike['time']
                        
                    current_trial_spike = neo.SpikeTrain(current_trial_spike, units='sec', t_start=t_start, t_stop=t_stop)
                    
                    spike_train_list.append(current_trial_spike)
                
                if len(spike_train_list) == 0:
                    continue
                
                if convolved_spike:
                    kernel = kernels.GaussianKernel(sigma=100 * pq.ms)
                    rates = statistics.instantaneous_rate(spike_train_list,
                                                        sampling_period=bins_size_s * pq.s,
                                                        kernel=kernel)
                    if zscore:
                        signal_processing.zscore(rates)
                    
                else:
                    rates = BinnedSpikeTrain(spike_train_list, bin_size=bins_size_s * pq.s).to_array()
                    rates = rates * 1/bins_size_s #convert to mean firing rate per bin
                    if zscore: 
                        rates = neo.AnalogSignal(rates, units=pq.Hz, t_start=0*pq.s, sampling_period=bins_size_s*pq.s)
                        signal_processing.zscore(rates)
                        
                    rates = rates.T
                    
                if len(map_times) == len(rates)+1:
                    map_times = map_times[:-1]
                elif len(map_times) == len(rates)-1:
                    map_times = np.append(map_times, (map_times[-1]+bins_size_s))
                
                if unit_id in final_spike_data_dict: #this is done for P0+first were two protocol session are concatenated into one session (P0 and the first internal control)
                    assert (map_times == final_spike_data_dict[unit_id]['map_times']).all()
                    assert delay == final_spike_data_dict[unit_id]['delay']
                    assert protocol == final_spike_data_dict[unit_id]['protocol']
                    
                    final_spike_data_dict[unit_id] = {'trial_number_list': final_spike_data_dict[unit_id]['trial_number_list'] + trial_number_list,
                                                      'rates': np.concatenate([final_spike_data_dict[unit_id]['rates'], rates], axis=1),
                                                      'spike_train_list': final_spike_data_dict[unit_id]['spike_train_list'] + spike_train_list,
                                                      'ephy_path_list' : final_spike_data_dict[unit_id]['ephy_path_list'] + ephy_path_list,
                                                      'pre_reward_duration_list': final_spike_data_dict[unit_id]['pre_reward_duration_list'] + pre_reward_duration_list,
                                                      'reward_on_list': final_spike_data_dict[unit_id]['reward_on_list'] + reward_on_list,
                                                      'mouse': unit_id_mouse_dict[unit_id], 
                                                      'map_times': map_times,
                                                      'delay': delay,
                                                      'protocol': protocol
                                                      }

                else:
                    final_spike_data_dict[unit_id] = {'trial_number_list': trial_number_list,
                                                      'rates': rates,
                                                      'spike_train_list': spike_train_list,
                                                      'ephy_path_list' : ephy_path_list,
                                                      'pre_reward_duration_list': pre_reward_duration_list,
                                                      'reward_on_list': reward_on_list,
                                                      'mouse': unit_id_mouse_dict[unit_id],
                                                      'map_times': map_times,
                                                      'delay': delay,
                                                      'protocol': protocol
                                                      }

        if return_spike_train:
            return final_spike_data_dict
        else:
            #averaging along the trial dimension (one mean trial per session) and storing everything into a single DataArray
            unit_session_list = []
            mouse_session_list = []
            xarray_list = []
            
            if compute_phase_lock:
                phase_dict = {}
                
            for unit_id in final_spike_data_dict.keys():
                rate_xr = xr.DataArray(
                                        final_spike_data_dict[unit_id]['rates'],
                                        dims=('times', 'trials'),
                                        coords={'trials': final_spike_data_dict[unit_id]['trial_number_list'], 
                                                'pre_reward_duration': ('trials', final_spike_data_dict[unit_id]['pre_reward_duration_list']),
                                                'reward_on': ('trials', final_spike_data_dict[unit_id]['reward_on_list']),
                                                'times': final_spike_data_dict[unit_id]['map_times']},
                                        attrs={'pre_reward_duration':pre_reward_duration, 
                                               'delay': final_spike_data_dict[unit_id]['delay'],
                                               'protocol': final_spike_data_dict[unit_id]['protocol'],
                                               'reward_center':'true' if reward_center else 'False', 
                                               'data_type': 'spike',
                                               'bins_size_s': bins_size_s,
                                               **kwargs},
                                        name=f"{data_set_mode}"
                                    )
                
                if compute_phase_lock:
                    unit_phase_dict = compute_unit_phase(unit_id, final_spike_data_dict[unit_id], reward_center)
                    for band in unit_phase_dict.keys():
                        if band not in phase_dict.keys():
                            phase_dict[band] = {'phase_lock': [unit_phase_dict[band]['phase_lock']], 'p_value': [unit_phase_dict[band]['p_value']], 'kappa': [unit_phase_dict[band]['kappa']], 'mu': [unit_phase_dict[band]['mu']]}
                        else:
                            phase_dict[band]['phase_lock'].append(unit_phase_dict[band]['phase_lock'])
                            phase_dict[band]['p_value'].append(unit_phase_dict[band]['p_value'])
                            phase_dict[band]['kappa'].append(unit_phase_dict[band]['kappa'])
                            phase_dict[band]['mu'].append(unit_phase_dict[band]['mu'])
                
                unit_session_list.append(unit_id)

                if return_all_trial:
                    xarray_list.append(rate_xr)
                else:
                    xarray_list.append(rate_xr.mean(dim='trials', skipna=True, keep_attrs=True))
                    
                mouse_session_list.append(unit_id_mouse_dict[unit_id])
                final_spike_data_dict[unit_id] = None #this is done to empty the dictionary and realese progressivly the memory used for stroing the DataArray
            del final_spike_data_dict
            
            final_spike_data_xr = xr.concat(xarray_list, pd.Index(unit_session_list, name="individue"))
            final_spike_data_xr = final_spike_data_xr.assign_coords(mouse=("individue", mouse_session_list))
            
            if compute_phase_lock:
                for band in phase_dict.keys():
                    final_spike_data_xr = final_spike_data_xr.assign_coords({f'{band}_locked': ("individue", phase_dict[band]['phase_lock'])})
                    final_spike_data_xr = final_spike_data_xr.assign_coords({f'{band}_locked_pvalue': ("individue", phase_dict[band]['p_value'])})
                    final_spike_data_xr = final_spike_data_xr.assign_coords({f'{band}_kappa': ("individue", phase_dict[band]['kappa'])})
                    final_spike_data_xr = final_spike_data_xr.assign_coords({f'{band}_mu': ("individue", phase_dict[band]['mu'])})
    
            if save:
                os.makedirs(os.path.dirname(saving_path), exist_ok=True)
                final_spike_data_xr.to_netcdf(saving_path)
                
            return final_spike_data_xr
                
                
if __name__ == "__main__":
    compute_spiking_rate(data_set_mode='P0_first', bins_size_s=0.05, convolved_spike=True, zscore=False, pre_reward_duration='all', save=True, reward_center=True, delay='Fixed Delay')