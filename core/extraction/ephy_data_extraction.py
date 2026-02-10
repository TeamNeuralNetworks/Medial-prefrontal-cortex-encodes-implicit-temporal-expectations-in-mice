# -*- coding: utf-8 -*-
"""
Created on Fri Aug  9 11:14:09 2024

@author: Pierre.LE-CABEC
"""
import numpy as np
import os 
import xarray as xr
import pandas as pd
from tqdm import tqdm
from scipy.signal import iirfilter, sosfiltfilt
import neo
from elephant import signal_processing
import quantities as pq
import matplotlib.pyplot as plt

from core.structure.data_path_iterator import data_path_iterator, check_if_already_saved
from core.structure.get_pre_reward_duration import get_ephy_files_path_metadata_df
from core.structure.Expe_parameters import band_param, base_ephy_sampling_rate, good_channel_for_lfp
import core.extraction.Scalogram as scalogram

def shuffle_2D(array, axis, window):
    
    shape = array.shape
    assert len(shape) == 2
    if axis == 0:
        array = array.T
        
    for trial_indx in range(shape[0]):
        one_d_array = array[trial_indx, window[0]:window[1]+1]
        np.random.shuffle(one_d_array)
        array[trial_indx, window[0]:window[1]+1] = one_d_array
    
    if axis == 0:
        array = array.T
                    
    return array

def shuffle_1D(array, axis, window):
    one_d_array = array[window[0]:window[1]+1]
    np.random.shuffle(one_d_array)
    array[window[0]:window[1]+1] = one_d_array
    return array

def extract_oscillation(raw_sig_path, band):
    raw_sig = np.fromfile(raw_sig_path, dtype=float).reshape(-1, 16)
    
    attribute_dict = {'low_freq': band_param[band]['freq_low'],
                      'high_freq': band_param[band]['freq_high'],
                      'f0': band_param[band]['f0'],
                      'delta_freq': band_param[band]['delta_freq'],
                      'sampling_rate': band_param[band]['tfr_sampling_rate']
                        }
    
    amplitude_map_by_channel_list = []
    for indx, channel_nb in enumerate(good_channel_for_lfp): #the first 8 electrods (first shank) have big artefact for some mice

        complex_map, map_times, freqs, tfr_sampling_rate = \
            scalogram.compute_timefreq(raw_sig[:,channel_nb], base_ephy_sampling_rate, f_start=attribute_dict['low_freq'], f_stop=attribute_dict['high_freq'], delta_freq=attribute_dict['delta_freq'], f0=attribute_dict['f0']) #Delta_freq should be 0.1
            
        amplitude_map_by_channel_list.append(np.abs(complex_map).T) #get amplitude of oscillation

    return np.array(amplitude_map_by_channel_list).T, map_times, attribute_dict, freqs #the amplitude map from the 16 electrodes is averaged

def extract_raw_sig(raw_sig_path, band, channel_list=None, attribute_dict=None):
    raw_sig = np.fromfile(raw_sig_path, dtype=float).reshape(-1, 16)
    if channel_list is None:
        channel_list = good_channel_for_lfp
        
    raw_sig = raw_sig[:, channel_list]
        
    if band != 'raw' or attribute_dict is not None:
        if attribute_dict is None:
            attribute_dict = {'low_freq': band_param[band]['freq_low'],
                              'high_freq': band_param[band]['freq_high'],
                              'sampling_rate': base_ephy_sampling_rate
                                }
        
        raw_sig = bandpass_filter(raw_sig, 
                        order=8, 
                        sample_rate=attribute_dict['sampling_rate'], 
                        freq_low=attribute_dict['low_freq'], 
                        freq_high=attribute_dict['high_freq'], 
                        axis=0)
    else:
        attribute_dict = {'sampling_rate': base_ephy_sampling_rate}
    
    
    start = 0
    step = 1/attribute_dict['sampling_rate']
    length = len(raw_sig)
    end = start + step * length
    map_times = np.arange(start, end, step)
    
    return raw_sig, map_times, attribute_dict

def MA_EEG_Kuramoto(Signals, axis=0, shuffle_window=None):
    
    if shuffle_window is not None:
        for channel in range(Signals.shape[2]):
            Signals[:,:, channel] = shuffle_2D(Signals[:,:, channel], 1, shuffle_window)
    
    # Signals should be a matrix of Hilbert signals (EEG, IMF, composite....) in a
    # channels x samples
    imagv = 1j
    
    # Calculate the angle of the Hilbert per channel
    Signals_Angle = np.angle(Signals)

    # Calculate the exponential of the imagv x angle
    intermediate_K = np.exp(imagv * Signals_Angle)

    # Calculate the Kuramoto
    Kuramoto = np.abs(np.sum(intermediate_K, axis=axis)) / Signals.shape[0]

    return Kuramoto

def bandpass_filter(signal, order=8, sample_rate=20000,freq_low=400,freq_high=2000, axis=0):
    Wn = [freq_low/(sample_rate/2),freq_high/(sample_rate/2)]
    sos_coeff = iirfilter(order ,Wn ,btype='band', ftype='butter', output='sos')
    filtered_signal = sosfiltfilt(sos_coeff, signal, axis=axis)
    
    return filtered_signal

def extract_kuramoto(raw_sig_path, band):
    raw_sig = np.fromfile(raw_sig_path, dtype=float).reshape(-1, 16)
    raw_sig = raw_sig[:, good_channel_for_lfp]
    
    attribute_dict = {'low_freq': band_param[band]['freq_low'],
                      'high_freq': band_param[band]['freq_high'],
                      'sampling_rate': base_ephy_sampling_rate
                        }
    
    filtered_signal = bandpass_filter(raw_sig, 
                    order=8, 
                    sample_rate=attribute_dict['sampling_rate'], 
                    freq_low=attribute_dict['low_freq'], 
                    freq_high=attribute_dict['high_freq'], 
                    axis=0)
    
    current_raw_sig = neo.AnalogSignal(filtered_signal, units=pq.V, t_start=0*pq.s, sampling_rate=20000*pq.Hz)
    
    hilbert_signal = signal_processing.hilbert(current_raw_sig)
    
    #TODO downsample, 20KHz might be a bit much. hilbert_signal = decimate(hilbert_signal, 20, axis=0)  --> 1KHz
    start = 0
    step = 1/attribute_dict['sampling_rate']
    length = len(hilbert_signal)
    end = start + step * length
    map_times = np.arange(start, end, step)
    
    return hilbert_signal, map_times, attribute_dict

def find_nearest_index(array, target):
    differences = np.abs(array - target)  # Compute absolute differences
    index = np.argmin(differences)  # Find the index of the minimum difference
    return index

def center_to_reward(trial_ephy_map_array, map_times, reward_on, sampling_rate, correct_cropped_len):
    """
    To center to the reward we removed the reward time to the map_times.
    In order that all trial can be aline with each other regardless of there reward time we need to cut the begining and the end of trial data
    so that it start at -2.4s and finish at 6s. In this referential all trial can be align.
    """
    center_map_times = map_times - reward_on
    start_index = find_nearest_index(center_map_times, -2.4)
    end_index = find_nearest_index(center_map_times, 6)
    if correct_cropped_len is not None:
        if correct_cropped_len == ((end_index-start_index)+2): #this is due to 0 becoming closer to the previous bin compare to a different reward_time
            if end_index+1 == len(trial_ephy_map_array):
                start_index -= 1
            else:
                end_index += 1
                
        elif correct_cropped_len == (end_index-start_index): #this is due to 0 becoming closer to the next bin compare to a different reward_time
            end_index -= 1
    
    trial_ephy_map_array = trial_ephy_map_array[start_index:end_index+1]
    
    map_times = np.arange(-2.4, 6+(1/sampling_rate), 1/sampling_rate) #this is nececery to insure all time map are identical to properly mean and concatenate all mouse session

    if len(map_times) == len(trial_ephy_map_array)+1:
        map_times = map_times[:-1]
    elif len(map_times) == len(trial_ephy_map_array)-1:
        map_times = np.append(map_times, (map_times[-1]+(1/sampling_rate)))
        
    return trial_ephy_map_array, map_times


def extract_session_ephy_data(ephy_files_path_metadata_df, data_type, reward_center, band, pre_reward_duration, data_set_mode, delay, protocol, trial_subset=None, **kwargs):
    
    ephy_files_path_metadata_df = ephy_files_path_metadata_df.reset_index()
    trial_number_array = np.zeros(len(ephy_files_path_metadata_df['trial_number'].unique()))
    pre_reward_duration_list = []
    session_ephy_map_array = None
    for indx, row in tqdm(ephy_files_path_metadata_df.iterrows(), desc='Trial', total=len(ephy_files_path_metadata_df)):
        raw_sig_path = row['ephy_file_path']
        if 'Empty' in os.path.basename(raw_sig_path):
            continue
        trial_nb = row['trial_number']
        
        if trial_subset is not None:
            if trial_nb < trial_subset[0] or trial_nb > trial_subset[1]:
                continue
            
        if reward_center: #we need to knwo the pre_reward_duration to center to reward and in random delay the last trial of the session is nan because of the bug that shift 
            if np.isnan(row['pre_reward_duration']):
                continue
        
        if data_type == 'raw_sig':
            trial_ephy_map_array, map_times, attribute_dict = extract_raw_sig(raw_sig_path, band)
        elif data_type == 'oscillation_amplitude':
            trial_ephy_map_array, map_times, attribute_dict, freqs = extract_oscillation(raw_sig_path, band)
        elif data_type == 'kuramoto':
            trial_ephy_map_array, map_times, attribute_dict = extract_kuramoto(raw_sig_path, band)
        elif data_type == 'phase_amplitude':
            trial_phase_map_array, phase_map_times, phase_attribute_dict = extract_kuramoto(raw_sig_path, band.split('_')[0])
            trial_phase_map_array = np.median(np.array(trial_phase_map_array), axis=1)
            trial_phase_map_array = np.angle(trial_phase_map_array)
            
            trial_amplitude_map_array, amplitude_map_times, amplitude_attribute_dict, freqs = extract_oscillation(raw_sig_path, band.split('_')[1])
            trial_amplitude_map_array = np.array(trial_amplitude_map_array).mean(axis=1)
            trial_amplitude_map_array = np.median(trial_amplitude_map_array, axis=1)
            
            time_conversion_index_array = np.array([np.abs(phase_map_times - amplitude_time).argmin() for amplitude_time in amplitude_map_times])
            matching_phase = trial_phase_map_array[time_conversion_index_array]
            
            trial_ephy_map_array = np.vstack([trial_amplitude_map_array, matching_phase]).T
            map_times = amplitude_map_times
            attribute_dict = {'phase_low_freq': phase_attribute_dict['low_freq'], 'phase_high_freq': phase_attribute_dict['high_freq'],
                              'amplitude_low_freq': amplitude_attribute_dict['low_freq'], 'amplitude_high_freq': amplitude_attribute_dict['high_freq'], 
                              'amplitude_f0': amplitude_attribute_dict['f0'], 'amplitude_delta_freq': amplitude_attribute_dict['delta_freq'],
                              'sampling_rate': amplitude_attribute_dict['sampling_rate'],
                              }
        elif data_type == 'phase_phase':
            trial_phase_map_array1, map_times, phase_attribute_dict1 = extract_kuramoto(raw_sig_path, band.split('_')[0])
            trial_phase_map_array1 = np.angle(np.median(np.array(trial_phase_map_array1), axis=1))
            
            trial_phase_map_array2, map_times, phase_attribute_dict2 = extract_kuramoto(raw_sig_path, band.split('_')[1])
            trial_phase_map_array2 = np.angle(np.median(np.array(trial_phase_map_array2), axis=1))
            
            trial_ephy_map_array = np.vstack([trial_phase_map_array1, trial_phase_map_array2]).T
            attribute_dict = {'phase1_low_freq': phase_attribute_dict1['low_freq'], 'phase1_high_freq': phase_attribute_dict1['high_freq'],
                              'phase2_low_freq': phase_attribute_dict2['low_freq'], 'phase2_high_freq': phase_attribute_dict2['high_freq'],
                              'sampling_rate': phase_attribute_dict1['sampling_rate'],
                              }
            
        else:
            raise ValueError(f'Unrecognize data_type: {data_type}')
        
        if reward_center:
            correct_cropped_len = None if session_ephy_map_array is None else len(session_ephy_map_array[indx-1])
            trial_ephy_map_array, map_times = center_to_reward(trial_ephy_map_array, map_times, row['reward_on'], attribute_dict['sampling_rate'], correct_cropped_len)
            
        if session_ephy_map_array is None:
            session_ephy_map_array = np.zeros([len(ephy_files_path_metadata_df['trial_number'].unique())]+[dim for dim in trial_ephy_map_array.shape], dtype=trial_ephy_map_array.dtype) #this si done to generate 2d or 3d array depending on the number of dim of trial_ephy_map_array (important for kuramoto)
        
        session_ephy_map_array[indx] = trial_ephy_map_array

        trial_number_array[indx] = trial_nb
        pre_reward_duration_list.append(row['pre_reward_duration'])
        
        del trial_ephy_map_array 
    

    if data_type == 'oscillation_amplitude':
        dims = ('trials', 'times', 'frequency', 'channels')
        coords = {'trials': trial_number_array, 
                  'pre_reward_duration': ('trials', pre_reward_duration_list),
                'times': map_times,
                'channels': good_channel_for_lfp,
                'frequency': freqs,
                }
        
    elif data_type in ['kuramoto', 'raw_sig']:
        dims = ('trials', 'times', 'channels')
        coords = {'trials': trial_number_array, 
                  'pre_reward_duration': ('trials', pre_reward_duration_list),
                'times': map_times,
                'channels': good_channel_for_lfp
                }
    elif data_type == 'phase_amplitude':
        dims = ('trials', 'times', 'data_type')
        coords = {'trials': trial_number_array, 
                  'pre_reward_duration': ('trials', pre_reward_duration_list),
                'times': map_times,
                'data_type': ['amplitude', 'phase']
                }
    elif data_type == 'phase_phase':
        dims = ('trials', 'times', 'band')
        coords = {'trials': trial_number_array, 
                  'pre_reward_duration': ('trials', pre_reward_duration_list),
                'times': map_times,
                'band': [band.split('_')[0], band.split('_')[1]]
                }
    else:
        raise ValueError(f'Unrecognize data_type: {data_type}')
    
    session_ephy_map_array = xr.DataArray(
        session_ephy_map_array,
        dims=dims,
        coords=coords,
        attrs={'band': band, 
               'pre_reward_duration':pre_reward_duration, 
               'reward_center': 1 if reward_center else 0, 
               'data_type': data_type,
               'delay': delay,
               'protocol': protocol,
               **attribute_dict,
               **kwargs},
        name=f"{data_set_mode}"
    )
    
    return session_ephy_map_array

def compute_ephy_data(data_set_mode, 
                      band, 
                      data_type, 
                      pre_reward_duration='all', 
                      save=True, 
                      reward_center=False,
                      return_all_frequency=False, 
                      mouse_list=None, 
                      shuffle_window=None,
                      trial_subset=None,
                      **kwargs):
    
    
    
    print(f'\n{data_type}', data_set_mode, band, pre_reward_duration, f'{"reward_center" if reward_center else "trial_center"}')
    
    info_save_name_dict = {'data_type': data_type, 
                           'data_set_mode': data_set_mode, 
                           'band': band, 
                           'pre_reward_duration': pre_reward_duration, 
                           'reward_center': reward_center, 
                           **kwargs}

    if data_type == 'oscillation_amplitude' and return_all_frequency: #this is done because return_all_frequency is only used for oscillation_amplitude
        info_save_name_dict['return_all_frequency'] = return_all_frequency
    
    if shuffle_window is not None:
        info_save_name_dict['shuffle_window'] = shuffle_window
    
    if trial_subset is not None:
        info_save_name_dict['trial_subset'] = trial_subset

    already_saved, saving_path = check_if_already_saved(**info_save_name_dict)

    
    if already_saved and save:
        print(f'Saved data found, loading from: {saving_path}')
        final_ephy_data_xr = xr.open_dataarray(saving_path)
        if mouse_list is not None: 
            final_ephy_data_xr = final_ephy_data_xr.sel(individue=mouse_list)
        return final_ephy_data_xr
    else:
        print('No saved data has been found, computing from raw data.')
        if mouse_list is not None: 
            print('Save is disable when only a subset of mice are requested')
            save=False
            
        final_ephy_data_dict = {}
        
        iteration_function = data_path_iterator(data_set_mode, **kwargs)

        
        for iteration_path_dict in iteration_function:
            ephy_folder_path, behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['ephy_folder_path'], iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']

            if mouse == '6934' and data_set_mode != 'training': #this mouse has only ephy data for the training (don't know what happen here)
                continue
            elif mouse == '176': #the recordings for this mouse has a lot of low frequency noise and need to be discarded for LFP
                continue
            
            if mouse_list is not None and mouse not in mouse_list:
                continue
            print(mouse, delay, protocol)
            
            ephy_files_path_metadata_df = get_ephy_files_path_metadata_df(behaviour_folder_path, ephy_folder_path, additional_filter_function_list)
            
            if pre_reward_duration != 'all':
                ephy_files_path_metadata_df = ephy_files_path_metadata_df[ephy_files_path_metadata_df['pre_reward_duration'] == pre_reward_duration]
            
            
            if mouse in final_ephy_data_dict: #this is done for P0+first were two protocol session are concatenated into one session (P0 and the first internal control)
                final_ephy_data_dict[mouse] = xr.concat([
                                                        final_ephy_data_dict[mouse], 
                                                        extract_session_ephy_data(ephy_files_path_metadata_df,
                                                                                    data_type,
                                                                                    reward_center=reward_center, 
                                                                                    band=band, 
                                                                                    pre_reward_duration=pre_reward_duration, 
                                                                                    data_set_mode=data_set_mode, 
                                                                                    delay=delay, 
                                                                                    protocol=protocol,
                                                                                    trial_subset=trial_subset)
                                                                      ], dim="trials")
            else:
                final_ephy_data_dict[mouse] = extract_session_ephy_data(ephy_files_path_metadata_df, 
                                                                        data_type,
                                                                        reward_center=reward_center, 
                                                                        band=band, 
                                                                        pre_reward_duration=pre_reward_duration, 
                                                                        data_set_mode=data_set_mode,  
                                                                        delay=delay, 
                                                                        protocol=protocol,
                                                                        trial_subset=trial_subset)
        
        #averaging along the trial dimension (one mean trial per session) and storing everything into a single DataArray
        mouse_list = []
        xarray_list = []
        for mouse in final_ephy_data_dict.keys():
            mouse_list.append(mouse)
            
            if shuffle_window is not None:
                if isinstance(shuffle_window, bool) and shuffle_window:
                    window = (0, len(final_ephy_data_dict[mouse].times))
                else:
                    assert isinstance(shuffle_window, (tuple, list))
                    assert len(shuffle_window) == 2
                    window = []
                    for current_time_window in shuffle_window:
                        abs_diff = np.abs(final_ephy_data_dict[mouse].times - current_time_window)
                        # Find the index of the minimum difference along the specified dimension
                        closest_index = abs_diff.argmin()  
                        window.append(int(closest_index))     
            else:
                window = None

            if data_type == 'raw_sig':
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].median(dim='channels', keep_attrs=True)
                
                # if shuffle_window is not None:
                #     final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].reduce(shuffle_2D, dim='times', window=window)
                
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].mean(dim='trials', skipna=True, keep_attrs=True)
                    
            elif data_type == 'oscillation_amplitude':
                
                if not return_all_frequency:
                    final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].mean(dim='frequency',
                                                                                    keep_attrs=True)
                    
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].median(dim='channels', keep_attrs=True)
                
                # if shuffle_window is not None:
                #     final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].reduce(shuffle_2D, dim='times', window=window)
                
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].mean(dim='trials', skipna=True, keep_attrs=True)

            elif data_type == 'kuramoto':
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].reduce(MA_EEG_Kuramoto, 
                                                                                dim='trials',
                                                                                keep_attrs=True,
                                                                                shuffle_window=window,)
                
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].mean(dim='channels', skipna=True, keep_attrs=True)
                
                
            elif data_type == 'phase_amplitude':
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].where(final_ephy_data_dict[mouse] != 0, drop=True)
            
            elif data_type == 'phase_phase':
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].where(final_ephy_data_dict[mouse] != 0, drop=True)
            
            else:
                raise ValueError(f'Unrecognize data_type: {data_type}')

            if shuffle_window is not None and data_type != 'kuramoto':
                final_ephy_data_dict[mouse] = final_ephy_data_dict[mouse].reduce(shuffle_1D, dim='times', window=window)
                
            xarray_list.append(final_ephy_data_dict[mouse])
            
            final_ephy_data_dict[mouse] = None #this is done to empty the dictionary and realese progressivly the memory used for stroing the DataArray
        del final_ephy_data_dict
        
        
        final_ephy_data_xr = xr.concat(xarray_list, pd.Index(mouse_list, name="individue"))

        if save:
            os.makedirs(os.path.dirname(saving_path), exist_ok=True)
            final_ephy_data_xr.to_netcdf(saving_path, engine='h5netcdf')
            
        return final_ephy_data_xr
                        
        
if __name__ == "__main__":
    phase_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
                                                 delay='Fixed Delay', 
                                                 band=['Delta', 'Theta'], 
                                                 data_type='phase_amplitude', 
                                                 reward_center=False, 
                                                 pre_reward_duration='all',
                                                 save=False)
    # kuramoto_ds = compute_ephy_data(data_set_mode='P0_first', 
    #                                              delay='Fixed Delay', 
    #                                              band='Delta', 
    #                                              data_type='kuramoto', 
    #                                              reward_center=True, 
    #                                              pre_reward_duration='all',
    #                                              save=False)
    
    # oscillation_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
    #                                              delay='Fixed Delay', 
    #                                              band='Delta', 
    #                                              data_type='oscillation_amplitude', 
    #                                              reward_center=True, 
    #                                              pre_reward_duration='all',
    #                                              save=False)
