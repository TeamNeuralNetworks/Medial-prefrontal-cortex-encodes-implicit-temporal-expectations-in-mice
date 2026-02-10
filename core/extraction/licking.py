# -*- coding: utf-8 -*-
"""
Created on Thu Aug  8 13:53:04 2024

@author: Pierre.LE-CABEC
"""
import os
import pandas as pd
import xarray as xr
import numpy as np


from core.structure.data_path_iterator import data_path_iterator, check_if_already_saved
from core.structure.get_pre_reward_duration import add_pre_reward_duration_to_df

def remouve_double_lick_artefact(licking_df):
    licking_df.reset_index(drop=True)
    
    filtered_lick_series_list= []
    for indx, row in licking_df.iterrows():
        if indx == 0: #the first lick is automaticaly added to lick_nb_pre_reward_filtered
            filtered_lick_series_list.append(row)
        else:
            if row['trial_number'] != filtered_lick_series_list[-1]['trial_number']:
                filtered_lick_series_list.append(row)
                continue
            else:
                last_lick_time = filtered_lick_series_list[-1]['lick_rate']
            
            if (row['lick_rate']-last_lick_time) < 0.025: #If two sucessive lick are less than 25 ms appart the first one is not counted
                continue
            else:
                filtered_lick_series_list.append(row)
    
    licking_df = pd.concat(filtered_lick_series_list, axis=1).T.reset_index(drop=True)
    
    return licking_df

def compute_average_licking_training_session(data_set_mode,
                                             pre_reward_duration='all', 
                                             bins_size_s=0.01, 
                                             reward_center=False, 
                                             save=True, 
                                             return_all_trial=False, 
                                             trial_subset=None,
                                             pre_reward_order=None,
                                             **kwargs):
    
    print('\nLick', data_set_mode, pre_reward_duration, f'{"reward_center" if reward_center else "trial_center"}')
    
    info_save_name_dict = {'data_type': 'lick', 
                           'data_set_mode': data_set_mode, 
                           'pre_reward_duration': pre_reward_duration, 
                           'reward_center': reward_center, 
                           'bins_size_s': bins_size_s,
                           **kwargs}
    
    if trial_subset is not None:
        info_save_name_dict['trial_subset'] = trial_subset
        
    if pre_reward_order is not None:
        info_save_name_dict['pre_reward_order'] = pre_reward_order
        
    already_saved, saving_path = check_if_already_saved(**info_save_name_dict)
    
    if already_saved and save and not return_all_trial:
        print(f'Saved data found, loading from: {saving_path}')
        return xr.open_dataarray(saving_path)
    else:
        
        if reward_center:
            bins = np.arange(-2.4, 7+bins_size_s, bins_size_s)
        else:
            bins = np.arange(0, 10+bins_size_s, bins_size_s)
        bins_label = bins[:-1]
        
        final_licking_df = pd.DataFrame()
    
        iteration_function = data_path_iterator(data_set_mode, **kwargs)
    
        for iteration_path_dict in iteration_function:
            behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']
            print(mouse, delay, protocol)
    
            licking_files_path_list = [f for f in os.listdir(
                behaviour_folder_path) if f.endswith('.lick')]
            assert len(licking_files_path_list) == 1
            licking_files_path = f'{behaviour_folder_path}/{licking_files_path_list[0]}'
    
            licking_df = pd.read_csv(licking_files_path, sep="\t", header=None, names=[
                                     'trial_number', 'lick_rate'])
            
            licking_df['lick_rate'] = licking_df['lick_rate'].str.replace(',', '.').astype(
                float)  # convert french float notation to python float notation
    
            licking_df = add_pre_reward_duration_to_df(
                behaviour_folder_path, licking_df)
    
            if additional_filter_function_list is not None:
                for additional_filter_function in additional_filter_function_list:
                    licking_df = additional_filter_function(licking_df)
            
            if trial_subset is not None:
                licking_df = licking_df[(licking_df['trial_number']>=trial_subset[0]) & (licking_df['trial_number']<=trial_subset[1])]
            
            if pre_reward_duration != 'all':
                licking_df = licking_df[licking_df['pre_reward_duration']
                                        == pre_reward_duration]
            
            if pre_reward_order is not None:
                t = licking_df.groupby('trial_number')['pre_reward_duration'].mean()
                t = t.reset_index()
                t['previous_pre_reward'] = [np.nan] + t['pre_reward_duration'].tolist()[:-1]
            
            # some trial are slightly longer than 10 so those value are deleted
            licking_df = licking_df[licking_df['lick_rate']
                                    < 10].reset_index(drop=True)
            
            if len(licking_df) == 0:
                print(f'Empty session for {mouse}, {delay}, {protocol}')
            else:
                # removing double lick (25ms has been choosen based on the histogram of the time between lick)
                licking_df = remouve_double_lick_artefact(licking_df)
            
            if reward_center:
                licking_df['lick_rate'] = licking_df['lick_rate'] - licking_df['reward_on']
    
            licking_df['time'] = pd.cut(
                licking_df['lick_rate'], bins=bins, labels=bins_label, right=False)
            licking_df['time'] = licking_df['time'].astype(float)
            licking_df['mouse'] = [mouse]*len(licking_df)
            licking_df['delay'] = [delay]*len(licking_df)
            licking_df['protocol'] = [protocol]*len(licking_df)
            final_licking_df = pd.concat([final_licking_df, licking_df])
        
        if return_all_trial:

            final_licking_df = final_licking_df.groupby(['time', 'mouse', 'delay', 'protocol', 'trial_number', 'pre_reward_duration'])[
                'lick_rate'].count()/bins_size_s
            final_licking_df = final_licking_df.reset_index()
            
            # this is done so the number of lick per bin is divided by the number of trial each mouse as licked at least once
            # and convertion to DataArray so that all data have the same structure
            xarray_list = []
            mouse_session_list = []
            for (mouse, delay, protocol), current_session_lick_df in final_licking_df.groupby(['mouse', 'delay', 'protocol']):
                final_mouse_licking_list = []
                times = None
                trial_number_list = []
                pre_reward_duration_list = []
                for (trial_nb, ), current_trial_session_dict in current_session_lick_df.groupby(['trial_number']):
                    
                    if len(current_trial_session_dict) < len(bins_label): #some bin are empty (not even one lick on this specific bin for the all session)
                        missing_bins = bins_label[~np.isin(bins_label, current_trial_session_dict['time'].tolist())]
                        row_to_add = {'time': missing_bins,
                                      'mouse': [mouse]*len(missing_bins),
                                      'delay': [delay]*len(missing_bins),
                                      'protocol': [protocol]*len(missing_bins),
                                      'lick_rate': [0]*len(missing_bins),
                                      'trial_number': [trial_nb]*len(missing_bins),
                                      'pre_reward_duration': [current_trial_session_dict['pre_reward_duration'].iloc[0]]*len(missing_bins),
                                      }
                        current_trial_session_dict = pd.concat([current_trial_session_dict, pd.DataFrame(row_to_add)])
                        current_trial_session_dict = current_trial_session_dict.sort_values(by='time')
                        
                    if times is not None:
                        assert times == current_trial_session_dict['time'].tolist()
                    times = current_trial_session_dict['time'].tolist()
                    trial_number_list.append(trial_nb)
                    final_mouse_licking_list.append(current_trial_session_dict['lick_rate'])
                    pre_reward_duration_list.append(current_trial_session_dict['pre_reward_duration'].iloc[0])
                                
                xarray_list.append(xr.DataArray(
                                            np.array(final_mouse_licking_list).T,
                                            dims=('times', 'trials'),
                                            coords={'times': times,
                                                    'trials': trial_number_list,
                                                    'pre_reward_duration': ('trials', pre_reward_duration_list)},
                                            attrs={'pre_reward_duration':pre_reward_duration, 
                                                   'delay': delay,
                                                   'protocol': protocol,
                                                   'reward_center':reward_center, 
                                                   'data_type': 'lick',
                                                   'bins_size_s': bins_size_s,
                                                   **kwargs},
                                            name=f"{data_set_mode}")
                    )
                mouse_session_list.append(mouse)
                
            return xr.concat(xarray_list, pd.Index(mouse_session_list, name="individue"))
            
            
        else:
            trial_nb_by_mouse = final_licking_df.groupby(['mouse', 'delay', 'protocol'])[
                'trial_number'].unique().apply(len)
            trial_nb_by_mouse = trial_nb_by_mouse.reset_index()
            final_licking_df = final_licking_df.groupby(['time', 'mouse', 'delay', 'protocol'])[
                'lick_rate'].count()/bins_size_s
            final_licking_df = final_licking_df.reset_index()

            # this is done so the number of lick per bin is divided by the number of trial each mouse as licked at least once
            # and convertion to DataArray so that all data have the same structure
            xarray_list = []
            mouse_session_list = []
            for index, row in trial_nb_by_mouse.iterrows():
                mask = (final_licking_df['mouse'] == row['mouse']) & \
                       (final_licking_df['delay'] == row['delay']) & \
                       (final_licking_df['protocol'] == row['protocol'])
                 
                current_session_lick_df = final_licking_df[mask]
                
                if len(current_session_lick_df) < len(bins_label): #some bin are empty (not even one lick on this specific bin for the all session)
                    missing_bins = bins_label[~np.isin(bins_label, current_session_lick_df['time'].tolist())]
                    row_to_add = {'time': missing_bins,
                                  'mouse': [row['mouse']]*len(missing_bins),
                                  'delay': [row['delay']]*len(missing_bins),
                                  'protocol': [row['protocol']]*len(missing_bins),
                                  'lick_rate': [0]*len(missing_bins),
                                  }
                    current_session_lick_df = pd.concat([current_session_lick_df, pd.DataFrame(row_to_add)])
                    current_session_lick_df = current_session_lick_df.sort_values(by='time')
                                
                xarray_list.append(xr.DataArray(
                                            current_session_lick_df['lick_rate'] / row['trial_number'],
                                            dims=('times'),
                                            coords={'times': current_session_lick_df['time']},
                                            attrs={'pre_reward_duration':pre_reward_duration, 
                                                   'delay': delay,
                                                   'protocol': protocol,
                                                   'reward_center':1 if reward_center else 0,   
                                                   'data_type': 'lick',
                                                   'bins_size_s': bins_size_s,
                                                   **kwargs},
                                            name=f"{data_set_mode}")
                    )
                mouse_session_list.append(row['mouse'])
                
            final_lick_data_xr = xr.concat(xarray_list, pd.Index(mouse_session_list, name="individue"))
            
            if save and not return_all_trial:
                os.makedirs(os.path.dirname(saving_path), exist_ok=True)
                final_lick_data_xr.to_netcdf(saving_path)
            
            return final_lick_data_xr

if __name__ == "__main__":
    licking_ds = compute_average_licking_training_session(bins_size_s=0.05, data_set_mode='P0_first', delay='Fixed Delay', reward_center=True, save=False)