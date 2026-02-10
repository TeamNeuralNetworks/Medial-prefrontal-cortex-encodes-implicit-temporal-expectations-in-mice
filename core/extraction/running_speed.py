# -*- coding: utf-8 -*-
"""
Created on Tue Aug  6 15:55:07 2024

@author: Pierre.LE-CABEC
"""
import os
import pandas as pd 
import numpy as np
from scipy.interpolate import interp1d
import xarray as xr


from core.structure.data_path_iterator import data_path_iterator, check_if_already_saved
from core.structure.get_pre_reward_duration import add_pre_reward_duration_to_df

def interpolate_first_speed(wheel_speed_df):
    first_trial_muser_mask = wheel_speed_df['trial_number'].duplicated(keep='first')
    false_indices = first_trial_muser_mask[first_trial_muser_mask == False].index
    
    for indx in false_indices:
        if indx == 0 or indx == wheel_speed_df.index.max():
            continue
        if (not indx-1 in wheel_speed_df.index) or (wheel_speed_df.loc[indx, 'trial_number']-wheel_speed_df.loc[indx-1, 'trial_number']) > 1 or (wheel_speed_df.loc[indx+1, 'trial_number']-wheel_speed_df.loc[indx, 'trial_number']) > 0:
            wheel_speed_df.drop(index=indx, inplace=True) #if previous is more than 1 trial away we do not interpolate and delete the data same if the next on is not in the trial (also if the previous one has been deleted because of that)
            continue
        
        y_interp = interp1d([wheel_speed_df.loc[indx-1, 'trial_time'], (wheel_speed_df.loc[indx+1, 'trial_time']+10)],  #Interpolate the speed by using the previous speed and time and following speed and time (10 sec is haded because its a new trial)
                            [wheel_speed_df.loc[indx-1, 'instant_speed'], wheel_speed_df.loc[indx+1, 'instant_speed']]) #i did not used the difference of time between the last point because some trial are slightly longer that 10 sec by interpolated less of a mistake can be made
        wheel_speed_df.loc[indx, 'instant_speed'] = y_interp((wheel_speed_df.loc[indx, 'trial_time']+10))
    
    return wheel_speed_df
        
def compute_average_wheel_speed_training_session(data_set_mode, 
                                                 pre_reward_duration='all', 
                                                 bins_size_s=0.01, 
                                                 reward_center=False, 
                                                 save=True, 
                                                 shuffle_window=None, 
                                                 shuffle_seed=None,
                                                 trial_subset=None,
                                                 return_all_trial=False, 
                                                 **kwargs):
    
    print('\nWheel', data_set_mode, pre_reward_duration, f'{"reward_center" if reward_center else "trial_center"}')
    
    info_save_name_dict = {'data_type': 'wheel', 
                           'data_set_mode': data_set_mode, 
                           'pre_reward_duration': pre_reward_duration, 
                           'reward_center': reward_center, 
                           'bins_size_s': bins_size_s,
                           **kwargs}

    if trial_subset is not None:
        info_save_name_dict['trial_subset'] = trial_subset
    
    already_saved, saving_path = check_if_already_saved(**info_save_name_dict)
        
    if already_saved and save and not return_all_trial:
        print(f'Saved data found, loading from: {saving_path}')
        return xr.open_dataarray(saving_path)
    else:
        
        if reward_center:
            bins = np.arange(-2.4, 7+bins_size_s, bins_size_s)
        else:
            bins = np.arange(0, 10+bins_size_s, bins_size_s)
        
        final_wheel_speed_df = pd.DataFrame()
        
        iteration_function = data_path_iterator(data_set_mode, **kwargs)
        
        for iteration_path_dict in iteration_function:
            behaviour_folder_path, mouse, delay, protocol, additional_filter_function_list = iteration_path_dict['behaviour_folder_path'], iteration_path_dict['mouse'], iteration_path_dict['delay'], iteration_path_dict['protocol'], iteration_path_dict['additional_filter_function_list']

            print(mouse, delay, protocol)
            
            wheel_speed_files_path_list = [f for f in os.listdir(behaviour_folder_path) if f.endswith('.coder')]
            assert len(wheel_speed_files_path_list) == 1
            wheel_speed_file_path = f'{behaviour_folder_path}/{wheel_speed_files_path_list[0]}'
            wheel_speed_df = pd.read_csv(wheel_speed_file_path, sep="\t")
            wheel_speed_df = wheel_speed_df.rename(columns={wheel_speed_df.columns[0]: 'trial_number', 
                                                            wheel_speed_df.columns[1]: 'trial_time',
                                                            wheel_speed_df.columns[2]: 'wheel_position'}) #renaming columns to make readability easier
            
            wheel_speed_df['trial_time'] = wheel_speed_df['trial_time'].str.replace(',', '.').astype(float) #convert french float notation to python float notation
            wheel_speed_df = add_pre_reward_duration_to_df(behaviour_folder_path, wheel_speed_df)
            
            if additional_filter_function_list is not None:
                for additional_filter_function in additional_filter_function_list:
                    wheel_speed_df = additional_filter_function(wheel_speed_df)
            
            if pre_reward_duration != 'all':
                wheel_speed_df = wheel_speed_df[wheel_speed_df['pre_reward_duration'] == pre_reward_duration]
                
            wheel_speed_df = wheel_speed_df[wheel_speed_df['trial_time'] < 10].reset_index(drop=True) #some trial are slightly longer than 10 so those value are deleted
            wheel_speed_df['instant_speed'] = 3.875/wheel_speed_df['trial_time'].copy().diff() #compute the time diff between each wheel position and dividing by 3.875 (distance in cm between each coder position) to get the number of centimeter by sec 
            
            wheel_speed_df = interpolate_first_speed(wheel_speed_df) #this is done because the first time of each trial is not on the same timer than the previous trial
            
            wheel_speed_df = wheel_speed_df[wheel_speed_df['instant_speed'] <= 130]
            
            if reward_center:
                wheel_speed_df['trial_time'] = wheel_speed_df['trial_time'] - wheel_speed_df['reward_on']
            
            wheel_speed_df['time'] = pd.cut(wheel_speed_df['trial_time'], bins=bins, labels=bins[1:], right=False)
            
            wheel_speed_df['time'] = wheel_speed_df['time'].astype(float)
            wheel_speed_df['mouse'] = [mouse]*len(wheel_speed_df)
            wheel_speed_df['delay'] = [delay]*len(wheel_speed_df)
            wheel_speed_df['protocol'] = [protocol]*len(wheel_speed_df)
            
            final_wheel_speed_df = pd.concat([final_wheel_speed_df,
                                              wheel_speed_df
                                              ])
        
        if shuffle_window is not None:
            if isinstance(shuffle_window, bool) and shuffle_window:
                shuffle_window = (final_wheel_speed_df['time'].min(), final_wheel_speed_df['time'].max())
            
            mask_to_shuffle = (final_wheel_speed_df['time'] >= shuffle_window[0]) & (final_wheel_speed_df['time'] <= shuffle_window[1])

            indexes_to_shuffle = final_wheel_speed_df.index[mask_to_shuffle].tolist()
            # Extract the values at these indexes
            values_to_shuffle = final_wheel_speed_df.loc[indexes_to_shuffle, 'time'].values
            # Shuffle the values
            if shuffle_seed is not None:
                np.random.seed(shuffle_seed)
            np.random.shuffle(values_to_shuffle)
            # Replace the original values with the shuffled values
            final_wheel_speed_df.loc[indexes_to_shuffle, 'time'] = values_to_shuffle
        
        if trial_subset is not None:
            final_wheel_speed_df = final_wheel_speed_df[(final_wheel_speed_df['trial_number']>=trial_subset[0]) & (final_wheel_speed_df['trial_number']<=trial_subset[1])]
        
        if return_all_trial:
            
            final_wheel_speed_df = final_wheel_speed_df.groupby(['time', 'mouse', 'delay', 'protocol', 'trial_number', 'pre_reward_duration'])[
                'instant_speed'].mean()
            final_wheel_speed_df = final_wheel_speed_df.reset_index()
            
            xarray_list = []
            mouse_session_list = []
            for (mouse, delay, protocol), current_session_wheel_speed_df in final_wheel_speed_df.groupby(['mouse', 'delay', 'protocol']):
                final_mouse_wheel_speed_list = []
                times = None
                trial_number_list = []
                pre_reward_duration_list = []
                for (trial_nb, ), current_trial_session_dict in current_session_wheel_speed_df.groupby(['trial_number']):
                    
                    missing_bins = bins[~np.isin(bins, current_trial_session_dict['time'].tolist())]
                    row_to_add = {'time': missing_bins,
                                  'mouse': [mouse]*len(missing_bins),
                                  'delay': [delay]*len(missing_bins),
                                  'protocol': [protocol]*len(missing_bins),
                                  'instant_speed': [0]*len(missing_bins),
                                  'trial_number': [trial_nb]*len(missing_bins),
                                  'pre_reward_duration': [current_trial_session_dict['pre_reward_duration'].iloc[0]]*len(missing_bins),
                                  }
                    current_trial_session_dict = pd.concat([current_trial_session_dict, pd.DataFrame(row_to_add)])
                    current_trial_session_dict = current_trial_session_dict.sort_values(by='time')
                    
                    # additionanp.array(current_trial_session_dict['time'])[~np.isin(current_trial_session_dict['time'].tolist(), bins_label)]
                    

                    if times is not None:
                        assert times == current_trial_session_dict['time'].tolist()
                        
                    times = current_trial_session_dict['time'].tolist()
                    
                    trial_number_list.append(trial_nb)
                    final_mouse_wheel_speed_list.append(current_trial_session_dict['instant_speed'])
                    pre_reward_duration_list.append(current_trial_session_dict['pre_reward_duration'].iloc[0])
                                
                xarray_list.append(xr.DataArray(
                                            np.array(final_mouse_wheel_speed_list).T,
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
        
            final_wheel_speed_df = final_wheel_speed_df.groupby(['time', 'mouse', 'delay', 'protocol'])['instant_speed'].mean().reset_index()
            
            #convertion to DataArray so that all data have the same structure
            xarray_list = []
            mouse_session_list = []
            for mouse, delay, protocol in final_wheel_speed_df.groupby(['mouse', 'delay', 'protocol']).groups.keys():
                mask = (final_wheel_speed_df['mouse'] == mouse) & \
                       (final_wheel_speed_df['delay'] == delay) & \
                       (final_wheel_speed_df['protocol'] == protocol)
                
                current_session_wheel_speed_df = final_wheel_speed_df[mask]
                
                if len(current_session_wheel_speed_df) < len(bins): #some bin are empty (not even one lick on this specific bin for the all session)
                    missing_bins = bins[~np.isin(bins, current_session_wheel_speed_df['time'].tolist())]
                    row_to_add = {'time': missing_bins,
                                  'mouse': [mouse]*len(missing_bins),
                                  'delay': [delay]*len(missing_bins),
                                  'protocol': [protocol]*len(missing_bins),
                                  'instant_speed': [0]*len(missing_bins),
                                  }
                    current_session_wheel_speed_df = pd.concat([current_session_wheel_speed_df, pd.DataFrame(row_to_add)])
                    current_session_wheel_speed_df = current_session_wheel_speed_df.sort_values(by='time')
                
                xarray_list.append(xr.DataArray(
                                            current_session_wheel_speed_df['instant_speed'],
                                            dims=('times'),
                                            coords={'times': current_session_wheel_speed_df['time']},
                                            attrs={'pre_reward_duration':pre_reward_duration, 
                                                   'delay': delay,
                                                   'protocol': protocol,
                                                   'reward_center': 1 if reward_center else 0,  
                                                   'data_type': 'wheel',
                                                   'bins_size_s': bins_size_s,
                                                   **kwargs},
                                            name=f"{data_set_mode}")
                    )
                mouse_session_list.append(mouse)
                
            final_wheel_speed_xr = xr.concat(xarray_list, pd.Index(mouse_session_list, name="individue"))
            
            if save:
                os.makedirs(os.path.dirname(saving_path), exist_ok=True)
                final_wheel_speed_xr.to_netcdf(saving_path)
            
            return final_wheel_speed_xr
    
if __name__ == "__main__":
    wheel_ds = compute_average_wheel_speed_training_session(bins_size_s=0.05, data_set_mode='P0_first', delay='Fixed Delay', reward_center=True, save=False)