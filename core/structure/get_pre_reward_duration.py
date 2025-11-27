# -*- coding: utf-8 -*-
"""
Created on Thu Aug  8 10:34:36 2024

@author: Pierre.LE-CABEC
"""
import os
import pandas as pd
import numpy as np

def get_pre_reward_duration(behaviour_folder_path, verbose=True):
    param_files_path_list = [f for f in os.listdir(behaviour_folder_path) if f.endswith('.param')]
    assert len(param_files_path_list) == 1
    param_file_path = f'{behaviour_folder_path}/{param_files_path_list[0]}'
    
    with open(param_file_path, 'r') as param_file:
        pre_reward_duration_list = []
        trial_number_list = []
        reward_on_list = []
        reward_off_list = []
        for line in param_file:
                if 'Trial #:' in line:
                    trial_number_list.append(int(line.split('Trial #:')[1].strip(' ').split(',')[0]))
                elif 'A2 to A3 transition duration:' in line:        
                    pre_reward_duration_list.append(int(line.split('A2 to A3 transition duration:')[1].strip(' ').split(',')[0]))
                elif 'Sequence:  A3' in line:
                    ot = int(line.split('Valve ON duration:')[1].strip(' ').split(',')[0])
                    reward_duration = int(line.split('valve OFF and vacuum:')[1].strip(' ').split(',')[0])
                    assert len(trial_number_list) == len(reward_on_list)+1
                    reward_on_list.append(2 + (pre_reward_duration_list[-1] + ot)/1000)
                    assert len(reward_on_list) == len(reward_off_list)+1
                    reward_off_list.append(reward_on_list[-1]+(reward_duration/1000))
                else:
                    continue
        
    if 400 in pre_reward_duration_list or 900 in pre_reward_duration_list: #it is random delay and there is a shift between trial number and pre_reward_duration
        
        for metadata_list in [pre_reward_duration_list, reward_on_list, reward_off_list]:
            del metadata_list[0]
            metadata_list.append(np.nan)
    
    if pre_reward_duration_list[0] == 0 and 500 in pre_reward_duration_list: #sometime the first trial is empty in the param file...
        if verbose:
            print('First trial is empty in param file, assumming pre-reward duration of 500ms')
        pre_reward_duration_list[0] = 500
        reward_on_list[0] += 0.5
        reward_off_list[0] += 0.5
    
    return pd.DataFrame({'trial_number': trial_number_list, 
                         'pre_reward_duration': pre_reward_duration_list,
                         'reward_on': reward_on_list,
                         'reward_off': reward_off_list})

def add_pre_reward_duration_to_df(behaviour_folder_path, df, verbose=True):
   
    pre_reward_get_pre_reward_duration_df = get_pre_reward_duration(behaviour_folder_path, verbose=verbose)
    
    
    for metadata_name in ['pre_reward_duration', 'reward_on', 'reward_off']:
        df[metadata_name] = np.nan
        
        for metadata in pre_reward_get_pre_reward_duration_df[metadata_name].unique():
            current_metadata_trial = pre_reward_get_pre_reward_duration_df[pre_reward_get_pre_reward_duration_df[metadata_name] == metadata]['trial_number']
            metadata_mask = df['trial_number'].isin(current_metadata_trial)
            df.loc[metadata_mask, metadata_name] = metadata
        
    return df


def get_ephy_files_path_metadata_df(behaviour_folder_path, ephy_folder_path, additional_filter_function_list, verbose=True):
    pre_reward_get_pre_reward_duration_df = get_pre_reward_duration(behaviour_folder_path, verbose=verbose)
    
    if additional_filter_function_list is not None:
        for additional_filter_function in additional_filter_function_list:
            pre_reward_get_pre_reward_duration_df = additional_filter_function(pre_reward_get_pre_reward_duration_df)

    ephy_files_path_list = [f for f in os.listdir(ephy_folder_path) if f.endswith('.rbf')]
    ephy_files_path_list.sort()
    ephy_files_path_list = [fr'{ephy_folder_path}\{f}' for f in ephy_files_path_list]
    ephy_files_path_list = ephy_files_path_list[:len(pre_reward_get_pre_reward_duration_df)]#this is usfull for triaining because we use only the first 90 trial of trianing
    if len(ephy_files_path_list) < len(pre_reward_get_pre_reward_duration_df):
        pre_reward_get_pre_reward_duration_df = pre_reward_get_pre_reward_duration_df[pre_reward_get_pre_reward_duration_df['trial_number'] <= len(ephy_files_path_list)]
        
    pre_reward_get_pre_reward_duration_df['ephy_file_path'] = ephy_files_path_list
            
    return pre_reward_get_pre_reward_duration_df