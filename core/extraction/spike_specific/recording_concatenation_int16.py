# -*- coding: utf-8 -*-
"""
Created on Tue Mar 21 10:03:36 2023

@author: _LMT
"""
import os
import probeinterface as pi
import spikeinterface.extractors as se
import spikeinterface as si  # import core only
import spikeinterface.preprocessing as spre

import pandas as pd
import pickle
import numpy as np

from core.structure.Expe_parameters import protocol_order_dict, get_mouse_sex

def concatenate_ephy_data(base_path):
   
    for group in protocol_order_dict.keys():
        if group == 'fake':
            continue
        for mouse_id in protocol_order_dict[group].keys():
            if mouse_id  == '6402': #ephy quality too bad for spike sortings
                continue
            print(mouse_id)
            gender = get_mouse_sex(mouse_id)
            for delay in protocol_order_dict[group][mouse_id].keys():
                print(delay)
                saving_path = fr'{base_path}\processed_data\concaneted_recording\{mouse_id}_{delay.replace(" ", "_")}'
                list_recording = []
                trial_time_index_df = pd.DataFrame()
                for session_dict in protocol_order_dict[group][mouse_id][delay]:
                    protocol = session_dict['protocol']
                    if protocol == 'NB': #spike sorting as not been done on NB
                        continue
                    protocol_order = session_dict['protocol_order']
                    
                    for condition in session_dict['condition_list']:

                        print(protocol_order, protocol, condition)
                        
                        current_ephy_folder_path = (fr'{base_path}\raw_data\Ephy\Group {group}\{mouse_id} (CM16-Buz - {gender})\{delay}\{protocol}\{condition}')
                        ###########################################
                        # raw recording extraction and processing #
                        trial_nb = 0
                        file_list = [f'{current_ephy_folder_path}\{file}' for file in os.listdir(f'{current_ephy_folder_path}') if file.split('.')[-1] == 'rbf']
                        file_list.sort()
                        for file in file_list:
                            print(os.path.basename(file))
                            trial_nb += 1
                            if 'Empty' in file: #TODO implemant a way to track back what part of the concatenated recording correspond to what trial (especialy because of Empty file)
                                print('Empty recording')
                                continue
                            else:   
                                   
                                    sigs = np.fromfile(file, dtype=float).reshape(-1, 16)
                                    if np.max(sigs)*1e6 < np.iinfo(np.int16).max and np.min(sigs)*1e6 > np.iinfo(np.int16).min: #if i exeed int16 dynamic range after converting to µV i raise a error
                                             
                                        #convert to µV
                                        scaled_data = sigs*1e6
                                        # Scale and convert to int16
                                        int16_data = np.round(scaled_data).astype(np.int16)
                                        
                                        list_recording.append(se.NumpyRecording(traces_list=int16_data,
                                                                            channel_ids=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 
                                                                            sampling_frequency=20000))
                                        trial_time_index_df = pd.concat((trial_time_index_df, pd.DataFrame({'protocol': [protocol]* len(int16_data),
                                                                                                            'protocol_order': protocol_order,
                                                                                                            'condition': [condition]* len(int16_data),
                                                                                                            'trial_nb': [trial_nb]* len(int16_data),
                                                                                                            'time': np.arange(0, 9, 1/20000),})))
                                    else:
                                        raise ValueError("Data can't be cast to int16")
                                                
            multirecording = si.concatenate_recordings(list_recording)
            
            trial_time_index_df = trial_time_index_df.reset_index()
            del trial_time_index_df['index']
            trial_time_index_df['concatenated_time'] = multirecording.get_times()
            
            os.makedirs(saving_path, exist_ok=True)
            with open(f'{saving_path}\concatenated_recording_trial_time_index_df.pickle', 'wb') as file:
                pickle.dump(trial_time_index_df, file, protocol=pickle.HIGHEST_PROTOCOL)
            del list_recording
            
            probe = pi.io.read_probeinterface(r'{base_path}\processed_data\spike\probes_map\CM16_Buz_Sparse.json')
            probe = probe.probes[0]
            multirecording = multirecording.set_probe(probe)
            multirecording = spre.bandpass_filter(multirecording, freq_min=300, freq_max=6000)
            multirecording = spre.common_reference(multirecording, reference='global', operator='median')
            multirecording.annotate(is_filtered=True)
            multirecording.save(folder=f'{saving_path}\concatenated_recording_int16')
            del multirecording

if __name__ == "__main__":
    base_path = r'D:\PaperFede'
    concatenate_ephy_data(base_path)