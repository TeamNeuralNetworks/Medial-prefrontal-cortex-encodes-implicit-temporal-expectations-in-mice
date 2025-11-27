# -*- coding: utf-8 -*-
"""
Created on Wed Aug 14 14:51:31 2024

@author: Pierre.LE-CABEC
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Mar 23 11:42:19 2023

@author: _LMT
"""
# import spikeinterface.comparison as sc
import spikeinterface.sorters as ss
import spikeinterface as si  # import core only
from spikeinterface.postprocessing import compute_template_metrics
import pandas as pd
import numpy as np
import os

from core.structure.Expe_parameters import get_mouse_group, get_mouse_sex, base_ephy_sampling_rate
from core.extraction.spike_specific.plot_unit_summary import plot_summary_for_unit

def delete_excel_spike(base_path=r'D:\PaperFede\raw_data\Ephy'):
    
    for groupe in [name for name in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, name))]:
        group_path = f'{base_path}/{groupe}'
        for mouse in [name for name in os.listdir(group_path) if os.path.isdir(os.path.join(group_path, name))]:
            mouse_path = f'{group_path}/{mouse}'
            for delay in [name for name in os.listdir(mouse_path) if os.path.isdir(os.path.join(mouse_path, name))]:
                delay_path = f'{mouse_path}/{delay}'
                for protocol in [name for name in os.listdir(delay_path) if os.path.isdir(os.path.join(delay_path, name))]:
                    protocol_path = f'{delay_path}/{protocol}'
                    for condition in [name for name in os.listdir(protocol_path) if os.path.isdir(os.path.join(protocol_path, name))]:
                        condition_path = f'{protocol_path}/{condition}'
                        for unit_excel_name in [file for file in os.listdir(condition_path) if file.endswith(('.xlsx'))]:
                            unit_excel_path = f'{condition_path}/{unit_excel_name}'
                            os.remove(unit_excel_path)

def compute_template_metriccompute_template_metric(we, sorter, orgininal_id):
        
    current_template_metrics_df = compute_template_metrics(we)
    current_template_metrics_df = current_template_metrics_df.loc[orgininal_id]
    
    peak_to_valley = current_template_metrics_df['peak_to_valley'] #s
    peak_trough_ratio = current_template_metrics_df['peak_trough_ratio']
    half_width = current_template_metrics_df['half_width']
    repolarization_slope = current_template_metrics_df['repolarization_slope']
    recovery_slope = current_template_metrics_df['recovery_slope']
    
    return peak_to_valley, peak_trough_ratio, half_width, repolarization_slope, recovery_slope

def save_spike_time():
    base_path = r'D:\PaperFede/processed_data'
    save_path = r'D:\PaperFede/raw_data/Ephy'
    
    spike_folder_list = [
                        ('6401', 'Random_Delay'),
                        ('6409', 'Random_Delay'),
                        ('173', 'Random_Delay'),
                        ('174', 'Random_Delay'),
                        ('6924', 'Random_Delay'),
                        ('6928', 'Random_Delay'),
                        ('6456', 'Random_Delay'),
                        ('6457', 'Random_Delay'),
                        
                        ('6401', 'Fixed_Delay'),
                        ('6409', 'Fixed_Delay'),
                        ('173', 'Fixed_Delay'),
                        ('174', 'Fixed_Delay'),
                        ('6924', 'Fixed_Delay'),
                        ('6456', 'Fixed_Delay'),
                        ('6457', 'Fixed_Delay'),
                        ]
    
    all_unit_summary_df = pd.DataFrame()
    
    custom_unit_id = 0
    for mouse, delay in spike_folder_list:

        print(mouse, delay)
        
        spike_path = f'{base_path}/spike/{mouse}_{delay}\kilosort2_5'
        sorter_path = f'{spike_path}/sorter_manualy_curated'
        we_path = f'{spike_path}/we_manualy_curated'
        
        general_recording_path =f'{base_path}\concaneted_recording\{mouse}_{delay}'
        time_converter_path = f'{general_recording_path}/concatenated_recording_trial_time_index_df.pickle'
        
        recording_path =f'{general_recording_path}/concatenated_recording_int16'
        metadata_path = f'{base_path}/metadata/{mouse}_{delay}.xlsx'
        
        sorter = ss.NpzSortingExtractor.load_from_folder(sorter_path)
        we = si.WaveformExtractor.load_from_folder(we_path, sorting=sorter, with_recording=False)
        template = we.get_all_templates(mode="average")
        trial_time_index_df = pd.read_pickle(time_converter_path)
        
        if len(sorter.get_unit_ids()):#At least one unit
    
            for unit_indx, unit in enumerate(sorter.get_unit_ids()):
                    
                #Spike time extraction
                custom_unit_id += 1
                
                current_unit_template = template[unit_indx, :, :]
                higher_channel = np.argmax(abs(current_unit_template).max(axis=0))
                
                concatenated_spike_times = sorter.get_unit_spike_train(unit)
                real_spike_time = trial_time_index_df[trial_time_index_df.index.isin(concatenated_spike_times)]
                
                assert (np.array(round(real_spike_time['concatenated_time']*base_ephy_sampling_rate), dtype=int) == concatenated_spike_times).all()
                
                if len(concatenated_spike_times) != len(real_spike_time):
                    u, c = np.unique(concatenated_spike_times, return_counts=True)
                    dup = u[c > 1]
                    if (len(concatenated_spike_times) - len(dup)) == len(real_spike_time):
                        print(f'{len(dup)} duplicate found in unit {custom_unit_id} (orig_id {unit}), the duplicates has been remove from the spiketrain')
                    else:
                        print(f'concatenated_spike_times ({len(concatenated_spike_times)}) is not equal to real_spike_time ({len(real_spike_time)})\nand is not explain by duplicate spike ({len(dup)})')
                        # raise ValueError(f'concatenated_spike_times ({len(concatenated_spike_times)}) is not equal to real_spike_time ({len(real_spike_time)})\nand is not explain by duplicate spike ({len(dup)})')
                
                real_spike_time = real_spike_time.rename(columns={'trial_nb': 'trial_number'})
                spike_name = f'Unit_{custom_unit_id}_(org_id_{unit})_{mouse}'
                
                #####################
                #Template extraction
                unit_template_df_list = pd.DataFrame(current_unit_template)
                template_excel_path = fr"{base_path}\spike\Template\{spike_name}.xlsx"
                os.makedirs(os.path.dirname(template_excel_path), exist_ok=True)
                with pd.ExcelWriter(template_excel_path) as writer:
                    unit_template_df_list.to_excel(writer, index=False)
                #####################
                
                plot_summary_for_unit(unit, we, 'kilosort2_5', delay, mouse, ylim=None, unit_for_plot_name=custom_unit_id, save_path=rf'{base_path}\spike')
                
                
                peak_to_valley, peak_trough_ratio, half_width, repolarization_slope, recovery_slope = compute_template_metriccompute_template_metric(we, sorter, unit)
                
                for protocol, condition in real_spike_time.groupby(['protocol', 'condition']).groups.keys():
                    current_unit_spike_time_summary_df_list = real_spike_time[(real_spike_time['protocol'] == protocol) & \
                                                                              (real_spike_time['condition'] == condition)]
                    
                    
                    current_spike_time_excel_path = fr"{save_path}\Group {get_mouse_group(mouse)}\{mouse} (CM16-Buz - {get_mouse_sex(mouse)})\{delay.replace('_', ' ')}\{protocol}\{condition}\{spike_name}.xlsx"
                    
                    
                    all_unit_summary_df = pd.concat((all_unit_summary_df,
                                                      pd.DataFrame({'unit_id': [custom_unit_id],
                                                                    'orgininal_id': [unit],
                                                                    'delay': [delay],
                                                                    'protocol': [protocol],
                                                                    'condition': [condition],
                                                                    'mouse': [mouse],
                                                                    'we_path': [we_path],
                                                                    'sorter_path': [sorter_path],
                                                                    'time_converter_path': [time_converter_path],
                                                                    'recording_path': [recording_path],
                                                                    'metadata_path': [metadata_path],
                                                                    'spike_time_path': [current_spike_time_excel_path],
                                                                    'template_path': [template_excel_path],
                                                                    'higher_channel': [higher_channel],
                                                                    'peak_to_valley': [peak_to_valley],
                                                                    'peak_trough_ratio': [peak_trough_ratio],
                                                                    'half_width': [half_width],
                                                                    'repolarization_slope': [repolarization_slope],
                                                                    'recovery_slope': [recovery_slope],
                                                                    })
                                                      ))
                    
                    
                    current_unit_spike_time_summary_df_list['mouse'] = [mouse]*len(current_unit_spike_time_summary_df_list)
                    current_unit_spike_time_summary_df_list['delay'] = [delay]*len(current_unit_spike_time_summary_df_list)
                    current_unit_spike_time_summary_df_list['unit_id'] = [custom_unit_id]*len(current_unit_spike_time_summary_df_list)
    
                    os.makedirs(os.path.dirname(current_spike_time_excel_path), exist_ok=True)
                    with pd.ExcelWriter(current_spike_time_excel_path) as writer:
                        current_unit_spike_time_summary_df_list.to_excel(writer, index=True)
    
    with pd.ExcelWriter(fr'{base_path}/spike/All_units_summary.xlsx') as writer:
        all_unit_summary_df.to_excel(writer, index=False)