# -*- coding: utf-8 -*-
"""
Created on Thu Aug  8 10:18:11 2024

@author: Pierre.LE-CABEC
"""
import os

from core.structure.Expe_parameters import protocol_order_dict, get_mouse_sex, data_base_path, save_base_path

def check_if_already_saved(data_type, **kwargs):
    names_items_for_saving_list = []
    for key, value in kwargs.items():
        if isinstance(value, (list, tuple)):
            value = ",".join(str(value))
        names_items_for_saving_list.append(f'{key}-{value}')
    
    names_items_for_saving_list.sort()
    saving_path = f'{save_base_path}/{data_type}/{"_".join(names_items_for_saving_list)}.nc'
    
    if os.path.exists(saving_path):
        already_saved = True
    else:
        already_saved = False
    
    return already_saved, saving_path

def get_all_data_set_mode():
    return ['P0_first', '30_first', 'pre_stim', 'stim', 'post_stim', 'training']

def data_path_iterator(data_set_mode, **kwargs):
    
    def iterate_through_training(delay, fake=False):
        
        additional_filter_function_list = [lambda x: x[x['trial_number'] <= 90]] #we do not use the all session as it wouldn't be comparable with test session that are only 90 trial long (for baseline)
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                gender = get_mouse_sex(mouse)
                
                
                iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\Training\{delay}',
                                       'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\Training\{delay}\No Stim',
                                       'mouse': mouse,
                                       'protocol': 'Training',
                                       'delay': delay,
                                       'additional_filter_function_list': additional_filter_function_list,
                                       **kwargs}
                
                yield iteration_path_dict

    def iterate_through_fixed_P0_first(delay, fake=False):
        
        def add_60_to_trial_number(df):
            df['trial_number'] = df['trial_number']+60
            return df
        
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                
                gender = get_mouse_sex(mouse)
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol_order'] > 2 or protocol_dict['protocol_order'] == 0:
                        continue
                    else:
                        if protocol_dict['protocol_order'] == 2:
                            additional_filter_function_list = [
                                                                lambda x: x[x['trial_number'] <= 30], #this is done to get only the first 30 trial of first control the 30 next have stimulation ON
                                                                ]
                            if group != '14':
                                additional_filter_function_list.append(lambda x: add_60_to_trial_number(x))
                        else:
                            additional_filter_function_list = None
                        
                        iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}',
                                               'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}\No Stim',
                                               'mouse': mouse,
                                               'protocol': 'P0_first',
                                               'delay': delay,
                                                'additional_filter_function_list': additional_filter_function_list,
                                               **kwargs}
                        
                        yield iteration_path_dict
                        
    def iterate_through_30_first(delay, fake=False):
        
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                
                gender = get_mouse_sex(mouse)
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol_order'] > 2 or protocol_dict['protocol_order'] == 0:
                        continue
                    elif protocol_dict['protocol_order'] == 2 and group != '14':
                        continue
                    else:
                        additional_filter_function_list = [
                                                            lambda x: x[x['trial_number'] <= 30], #this is done to get only the first 30 trial of first control the 30 next have stimulation ON
                                                            ]
                        
                        iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}',
                                               'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}\No Stim',
                                               'mouse': mouse,
                                               'protocol': 'P0_first',
                                               'delay': delay,
                                                'additional_filter_function_list': additional_filter_function_list,
                                               **kwargs}
                        
                        yield iteration_path_dict
        
    def iterate_through_pre_stim(delay, fake=False):
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                gender = get_mouse_sex(mouse)
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol_order'] == 2:
                        
                        additional_filter_function_list = [lambda x: x[x['trial_number'] <= 30]] #this is done to get only the first 30 trial of first control the 30 next have stimulation ON
                        
                        iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}',
                                               'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}\No Stim',
                                               'mouse': mouse,
                                               'protocol': 'pre_stim',
                                               'delay': delay,
                                               'additional_filter_function_list': additional_filter_function_list,
                                               **kwargs}
                        
                        yield iteration_path_dict

    def iterate_through_stim(delay, fake=False):
        def substract_30_to_trial_number(df):
            df['trial_number'] = df['trial_number']-30
            return df
        
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                gender = get_mouse_sex(mouse)
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol'] == 'P13':
                        additional_filter_function_list = [lambda x: x[x['trial_number'] > 30], #this is done to get only the last 30 trial of P13 wich are trial with stim ON
                                                           lambda x: substract_30_to_trial_number(x) #this is done so stim trial goes from 1 to 30 and not 31 to 60
                                                           ] 
                        
                        iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}',
                                               'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}\Stim',
                                               'mouse': mouse,
                                               'protocol': 'stim',
                                               'delay': delay,
                                               'additional_filter_function_list': additional_filter_function_list,
                                               **kwargs}
                        
                        yield iteration_path_dict

    def iterate_through_post_stim(delay, fake=False):
        for group in protocol_order_dict.keys():
            if fake and group != 'fake':
                continue
            elif not fake and group == 'fake':
                continue
            for mouse in protocol_order_dict[group].keys():
                gender = get_mouse_sex(mouse)
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol'] == 'P13':
                        following_protocol_order = protocol_dict['protocol_order']+1
                        break
                    
                for protocol_dict in protocol_order_dict[group][mouse][delay]:
                    if protocol_dict['protocol_order'] == following_protocol_order:
                        additional_filter_function_list = [lambda x: x[x['trial_number'] <= 30]] #this is done to get only the first 30 trial of first control the 30 next have stimulation ON
                        
                        iteration_path_dict = {'behaviour_folder_path': fr'{data_base_path}\Behaviour\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}',
                                               'ephy_folder_path': fr'{data_base_path}\Ephy\Group {group}\{mouse} (CM16-Buz - {gender})\{delay}\{protocol_dict["protocol"]}\No Stim',
                                               'mouse': mouse,
                                               'protocol': 'post_stim',
                                               'delay': delay,
                                               'additional_filter_function_list': additional_filter_function_list,
                                               **kwargs}
                        
                        yield iteration_path_dict
    
    if data_set_mode == 'training':
        return iterate_through_training(**kwargs)
    elif data_set_mode == 'P0_first':
        return iterate_through_fixed_P0_first(**kwargs)    
    elif data_set_mode == '30_first':
        return iterate_through_30_first(**kwargs)
    elif data_set_mode == 'pre_stim':
        return iterate_through_pre_stim(**kwargs)
    elif data_set_mode == 'stim':
        return iterate_through_stim(**kwargs)
    elif data_set_mode == 'post_stim':
        return iterate_through_post_stim(**kwargs)
    else:
        raise ValueError(f'Unrecognize data_set_mode: {data_set_mode}')
        
    