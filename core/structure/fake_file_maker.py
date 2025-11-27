# -*- coding: utf-8 -*-
"""
Created on Tue Nov  7 11:28:52 2023

@author: Pierre.LE-CABEC
"""
import random
from datetime import datetime
import pandas as pd
import numpy as np
import os

from core.structure.Expe_parameters import get_mouse_sex, protocol_order_dict, fake_mouse_parameters, base_ephy_sampling_rate, data_base_path

ot = 25
reward_duration = 100

def fake_param_file_generator(behaviour_path, delay, protocol):

    if protocol == 'P0':
        trial_nb = 60
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*trial_nb
    elif protocol == 'P13':
        trial_nb = 60
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*int(trial_nb/2)
        stim_protocol_list = stim_protocol_list + ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000    5,0000    3,0000\n']*int(trial_nb/2)
    elif protocol == 'P15':
        trial_nb = 60
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*int(trial_nb/2)
        stim_protocol_list = stim_protocol_list + ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000   22,0000    3,0000\n']*int(trial_nb/2)
    elif protocol == 'P16':
        trial_nb = 60
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*int(trial_nb/2)
        stim_protocol_list = stim_protocol_list + ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    3,0000  163,0000    3,0000  163,0000    3,0000  163,0000    3,0000  163,0000    3,0000  163,0000    3,0000  163,0000    3,0000\n']*int(trial_nb/2)
    elif protocol == 'P18':
        trial_nb = 60
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*int(trial_nb/2)
        stim_protocol_list = stim_protocol_list + ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000  157,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000  157,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000  157,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000  157,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000    7,0000    3,0000\n']*int(trial_nb/2)
    elif protocol in ['-1', '-2', '-3', '-4', '-5', '-6']:
        trial_nb = 90
        stim_protocol_list = ['Opto Stim -> Trigger: Delay from state begining State (delay from state beg.): In Action 2 Stim delivery delay (ms):     0,0001 Allow trigger in Action 1 (Theta): OFF  Allow trigger in A1 -> A2 (Theta): OFF  Allow trigger in Action 2 (Theta): ON  Allow trigger in A2 -> A3 (Theta): OFF  Allow trigger in Action 3 (Theta): OFF  Allow trigger in A3 -> A1 (Theta): OFF  Stimulating from file: ON Stimulation waveform:     0,0001    0,0001    0,0001    0,0001\n']*trial_nb
    
    if delay == 'Fixed Delay':
        pre_reward_duration_list = [500]*60
    else:
        
        pre_reward_duration_list = [400]*round(trial_nb/2)
        pre_reward_duration_list = pre_reward_duration_list + [900]*(trial_nb-round(trial_nb/2))
        random.shuffle(pre_reward_duration_list)

    param_text = [f'Load stim parameters from opto.stim file in: C:\DATA\optostim\{protocol}\ Loaded successfully: True\n',
                  f'Stop after # trials:   {trial_nb}\n']
    for trial_nb, pre_reward_duration, stim_protocol in zip(range(1, trial_nb+1), pre_reward_duration_list, stim_protocol_list):
        param_text.append(f'Trial #:\t{trial_nb}\n')
        param_text.append('Sequence:  A1 LEDs ON Triangle LEDs ON duration:   500,0 Sound OFF Sound duration:  1000,0 Frequency:  1000,0 Volume:   100,0 Reward OFF Valve ON duration:   125,0 Delay between valve OFF and vacuum:   500,0 Vacuum duration:  1000,0 State duration:   500,0\n')
        param_text.append('A1 to A2 transition duration:  1000,0\n')
        param_text.append('Sequence:  A2 LEDs ON Square LEDs ON duration:   500,0 Sound OFF Sound duration:   500,0 Frequency:  1000,0 Volume:    40,0 Reward OFF Valve ON duration:   125,0 Delay between valve OFF and vacuum:   500,0 Vacuum duration:  1000,0 State duration:   500,0\n')
        param_text.append(f'A2 to A3 transition duration:   {pre_reward_duration},0\n')
        param_text.append(f'Sequence:  A3 LEDs OFF Square LEDs ON duration:  1000,0 Sound OFF Sound duration:  1000,0 Frequency:  1000,0 Volume:   100,0 Reward ON Valve ON duration:    {ot},0 Delay between valve OFF and vacuum:   {reward_duration},0 Vacuum duration:   700,0 State duration:  1500,0\n')
        param_text.append('A3 to A1 transition duration:  6000,0\n')
        param_text.append(stim_protocol)
        
    with open(f'{behaviour_path}.param', 'w') as param_file:
        param_file.writelines(param_text)
    
    # this is done because there is a shift of one trial in the param file because of a bug on the setup
    pre_reward_duration_list.append(pre_reward_duration_list[0])
    del pre_reward_duration_list[0] 

    with open(f'{behaviour_path}.pre_reward_duration_list', 'w') as param_file:
        param_file.writelines([f'{pre_reward_duration}\n' for pre_reward_duration in pre_reward_duration_list])

def fake_lick_file_generator(behaviour_path, mouse):
    pre_reward_duration_list = np.loadtxt(f'{behaviour_path}.pre_reward_duration_list')

    lick_file_txt = []

    for trial, pre_reward_duration in enumerate(pre_reward_duration_list):
        
        trial += 1
        reward_on = 2 + (pre_reward_duration+ot)/1000

        sampling_rate_pre = 1/fake_mouse_parameters[mouse]['lick_rate_pre']
        jitter_pre = round(np.random.uniform(0, sampling_rate_pre), 3)
        lick_rate_pre = np.arange(jitter_pre, reward_on, sampling_rate_pre)

        sampling_rate_post = 1/fake_mouse_parameters[mouse]['lick_rate_post']
        jitter_post = round(np.random.uniform(0, sampling_rate_post),3)
        lick_rate_post = np.arange(reward_on+jitter_post, 10, sampling_rate_post)
        
        lick_rate = np.concatenate([lick_rate_pre, lick_rate_post])
        
        current_lick_formated_list = []
        for lick_time in lick_rate:
            current_time = str(round(lick_time, 3)).replace(".", ",")
            while len(current_time) != 6:
                current_time = f'{current_time}0'
                
            current_lick_formated_list.append(f'   {trial}	  {current_time}\n')
        lick_file_txt = lick_file_txt + current_lick_formated_list
        
    with open(f'{behaviour_path}.lick', 'w') as lick_file:
        lick_file.writelines(lick_file_txt)

def fake_wheel_file_generator(behaviour_path, mouse, save=True):
    pre_reward_duration_list = np.loadtxt(f'{behaviour_path}.pre_reward_duration_list')

    initial_position = random.randint(0, 15)
    wheel_file_txt = [f'0	Initial position	 {initial_position}\n']
    for trial, pre_reward_duration in enumerate(pre_reward_duration_list):
        trial += 1
        reward_on = 2 + (pre_reward_duration+ot)/1000    
        
        
        sampling_rate_pre = 1/(fake_mouse_parameters[mouse]['wheel_speed_pre']/3.875)
        jitter_pre = round(np.random.uniform(0, sampling_rate_pre), 3)
        wheel_speed_pre = np.arange(jitter_pre, reward_on, sampling_rate_pre)
        
        sampling_rate_post = 1/(fake_mouse_parameters[mouse]['wheel_speed_post']/3.875)
        jitter_post = round(np.random.uniform(0, sampling_rate_post),3)
        wheel_speed_post = np.arange(reward_on+jitter_post, 10, sampling_rate_post)
        
        wheel_speed = np.concatenate([wheel_speed_pre, wheel_speed_post])

        current_wheel_formated_list = []
        for wheel_time in wheel_speed:
            initial_position += 1
            if initial_position > 15:
                initial_position = 0
            if initial_position < 10:
                initial_position_str = f' {initial_position}'
            else:
                initial_position_str = str(initial_position)
                
            current_time = str(round(wheel_time, 3)).replace(".", ",")
            while len(current_time) != 6:
                current_time = f'{current_time}0'
                
            current_wheel_formated_list.append(f'   {trial}	  {current_time}\t{initial_position_str}\n')
        wheel_file_txt = wheel_file_txt + current_wheel_formated_list
        
    with open(f'{behaviour_path}.coder', 'w') as wheel_file:
        wheel_file.writelines(wheel_file_txt)
    
def fake_lfp_file_generataor(behaviour_path, ephy_base_path, mouse, formatted_date, protocol, protocol_order, condition, delay_formated):
    
    year = int(formatted_date.split('_')[0])
    mounth = int(formatted_date.split('_')[1])
    day = int(formatted_date.split('_')[2])
    hour = int(formatted_date.split('_')[3])
    minute = int(formatted_date.split('_')[4])
    sec = int(formatted_date.split('_')[5])
    
    
    if protocol in ['P13', 'P15', 'P16', 'P18'] and condition == 'Stim':
        band = 'Theta'
        first_trial_nb = 31
        last_trial_nb = 60
    elif protocol in ['P13', 'P15', 'P16', 'P18'] and condition == 'No Stim':
        if protocol_order == 2:
            band = 'Delta'
        else: 
            band = 'Beta'
        first_trial_nb = 1
        last_trial_nb = 30
    elif protocol in ['-1', '-2', '-3', '-4']:
        band = 'Gamma'
        first_trial_nb = 1
        last_trial_nb = 90
    else:
        band = 'Delta'
        first_trial_nb = 1
        last_trial_nb = 60
    
    pre_reward_duration_list = np.loadtxt(f'{behaviour_path}.pre_reward_duration_list')
        
    ephy_trial = 0
    ephy_sigs_list = []
    for behaviour_trial, pre_reward_duration in enumerate(pre_reward_duration_list):
        behaviour_trial += 1
        if (behaviour_trial < first_trial_nb) or (behaviour_trial > last_trial_nb):
            continue
        else:
            ephy_trial += 1
            reward_on = 2 + (pre_reward_duration+ot)/1000            
            ephy_sigs = np.zeros(base_ephy_sampling_rate*9*16)
            frequency = fake_mouse_parameters[mouse][band]['freq']
            
            jitter_pre = np.pi * np.random.uniform(0, 2)
            base_amplitude_pre = fake_mouse_parameters[mouse][band]['base_ampl_pre']
            t_pre = np.linspace(0, reward_on, int(base_ephy_sampling_rate * reward_on), endpoint=False)
            sine_wave_pre = base_amplitude_pre * np.sin(2 * np.pi * frequency * t_pre + jitter_pre)

            base_amplitude_post = fake_mouse_parameters[mouse][band]['base_ampl_post']
            t_post = np.linspace(reward_on, 9, int(base_ephy_sampling_rate * (9-reward_on)), endpoint=False)
            sine_wave_post = base_amplitude_post * np.sin(2 * np.pi * frequency * t_post)
            
            sine_wave = np.concatenate([sine_wave_pre, sine_wave_post])
            sine_wave = np.repeat(sine_wave, 16)
            ephy_sigs = ephy_sigs + sine_wave
            ephy_sigs_list.append(ephy_sigs)
                
            ephy_path = f'{ephy_base_path}/{year}-{mounth}-{day}T{hour}-{minute}-{sec}McsRecording_1600um_{mouse}_{delay_formated}_{protocol}'
            np.save(f'{ephy_path}.npy', ephy_sigs)
            os.rename(f'{ephy_path}.npy', f'{ephy_path}.rbf')
            if (sec + 10) >= 60:
                sec = sec + 10 - 60
                if (minute + 1) >= 60:
                    minute = minute + 1 - 60
                    hour += 1
                else:
                    minute += 1
            else:
                sec += 10

def fake_spike_file_generataor(mouse, protocol, protocol_order, delay, condition, behaviour_path, ephy_base_path, concatenated_time_dict):

    if protocol in ['P13', 'P15', 'P16', 'P18'] and condition == 'Stim':
        rate_add = +5
        first_trial_nb = 31
        last_trial_nb = 60
    elif protocol in ['P13', 'P15', 'P16', 'P18'] and condition == 'No Stim':
        rate_add = -5
        first_trial_nb = 1
        last_trial_nb = 30
    elif protocol in ['-1', '-2', '-3', '-4']:
        first_trial_nb = 1
        last_trial_nb = 90
    else:
        first_trial_nb = 1
        last_trial_nb = 60
    
    for fake_unit in fake_mouse_parameters[mouse]['units'].keys():
        current_spike_file = fr'{ephy_base_path}\Unit_{fake_unit}_(org_id_{fake_unit})_{mouse}.xlsx'
        if os.path.exists(current_spike_file):
            current_spike_df = pd.read_excel(current_spike_file)
        else:
            current_spike_df = pd.DataFrame()
            
        if fake_unit not in concatenated_time_dict.keys():
            concatenated_time_dict[fake_unit] = 0
            
        pre_reward_duration_list = np.loadtxt(f'{behaviour_path}.pre_reward_duration_list')

        ephy_trial = 0
        for behaviour_trial, pre_reward_duration in enumerate(pre_reward_duration_list):
            behaviour_trial += 1
            if (behaviour_trial < first_trial_nb) or (behaviour_trial > last_trial_nb):
                continue
            else:
                ephy_trial += 1
                reward_on = 2 + (pre_reward_duration+ot)/1000  
            
            sampling_rate_pre = 1/fake_mouse_parameters[mouse]['units'][fake_unit]['rate_pre']
            jitter_pre = round(np.random.uniform(0, sampling_rate_pre), 3)
            firing_rate_pre = np.arange(jitter_pre, reward_on, sampling_rate_pre)
 
            
            sampling_rate_post = 1/fake_mouse_parameters[mouse]['units'][fake_unit]['rate_post']
            jitter_post = round(np.random.uniform(0, sampling_rate_post),3)
            firing_rate_post = np.arange(reward_on+jitter_post, 9, sampling_rate_post)
            
            firing_rate = np.concatenate([firing_rate_pre, firing_rate_post])
                
            for current_firing in firing_rate:
                current_spike_df = pd.concat((current_spike_df, pd.DataFrame({
                                                                            'protocol': [protocol],
                                                                            'protocol_order': [protocol_order],
                                                                            'condition': [condition],
                                                                            'trial_number': [ephy_trial],
                                                                            'time': [current_firing],
                                                                            'concatenated_time': [current_firing + concatenated_time_dict[fake_unit]],
                                                                            'mouse': mouse,
                                                                            'delay': delay, 
                                                                            'unit_id': fake_unit,
                                                                            })))
                
            concatenated_time_dict[fake_unit] += 9
            
        current_spike_df.to_excel(current_spike_file, index=False)
    
    return concatenated_time_dict

def make_fake_data():
    
    for mouse in protocol_order_dict['fake'].keys():
        print(mouse)
            
        gender = get_mouse_sex(mouse)
        for delay in protocol_order_dict['fake'][mouse].keys():
            print(delay)
            concatenated_time_dict = {}
            
            for protocol_dict in protocol_order_dict['fake'][mouse][delay]:
                protocol_order, protocol = protocol_dict['protocol_order'], protocol_dict['protocol']
                if delay == 'Training':
                    protocol_order = int(protocol)
                print(protocol)
                
                now = datetime.now()
                formatted_date = now.strftime("%Y_%m_%d_%H_%M_%S")
                behaviour_base_path = f'{data_base_path}\Behaviour\Group fake\{mouse} (CM16-Buz - {gender})\{delay}\{protocol}'
                behaviour_path = f'{behaviour_base_path}\{mouse}_{formatted_date}'
                os.makedirs(behaviour_base_path, exist_ok=True)
                fake_param_file_generator(behaviour_path, delay, protocol)
                
                # behaviour_path = f'{behaviour_base_path}/{os.listdir(behaviour_base_path)[0].split(".")[0]}'
                
                fake_lick_file_generator(behaviour_path, mouse)
                fake_wheel_file_generator(behaviour_path, mouse)
                for condition in protocol_dict['condition_list']:
                    ephy_base_path = f'{data_base_path}\Ephy\Group fake\{mouse} (CM16-Buz - {gender})\{delay}\{protocol}\{condition}'
                    
                    os.makedirs(ephy_base_path, exist_ok=True)
                        
                    if delay == 'Fixed Delay':
                        delay_formated = 'EF'
                    elif delay == 'Random Delay':
                        delay_formated = 'ER'
                    elif delay == 'Training':
                        delay_formated = f'T{abs(int(protocol))}-1'
                    
                    fake_lfp_file_generataor(behaviour_path, ephy_base_path, mouse, formatted_date, protocol, protocol_order, condition, delay_formated)
                    fake_spike_file_generataor(mouse, protocol, protocol_order, delay, condition, behaviour_path, ephy_base_path, concatenated_time_dict)