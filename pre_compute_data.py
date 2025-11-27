# -*- coding: utf-8 -*-
"""
Created on Wed Aug  7 10:54:14 2024

@author: Pierre.LE-CABEC
"""
from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.extraction.licking import compute_average_licking_training_session
from core.extraction.ephy_data_extraction import compute_ephy_data
from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.extraction.spike_specific.save_spike_time_as_excel import save_spike_time, delete_excel_spike

from core.structure.data_path_iterator import get_all_data_set_mode
from core.structure.Expe_parameters import band_param

# ########################################################################
# ############################## Spike ###################################
save_spike_time()
delete_excel_spike()

all_dataset_mode = get_all_data_set_mode()
for delay in ['Random Delay', 'Fixed Delay']:
    for data_set_mode in all_dataset_mode:
        if data_set_mode == 'training':
            continue
        for pre_reward_duration in ['all', 400, 900]:
            if delay =='Fixed Delay' and pre_reward_duration != 'all':
                continue        
            for reward_center in [True, False]:
                for convolved_spike in [True, False]:
                    for zscore in [True, False]:
                        _ = compute_spiking_rate(data_set_mode=data_set_mode, 
                                                bins_size_s=0.01, 
                                                convolved_spike=convolved_spike, 
                                                zscore=zscore, 
                                                pre_reward_duration=pre_reward_duration, 
                                                reward_center=reward_center, 
                                                delay=delay)
# ########################################################################

# ########################################################################
# ############################# Kuramoto #################################
# all_dataset_mode = get_all_data_set_mode()
# for data_set_mode in all_dataset_mode:
#     for band in band_param.keys():
#         for delay in ['Random Delay', 'Fixed Delay', '-4', '-3', '-2', '-1']:
#             for pre_reward_duration in ['all', 400, 900]:
#                 if delay =='Fixed Delay' and pre_reward_duration != 'all':
#                     continue        
           
#                 if data_set_mode == 'training' and delay in ['Random Delay', 'Fixed Delay']:
#                     continue
                
#                 if data_set_mode != 'training' and delay in ['-4', '-3', '-2', '-1']:
#                     continue
                
#                 for reward_center in [True, False]:
#                     _ = compute_ephy_data(data_set_mode=data_set_mode, 
#                                                     delay=delay, 
#                                                     band=band, 
#                                                     data_type='kuramoto', 
#                                                     reward_center=reward_center, 
#                                                     pre_reward_duration=pre_reward_duration)
# ########################################################################

# ########################################################################
# ####################### Oscillation amplitude ###########################
# all_dataset_mode = get_all_data_set_mode()
# for data_set_mode in all_dataset_mode:
#     for band in band_param.keys():
#         for delay in ['Random Delay', 'Fixed Delay', '-4', '-3', '-2', '-1']:
#             for pre_reward_duration in ['all', 400, 900]:
#                 if delay =='Fixed Delay' and pre_reward_duration != 'all':
#                     continue        
           
#                 if data_set_mode == 'training' and delay in ['Random Delay', 'Fixed Delay']:
#                     continue
                
#                 if data_set_mode != 'training' and delay in ['-4', '-3', '-2', '-1']:
#                     continue
                
#                 for reward_center in [True, False]:
                    
#                     _ = compute_ephy_data(data_set_mode=data_set_mode, 
#                                                                   delay=delay,
#                                                                   band=band, 
#                                                                   data_type='oscillation_amplitude', 
#                                                                   reward_center=reward_center, 
#                                                                   pre_reward_duration=pre_reward_duration)
                        
########################################################################

########################################################################
########################### Raw signal #################################
# all_dataset_mode = get_all_data_set_mode()
# for data_set_mode in all_dataset_mode:
#     for band in ['raw', 'LFP']:
#         for delay in ['Random Delay', 'Fixed Delay', '-4', '-3', '-2', '-1']:
#             for pre_reward_duration in ['all', 400, 900]:
#                 if delay =='Fixed Delay' and pre_reward_duration != 'all':
#                     continue        
           
#                 if data_set_mode == 'training' and delay in ['Random Delay', 'Fixed Delay']:
#                     continue
                
#                 if data_set_mode != 'training' and delay in ['-4', '-3', '-2', '-1']:
#                     continue
                
#                 for reward_center in [True, False]:
#                     _ = compute_ephy_data(data_set_mode=data_set_mode, 
#                                                                   delay=delay, 
#                                                                   band=band,
#                                                                   data_type='raw_sig', 
#                                                                   reward_center=reward_center,
#                                                                   pre_reward_duration=pre_reward_duration)
##########################################################################

# #########################################################################
# ############################### LICK ####################################
# all_dataset_mode = get_all_data_set_mode()
# for data_set_mode in all_dataset_mode:
#     for delay in ['Random Delay', 'Fixed Delay', '-1']:
#         for pre_reward_duration in ['all', 400, 900]:
#             if delay =='Fixed Delay' and pre_reward_duration != 'all':
#                 continue        
       
#             if data_set_mode == 'training' and delay in ['Random Delay', 'Fixed Delay']:
#                 continue
            
#             if data_set_mode != 'training' and delay in ['-4', '-3', '-2', '-1']:
#                 continue
            
#             for reward_center in [True, False]:
#                 _ = compute_average_licking_training_session(bins_size_s=0.01, 
#                                                                       data_set_mode=data_set_mode, 
#                                                                       delay=delay, 
#                                                                       reward_center=reward_center,
#                                                                       pre_reward_duration=pre_reward_duration)
                    
# #########################################################################

# #########################################################################
# ############################### Wheel ###################################
# all_dataset_mode = get_all_data_set_mode()
# for data_set_mode in all_dataset_mode:
#     for delay in ['Random Delay', 'Fixed Delay', '-4', '-3', '-2', '-1']:
#         for pre_reward_duration in ['all', 400, 900]:
#             if delay =='Fixed Delay' and pre_reward_duration != 'all':
#                 continue        
       
#             if data_set_mode == 'training' and delay in ['Random Delay', 'Fixed Delay']:
#                 continue
            
#             if data_set_mode != 'training' and delay in ['-4', '-3', '-2', '-1']:
#                 continue
            
#             for reward_center in [True, False]:
#                 _ = compute_average_wheel_speed_training_session(bins_size_s=0.01, 
#                                                                         data_set_mode=data_set_mode, 
#                                                                         delay=delay, 
#                                                                         reward_center=reward_center, 
#                                                                         pre_reward_duration=pre_reward_duration)
                    
# #########################################################################
