# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 12:28:43 2024

@author: Pierre.LE-CABEC
"""

from core.structure.fake_file_maker import make_fake_data
from core.extraction.licking import compute_average_licking_training_session
from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.extraction.ephy_data_extraction import compute_ephy_data
from core.extraction.extracte_spiking_rate import compute_spiking_rate

make_fake_data()


# licking_ds = compute_average_licking_training_session(data_set_mode='P0_first', 
#                                                         delay='Random Delay', 
#                                                         reward_center=False,
#                                                         pre_reward_duration=900,
#                                                         fake=True,
#                                                         save=False,
#                                                         bins_size_s=0.05
#                                                         )

# licking_ds.mean(dim='individue').plot(label='mean')
# licking_ds.sel(individue='1').plot(label='1')
# licking_ds.sel(individue='2').plot(label='2')


# wheel_ds = compute_average_wheel_speed_training_session(data_set_mode='P0_first', 
#                                                         delay='Random Delay', 
#                                                         reward_center=True,
#                                                         pre_reward_duration=400,
#                                                         fake=True,
#                                                         save=False)

# wheel_ds.mean(dim='individue').plot(label='mean')
# wheel_ds.sel(individue='1').plot(label='1')
# wheel_ds.sel(individue='2').plot(label='2')

# oscillation_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
#                                               delay='Random Delay', 
#                                               band='Delta', 
#                                               data_type='oscillation_amplitude', 
#                                               reward_center=False, 
#                                               pre_reward_duration='all',
#                                               fake=True,
#                                               save=False)

# oscillation_amplitude_ds.mean(dim='individue').plot(label='mean')
# oscillation_amplitude_ds.sel(individue='1').plot(label='1')
# oscillation_amplitude_ds.sel(individue='2').plot(label='2')

# kuramoto_ds = compute_ephy_data(data_set_mode='P0_first', 
#                                               delay='Fixed Delay', 
#                                               band='Delta', 
#                                               data_type='kuramoto', 
#                                               reward_center=True, 
#                                               pre_reward_duration=500,
#                                               fake=True,
#                                               save=False)

# kuramoto_ds.mean(dim='individue').plot(label='mean')
# kuramoto_ds.sel(individue='1').plot(label='1')
# kuramoto_ds.sel(individue='2').plot(label='2')

# spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
#                                 convolved_spike=False, 
#                                 zscore=False, 
#                                 pre_reward_duration="all", 
#                                 reward_center=False, 
#                                 delay='Fixed Delay',
#                                 fake=True,
#                                 save=False,
#                                 )

# mask = spike_ds.mouse == '1'
# spike_ds[mask].mean(dim='individue').plot(label='mean')

