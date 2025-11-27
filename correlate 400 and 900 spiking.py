# -*- coding: utf-8 -*-
"""
Created on Thu Oct 24 14:29:34 2024

@author: Pierre.LE-CABEC
"""

import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import pandas as pd
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import PlottingToolboxGUI



def crosscorr(x, y, lag=0):
    return np.corrcoef(x[:-lag] if lag > 0 else x, y[lag:] if lag > 0 else y)[0,1]

bins_size_s = 0.01
max_lag = 0.15
spike_ds_400 = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=False, 
                                    pre_reward_duration=400, 
                                    reward_center=False, 
                                    delay='Random Delay',
                                    )

spike_ds_900 = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True, 
                                    zscore=False, 
                                    pre_reward_duration=900, 
                                    reward_center=False, 
                                    delay='Random Delay',
                                    )


correlation_dict = {'unit': [], 'coef': []}
for neuron, neuron_xr_400 in spike_ds_400.groupby('individue'):
    if neuron not in spike_ds_900.individue:
        continue
    neuron_xr_900 = spike_ds_900.sel(individue=neuron)
    
    croped_neuron_xr_400 = neuron_xr_400.sel(times=slice(0.2, 2.2))
    croped_neuron_xr_900 = neuron_xr_900.sel(times=slice(0.2, 2.2))
    if croped_neuron_xr_400.mean() < 0.25 or croped_neuron_xr_900.mean() < 0.5:
        continue
    
    best_corr = 0
    for lag in np.arange(-max_lag, max_lag, bins_size_s):
        lag = round(lag/bins_size_s)
        corr = crosscorr(croped_neuron_xr_400.data.flatten(),croped_neuron_xr_900.data.flatten(), lag)
        if corr > best_corr:
            best_corr = corr
    
    correlation_dict['unit'].append(neuron)
    correlation_dict['coef'].append(best_corr)
    
    if best_corr > 0.50:
        plt.figure()
        plt.title(f'{neuron}, {round(best_corr, 2)}')
        plt.plot(croped_neuron_xr_400.times, croped_neuron_xr_400.data.flatten(), label=400)
        plt.plot(croped_neuron_xr_900.times, croped_neuron_xr_900.data.flatten(), label=900)
        plt.legend()

correlation_df = pd.DataFrame(correlation_dict)
plt.figure()
plt.hist(correlation_df['coef'], bins=30)

move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=40, nb_of_row=4, change_lim_window=True)
