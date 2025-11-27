# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 10:50:41 2025

@author: Pierre.LE-CABEC
"""

import numpy as np
import matplotlib.pyplot as plt
from rastermap import Rastermap
import pandas as pd

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot
from core.structure.Expe_parameters import unit_summary_path
from core.plotting.plotting_toolbox import PlottingToolboxGUI


unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
pre_reward_duration = 'all'
for pre_reward_duration in ['all', 400, 900]:
    delay = 'Fixed Delay'  if pre_reward_duration == 'all' else 'Random Delay'
    spike_ds = compute_spiking_rate(data_set_mode='stim', 
                                    convolved_spike=True, 
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))

    spike_ds = spike_ds.sel(individue=spike_ds.mean(dim='times') > 0.5)
    
    # fit rastermap
    model = Rastermap().fit(spike_ds.data)
    y = model.embedding # neurons x 1
    isort = model.isort
    
    # visualize binning over neurons
    X_embedding = model.X_embedding
    
    # plot
    fig = plt.figure(figsize=(12,5))
    fig.suptitle(pre_reward_duration)
    ax = fig.add_subplot(111)
    extent=[spike_ds.times[0], spike_ds.times[-1], 0, len(spike_ds.individue)]
    ax.imshow(X_embedding, vmin=0, vmax=1.5, cmap="gray_r", aspect="auto", extent=extent)
    add_band_to_plot(ax, 
                     reward_centered=False, 
                     pre_reward_duration=pre_reward_duration, 
                     delay=delay, 
                     plot_cues=True, 
                     plot_stim=True)

move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=9, nb_of_row=2, change_lim_window=True)
