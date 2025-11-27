# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 15:51:53 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from scipy.stats import sem
import pandas as pd
import seaborn as sns
import xarray as xr
import numpy as np

from core.extraction.ephy_data_extraction import compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, PlottingToolboxGUI
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

reward_center = False


band_list = [
            'Gamma',
            'Beta',
            'Theta',
            'Delta', 
            ]

for _, condition_lol in enumerate([
                                        # [
                                        # ('Random Delay', 400, 'pre_stim', 'Blue', 'No Stim 400', None), 
                                        # ('Random Delay', 400, 'stim', 'brown', 'Stim 400', None), 
                                        # # ('Random Delay', 400, 'post_stim', 'black', 'Post stim 400', None), 
                                        # ],
                                        
                                        # [
                                        # ('Random Delay', 900, 'pre_stim', 'green', 'no Stim 900', None), 
                                        # ('Random Delay', 900, 'stim', 'red', 'Stim 900', None), 
                                        # # ('Random Delay', 900, 'post_stim', 'black', 'Post stim 900', None), 
                                        # ],
                                                                
                                        # [
                                        # ('Fixed Delay', 500, 'pre_stim', 'orange', 'Fixed', None),
                                        # ('Fixed Delay', 500, 'stim', 'purple', 'Fixed Stim', None),
                                        # # ('Fixed Delay', 500, 'post_stim', 'black', 'Fixed post Stim', None),
                                        # ]
                                        
                                        [
                                        ('Random Delay', 'all', 'P0_first', 'green', 'Random delay', None), 
                                        # ('Random Delay', 400, 'P0_first', 'Blue', 'Random 400', None), 
                                        # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None), 
                                        ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None),
                                        ]
                                    ]):
    

    for (delay, pre_reward_duration, data_set_mode, color, label, trial_subset) in condition_lol:
        fig, axes = plt.subplots(len(band_list), 1, figsize=(12, 8))
        fig.suptitle(label)
        for ax_indx, band in enumerate(band_list):
                
            oscillation_amplitude_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                            delay=delay, 
                                            band=band, 
                                            data_type='oscillation_amplitude', 
                                            reward_center=reward_center, 
                                            pre_reward_duration=pre_reward_duration,
                                            save=False,
                                            return_all_frequency=True,
                                            trial_subset=trial_subset)
            
            oscillation_amplitude_ds = oscillation_amplitude_ds*1000
    
            oscillation_amplitude_mean = oscillation_amplitude_ds.mean(dim='individue')
            
            im = axes[ax_indx].imshow(
                oscillation_amplitude_mean.T,
                origin="lower",
                aspect="auto",
                extent=[
                    oscillation_amplitude_mean.times.min(),
                    oscillation_amplitude_mean.times.max(),
                    oscillation_amplitude_mean.frequency.min(),
                    oscillation_amplitude_mean.frequency.max(),
                ],
            )
            fig.colorbar(im, ax=axes[ax_indx], label="power")
            axes[ax_indx].set_xlabel("time")
            axes[ax_indx].set_ylabel("frequency (Hz)")
            add_band_to_plot(axes[ax_indx], 
                             reward_center, 
                             pre_reward_duration=pre_reward_duration,
                             delay=delay, 
                             plot_cues=True, 
                             plot_stim=True if data_set_mode == 'stim' else False, 
                             alpha=0.1, 
                             reward_style='span')
            
        
      
