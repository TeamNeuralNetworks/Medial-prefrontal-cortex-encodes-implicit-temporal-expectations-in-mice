# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 15:51:53 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from scipy.stats import sem
import pandas as pd
import seaborn as sns
import numpy as np
import xarray as xr

from core.extraction.ephy_data_extraction import compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, PlottingToolboxGUI
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

from core.extraction.licking import compute_average_licking_training_session

sliding_mean_size = 0

window = [-2, 2.4]
metric = 'slope'
reward_center = False
fig = plt.figure(figsize=(12, 6), constrained_layout=True)
gs  = fig.add_gridspec(
    nrows=1, ncols=3,
)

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
                                        # ('Random Delay', 400, 'P0_first', 'blue', 'Random 400', None), 
                                        # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None), 
                                        # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None),
                                        ]
                                        
                                        ]):

    data_df = pd.DataFrame()
    palette_dict = {}
    ax_line = fig.add_subplot(gs[:2])
    ax_boxplot = fig.add_subplot(gs[2])
    delay_list = []
    pre_reward_duration_list = []
    for (delay, pre_reward_duration, data_set_mode, color, label, trial_subset) in condition_lol:
        delay_list.append(delay)
        pre_reward_duration_list.append(pre_reward_duration)
        palette_dict[label] = color
            
        lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=reward_center,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                trial_subset=trial_subset,
                                                                )
        
        lick_ds = lick_ds.sel(times=slice(0, 9.89))
        lick_start = lick_ds.sel(times=slice(8, 10))
        lick_start = lick_start.assign_coords(times = lick_start.times-10)
        lick_end = lick_ds.sel(times=slice(0, 8))
        lick_ds = xr.concat(
            [
                lick_start,
                lick_end,
            ],
            dim="times",
        )
     
        
        if reward_center:
            reward_time = 0
        else:
            if pre_reward_duration != 'all':
                reward_time = 2 + (pre_reward_duration/1000)
            else:
                reward_time = None

        if reward_time is not None:
            mask = (lick_ds.times < reward_time-0.05) | (lick_ds.times > reward_time + 0.16)
            lick_ds = lick_ds.where(mask, np.nan)
            lick_ds = lick_ds.interpolate_na(dim="times", method="linear")
        
        
        if reward_center:
            reward_time = 0
        else:
            if pre_reward_duration == 'all':
                reward_time = 2.4
            else:
                reward_time = 2+(pre_reward_duration/1000)
            # lick_ds = lick_ds.sel(times=slice(0.2, 8.8))

        data_df = pd.concat([data_df, 
                                compute_metrics(lick_ds, 
                                                slice(window[0], window[1]),
                                                # slice(0, 0.5),
                                                label_dict={'label': label}, 
                                                bootstrap_data=False)])

        lick_mean = lick_ds.median(dim='individue')
        lick_sem = lick_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            lick_mean = sliding_mean(lick_mean, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:-1]
            lick_sem = sliding_mean(lick_sem, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:-1]
        
        ax_line.plot(lick_ds.times, lick_mean, label=label, color=color, linewidth=2)
        ax_line.fill_between(lick_ds.times,
                        lick_mean-lick_sem,
                        lick_mean+lick_sem, 
                        color=color,
                        alpha=0.2)
        
    add_band_to_plot(ax_line, 
                     reward_center, 
                     pre_reward_duration='all' if len(set(pre_reward_duration_list)) > 1 else pre_reward_duration_list[0],
                     delay='all' if len(set(delay_list)) > 1 else delay_list[0], 
                     plot_cues=True, 
                     plot_stim=False,
                     alpha=0.2, 
                     reward_style='line')
    
    ax_line.legend()
    # ax_line.set_ylim(0.07, 0.55)

    sns.boxplot(data=data_df,
                x='label', 
                y=metric,
                # hue='label', 
                ax=ax_boxplot, 
                palette=palette_dict,
                )
    ax_boxplot.axhline(0, linestyle='--')
    
    color_line_boxplot(ax_boxplot, palette_dict)

    add_stats_on_boxplot(data_df,
                         ax_boxplot,
                        'label',
                        metric, 
                        individu_label='individue',  
                        stats_func='t_test', 
                        paired=True,
                        stats_disp_style='full',
                        significant_only=False,
                        modify_title=True)

