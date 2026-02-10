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

from core.extraction.running_speed import compute_average_wheel_speed_training_session

bins_size_s = 0.05

sliding_mean_size = 0.5

window = [0, 2.4]
metric = 'slope'
reward_center = False
fig = plt.figure(figsize=(12, 6), constrained_layout=True)
gs  = fig.add_gridspec(
    nrows=1, ncols=3,
)

fig_dict = {}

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
        
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=reward_center,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=bins_size_s,
                                                                shuffle_window=None,
                                                                shuffle_seed=1,
                                                                trial_subset=trial_subset,
                                                                )
        
        if not reward_center:
            wheel_ds = wheel_ds.sel(times=slice(0.1, 9.89))
            
            wheel_ds = wheel_ds.sel(times=slice(0, 9.89))
            lick_start = wheel_ds.sel(times=slice(8, 10))
            lick_start = lick_start.assign_coords(times = lick_start.times-10)
            lick_end = wheel_ds.sel(times=slice(0, 8))
            wheel_ds = xr.concat(
                [
                    lick_start,
                    lick_end,
                ],
                dim="times",
            )
        
        data_df = pd.concat([data_df, 
                                compute_metrics(wheel_ds, 
                                                slice(window[0], window[1]),
                                                # slice(0, 0.5),
                                                label_dict={'label': label}, 
                                                bootstrap_data=False)])

        wheel_mean = wheel_ds.mean(dim='individue')
        wheel_sem = wheel_ds.reduce(sem, dim='individue')
        
        # if sliding_mean_size > 0 and sliding_mean_size is not None:
        #     wheel_mean = sliding_mean(wheel_mean, int(sliding_mean_size/bins_size_s))[:-1]
        #     wheel_sem = sliding_mean(wheel_sem, int(sliding_mean_size/bins_size_s))[:-1]
        
        ax_line.plot(wheel_ds.times, wheel_mean, label=label, color=color, linewidth=2)
        ax_line.fill_between(wheel_ds.times,
                        wheel_mean-wheel_sem,
                        wheel_mean+wheel_sem, 
                        color=color,
                        alpha=0.2)
        
        
        # for mouse, mouse_xr in wheel_ds.groupby('individue'):
        #     if mouse not in fig_dict.keys():
        #         fig, ax = plt.subplots()
        #         fig_dict[mouse] = ax
        
        #     else:
        #         ax = fig_dict[mouse]
        #     wheel_mean = sliding_mean(mouse_xr, int(sliding_mean_size/bins_size_s))[:-1]
        #     ax.plot(mouse_xr.times, wheel_mean, label=label, color=color, linewidth=2)
        #     # ax_line.fill_between(mouse_xr.times,
        #     #                 wheel_mean-wheel_sem,
        #     #                 wheel_mean+wheel_sem, 
        #     #                 color=color,
        #     #                 alpha=0.2)
            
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
    
    color_line_boxplot(ax_boxplot, palette_dict)
    

    add_stats_on_boxplot(data_df,
                         ax_boxplot,
                        'label',
                        metric, 
                        individu_label='individue',  
                        stats_func='t_test', 
                        paired=True,
                        stats_disp_style='simple',
                        significant_only=False,
                        modify_title=True)

# PlottingToolboxGUI(layer=1, nb_fig_layer=10, nb_of_row=2)
