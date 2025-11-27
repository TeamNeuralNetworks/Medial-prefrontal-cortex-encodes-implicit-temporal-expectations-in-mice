# -*- coding: utf-8 -*-
"""
Created on Wed Sep  4 10:19:20 2024

@author: Pierre.LE-CABEC
"""

# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 16:43:29 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import seaborn as sns
from scipy.stats import sem
import numpy as np

from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.extraction.licking import compute_average_licking_training_session
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, add_mean_median_boxplot

save_path = 'D:\PaperFede\Figures\Fig2.pdf'

sliding_mean_size = 0.2 #s
pre_reward_duration = 'all'
bootstrap_data = True
display_mean_median = True

if bootstrap_data:
    paired = False
    stats = False
    stats_func = 'effect_size'
else:
    paired = True
    stats = True
    stats_func = 't_test'

fig = plt.figure(figsize=(20, 13))
fig.suptitle('Fig 2.', fontweight='bold')
gs = GridSpec(3, 2, figure=fig)
for indx, (metric, title, reward_centered, window) in enumerate([('slope', 'Ai', False, (0, 2.4)), ('max', 'Bi', True, (0, 0.5))]):

    if reward_centered:
        addition_title = ' (center to the reward)'
    else:
        addition_title = ''
        
    ax = fig.add_subplot(gs[indx, 0])
    ax.set_title(f'{title}.', loc='left', fontweight='bold')
    ax.set_ylabel('Running speed (cm/s)')
    ax.set_xlabel('Time (s)')
    
    metric_df = pd.DataFrame()
    
    pallet_dict = {}
    
    for data_set_mode, delay, color, label, shuffle_window in [
                                                              ('training', '-4', 'black', 'Training day -4', None), 
                                                              ('training', '-3', 'blue', 'Training day -3', None), 
                                                              ('training', '-2', 'yellow', 'Training day -2', None), 
                                                              ('training', '-1', 'red', 'Training day -1', None), 
                                                              ('P0_first', 'Random Delay', 'green', 'First control of random delay', None),
                                                              ('P0_first', 'Fixed Delay', 'orange', 'First control of Fixed delay', None),
                                                               # ('P0_first', 'Random Delay', 'grey', 'First control of random delay Shuffle', window)
                                                             ]:
        
        pallet_dict[label] = color
        
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=reward_centered,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=shuffle_window,
                                                                shuffle_seed=1,)
        
        print(label, len(wheel_ds.individue))
        
        # wheel_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
        #                                                         delay=delay, 
        #                                                         reward_center=reward_centered,
        #                                                         pre_reward_duration=pre_reward_duration,
        #                                                         bins_size_s=0.05,
        #                                                         # shuffle_window=shuffle_window,
        #                                                         # shuffle_seed=1,
                                                                # )
        if reward_centered:
            mask = (wheel_ds.times < 0) | (wheel_ds.times > 0 + 0.16)
            wheel_ds = wheel_ds.where(mask, np.nan)
            wheel_ds = wheel_ds.interpolate_na(dim="times", method="linear")
            
        
        if reward_centered:
            wheel_ds = wheel_ds.sel(times=slice(-2.3, 10))
        else:
            wheel_ds = wheel_ds.sel(times=slice(0.05, 10))
            
        metric_df = pd.concat([metric_df, compute_metrics(wheel_ds, 
                                                          slice(window[0], window[1]), 
                                                          label_dict={'label': label}, 
                                                          bootstrap_data=bootstrap_data)])
        
        median_running_array = wheel_ds.median(dim='individue')
        sem_running_array = wheel_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
            sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
        
        if indx != 0:
            label = None
        ax.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=1)
        
        ax.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)
    
    add_band_to_plot(ax, reward_centered=reward_centered, pre_reward_duration=pre_reward_duration, delay='training')
    ax.legend(loc='lower right', ncol=1)
    ax = fig.add_subplot(gs[indx, 1])
    sns.boxplot(data=metric_df, x='label', y=metric, hue='label', ax=ax, palette=pallet_dict)
    color_line_boxplot(ax, pallet_dict)
    ax.axhline(0, color='k', linestyle='--')
    
    if display_mean_median:
        add_mean_median_boxplot(ax, metric_df, 'label', metric, pallet_dict, text_color='white', display_line=False, display_median=False)
    
    if stats:
        add_stats_on_boxplot(metric_df,
                                 ax, 
                                 'label',
                                 metric, 
                                 individu_label='individue',  
                                 stats_func=stats_func, 
                                 paired=paired,
                                 stats_disp_style='simple',
                                 significant_only=True)
    
    ax.set_title(f'{title}i.', loc='left', fontweight='bold')
    if metric == 'slope':
        unit = '(cm/s/s)'
    if 'Time' in metric:
        unit = '(s)'
    else:
        unit = '(cm/s)'
        
    ax.set_ylabel(f'{metric} {unit}')
    
metric = 'ratio: mean'
window = [(0.15, 1), (6.15, 7)]


ax = fig.add_subplot(gs[2, 0])
ax.set_title('Ci.', loc='left', fontweight='bold')
ax.set_ylabel('Licking rate (lick/s)')
ax.set_xlabel('Time (s)')

metric_df = pd.DataFrame()

palette_dict = {}

for data_set_mode, delay, pre_reward_duration, color, label in [
                                                                ('P0_first', 'Random Delay', 400, 'green', 'First control of random delay (400)'),
                                                                ('P0_first', 'Random Delay', 900, 'blue', 'First control of random delay (900)'),
                                                                ]:
    
    lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                        delay=delay, 
                                                        reward_center=True,
                                                        pre_reward_duration=pre_reward_duration,
                                                        bins_size_s=0.05,
                                                        )
    
    # if not reward_centered:
    #     lick_ds = lick_ds.sel(times=slice(0.12, 9.88))
    if 'ratio' in metric:
        metric_df = pd.concat([metric_df, compute_ratio_metrics(lick_ds, window, label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    else:
        metric_df = pd.concat([metric_df, compute_metrics(lick_ds, slice(window[0], window[1]), label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    
    lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                        delay=delay, 
                                                        reward_center=False,
                                                        pre_reward_duration=pre_reward_duration,
                                                        bins_size_s=0.05,
                                                        )
    
    median_licking_rate_array = lick_ds.mean(dim='individue')
    sem_licking_rate_array = lick_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_licking_rate_array = sliding_mean(median_licking_rate_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:len(median_licking_rate_array)]
        sem_licking_rate_array = sliding_mean(sem_licking_rate_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:len(sem_licking_rate_array)]
    
    ax.plot(lick_ds.times, median_licking_rate_array, label=label, color=color, linewidth=1)
    
    ax.fill_between(lick_ds.times, median_licking_rate_array-sem_licking_rate_array, median_licking_rate_array+sem_licking_rate_array, color=color, alpha=0.2, linewidth=0)
    
    palette_dict[label] = color

add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay=delay)
ax.legend(loc='upper right', ncol=1)
ax = fig.add_subplot(gs[2, 1])
sns.boxplot(data=metric_df, x='label', y=metric, hue='label', ax=ax, palette=palette_dict)
color_line_boxplot(ax, palette_dict)
ax.axhline(0, color='k', linestyle='--')

if display_mean_median:
    add_mean_median_boxplot(ax, metric_df, 'label', metric, palette_dict=palette_dict, text_color='white', display_line=False, display_mean=True, display_median=False)

if stats:
    add_stats_on_boxplot(metric_df,
                             ax, 
                             'label',
                             metric, 
                             individu_label='individue',  
                             stats_func=stats_func, 
                             paired=paired,
                             stats_disp_style='simple',
                             significant_only=True)

ax.set_title('Cii.', loc='left', fontweight='bold')
if metric == 'slope':
    unit = '(lick/s/s)'
if 'Time' in metric:
    unit = '(s)'
else:
    unit = '(lick/s)'
    
ax.set_ylabel(f'{metric} {unit}')
    
fig.tight_layout()

if save_path is not None:
    fig.savefig(save_path)




