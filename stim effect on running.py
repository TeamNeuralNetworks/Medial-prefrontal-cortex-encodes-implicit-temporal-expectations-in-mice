# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 16:43:29 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import seaborn as sns
from scipy.stats import sem, zscore
from kneed import KneeLocator

from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.extraction.licking import compute_average_licking_training_session
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, add_mean_median_boxplot

save_path = 'D:\PaperFede\Figures\Fig2.pdf'

sliding_mean_size = 0.4 #s
pre_reward_duration = 'all'
bootstrap_data = False
display_mean_median = True
data_type = 'lick'

if bootstrap_data:
    paired = False
    stats = False
    stats_func = 'effect_size'
else:
    paired = True
    stats = True
    stats_func = 't_test'
    
fig = plt.figure(figsize=(20, 13))
if data_type == 'lick':
    fig.suptitle('Fig 2. Effect of stim on the licking rate', fontweight='bold')
elif data_type == 'running_speed':
    fig.suptitle('Fig 2. Effect of stim on the running speed', fontweight='bold')
gs = GridSpec(2, 2, figure=fig)


ax = fig.add_subplot(gs[0, 0])
if data_type == 'lick':
    ylim = (0, 12)
    ax.set_ylabel('Licking rate (lick/s)')
    ax.set_title('Effect of the stim on the licking rate in 400ms pre reward trials', fontweight='bold')
elif data_type == 'running_speed':
    ylim = (14, 38)
    ax.set_ylabel('Running speed (cm/s)')
    ax.set_title('Effect of the stim on the running speed in 400ms pre reward trials', fontweight='bold')
    
ax.set_xlabel('Time (s)')
metric = 'min'
metric_df = pd.DataFrame()
mouse_list = None

# mouse_list = ['6928', '6402', '174', '6456', '6924']
# fig.suptitle('no anticipation: 6928, 6402, 174, 6456, 6924')

# mouse_list = ['6401', '6457', '6409', '173']
# fig.suptitle('Anticipation: 6401, 6457, 6409, 173')



pallet_dict = {}

for data_set_mode, delay, pre_reward_duration, color, label, shuffle_window in [

                                                              ('pre_stim', 'Random Delay', 400, 'blue', '400 no stim', None),
                                                              ('stim', 'Random Delay', 400, 'red', '400 stim', None),
                                                              ('post_stim', 'Random Delay', 400, 'black', '400 poststim', None),
                                                              
                                                              # ('pre_stim', 'Random Delay', 900, 'green', '900 no stim', None),
                                                              # ('stim', 'Random Delay', 900, 'purple', '900 stim', None),
                                                              # ('post_stim', 'Random Delay', 900, 'gray', '900 poststim', None),
                                                              
                                                              # ('pre_stim', 'Fixed Delay', 'all', 'orange', 'Fixed no stim', None),
                                                              # ('stim', 'Fixed Delay', 'all', 'purple', 'Fixed stim', None),
                                                              # ('post_stim', 'Fixed Delay', 'all', 'darkgray', 'Fixed poststim', None),
                                                             ]:
    
    pallet_dict[label] = color
    
    if data_type == 'lick':
        wheel_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                # shuffle_window=shuffle_window,
                                                                # shuffle_seed=1,
                                                                save=False,
                                                                )
    elif data_type == 'running_speed':
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=shuffle_window,
                                                                shuffle_seed=1,
                                                                save=False,
                                                                )
    

    wheel_ds = wheel_ds.sel(times=slice(0.05, 9.95))
    if mouse_list is not None:
        wheel_ds = wheel_ds.sel(individue=mouse_list)
    metric_df = pd.concat([metric_df, compute_metrics(wheel_ds, slice(2.55, 2.9), label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    

    
    median_running_array = wheel_ds.median(dim='individue')
    sem_running_array = wheel_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
        sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
    
    ax.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=1)
    ax.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)

ax.legend(loc='lower right', ncol=1)
ax.set_ylim(ylim)
add_band_to_plot(ax, reward_centered=False, pre_reward_duration=400, delay='training', plot_stim=True)

# ax = fig.add_subplot(gs[0, 1])
# sns.boxplot(data=metric_df, x='label', y=metric, hue='label', ax=ax, palette=pallet_dict)
# color_line_boxplot(ax, pallet_dict)
# ax.axhline(0, color='k', linestyle='--')

# if display_mean_median:
#     add_mean_median_boxplot(ax, metric_df, 'label', metric, pallet_dict, text_color='white', display_line=False, display_median=False)

# if stats:
#     add_stats_on_boxplot(metric_df,
#                              ax, 
#                              'label',
#                              metric, 
#                              individu_label='individue',  
#                              stats_func=stats_func, 
#                              paired=paired,
#                              stats_disp_style='simple',
#                              significant_only=False)


###################
ax = fig.add_subplot(gs[0, 1])
if data_type == 'lick':
    ax.set_ylabel('Licking rate (lick/s)')
    ax.set_title('Effect of the stim on the licking rate in 900ms pre reward trials', fontweight='bold')
elif data_type == 'running_speed':
    ax.set_ylabel('Running speed (cm/s)')
    ax.set_title('Effect of the stim on the running speed in 900ms pre reward trials', fontweight='bold')
ax.set_xlabel('Time (s)')
metric = 'min'
metric_df = pd.DataFrame()

pallet_dict = {}

for data_set_mode, delay, pre_reward_duration, color, label, shuffle_window in [

                                                              # ('pre_stim', 'Random Delay', 400, 'blue', '400 no stim', None),
                                                              # ('stim', 'Random Delay', 400, 'red', '400 stim', None),
                                                              # ('post_stim', 'Random Delay', 400, 'black', '400 poststim', None),
                                                              
                                                              ('pre_stim', 'Random Delay', 900, 'green', '900 no stim', None),
                                                              ('stim', 'Random Delay', 900, 'purple', '900 stim', None),
                                                              # ('post_stim', 'Random Delay', 900, 'gray', '900 poststim', None),
                                                              
                                                              # ('pre_stim', 'Fixed Delay', 'all', 'orange', 'Fixed no stim', None),
                                                              # ('stim', 'Fixed Delay', 'all', 'purple', 'Fixed stim', None),
                                                              # ('post_stim', 'Fixed Delay', 'all', 'darkgray', 'Fixed poststim', None),
                                                             ]:
    
    pallet_dict[label] = color
    
    if data_type == 'lick':
        wheel_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                save=False,
                                                                )
    elif data_type == 'running_speed':
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=shuffle_window,
                                                                shuffle_seed=1,
                                                                save=False,
                                                                )
    
    if mouse_list is not None:
        wheel_ds = wheel_ds.sel(individue=mouse_list)
    wheel_ds = wheel_ds.sel(times=slice(0.05, 9.95))
        
    metric_df = pd.concat([metric_df, compute_metrics(wheel_ds, slice(2.55, 2.9), label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    
    median_running_array = wheel_ds.median(dim='individue')
    sem_running_array = wheel_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
        sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
    
    ax.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=1)
    
    ax.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)

add_band_to_plot(ax, reward_centered=False, pre_reward_duration=900, delay='training', plot_stim=True)
ax.legend(loc='lower right', ncol=1)
ax.set_ylim(ylim)

################################
ax = fig.add_subplot(gs[1, 0])

if data_type == 'lick':
    ax.set_ylabel('Licking rate (lick/s)')
    ax.set_title('The stim does not trigger a premature licking increase in 900 trials with a timing comparable\n to unstimulated 400 trials', fontweight='bold')
elif data_type == 'running_speed':
    ax.set_ylabel('Running speed (cm/s)')
    ax.set_title('The stim trigger a premature slowing in 900 trials with a timing comparable\n to unstimulated 400 trials', fontweight='bold')
ax.set_xlabel('Time (s)')
metric = 'min'
metric_df = pd.DataFrame()

pallet_dict = {}

for data_set_mode, delay, pre_reward_duration, color, label, shuffle_window in [

                                                              ('pre_stim', 'Random Delay', 400, 'blue', '400 no stim', None),
                                                              # ('stim', 'Random Delay', 400, 'red', '400 stim', None),
                                                              # ('post_stim', 'Random Delay', 400, 'black', '400 poststim', None),
                                                              
                                                              # ('pre_stim', 'Random Delay', 900, 'green', '900 no stim', None),
                                                              ('stim', 'Random Delay', 900, 'purple', '900 stim', None),
                                                              # ('post_stim', 'Random Delay', 900, 'gray', '900 poststim', None),
                                                              
                                                              # ('pre_stim', 'Fixed Delay', 'all', 'orange', 'Fixed no stim', None),
                                                              # ('stim', 'Fixed Delay', 'all', 'purple', 'Fixed stim', None),
                                                              # ('post_stim', 'Fixed Delay', 'all', 'darkgray', 'Fixed poststim', None),
                                                             ]:
    
    pallet_dict[label] = color
    
    if data_type == 'lick':
        wheel_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                save=False,
                                                                )
    elif data_type == 'running_speed':
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=shuffle_window,
                                                                shuffle_seed=1,
                                                                save=False,
                                                                )
    
    if mouse_list is not None:
        wheel_ds = wheel_ds.sel(individue=mouse_list)
    wheel_ds = wheel_ds.sel(times=slice(0.05, 9.95))
        
    metric_df = pd.concat([metric_df, compute_metrics(wheel_ds, slice(2.55, 2.9), label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    
    median_running_array = wheel_ds.median(dim='individue')
    sem_running_array = wheel_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
        sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
    
    ax.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=1)
    
    ax.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)

add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay='training', plot_stim=True)
ax.legend(loc='lower right', ncol=1)
ax.set_ylim(ylim)
################################
ax = fig.add_subplot(gs[1, 1])

if data_type == 'lick':
    ax.set_ylabel('Licking rate (lick/s)')
    ax.set_title('In trials following stim continue to decrease their licking rate\n(not thursty anymore most lickely)', loc='left', fontweight='bold')
elif data_type == 'running_speed':
    ax.set_ylabel('Running speed (cm/s)')
    ax.set_title('In trials following stim mouse stop slowing for 900ms trials but not for 400ms', loc='left', fontweight='bold')
ax.set_xlabel('Time (s)')
metric = 'min'
metric_df = pd.DataFrame()

pallet_dict = {}

for data_set_mode, delay, pre_reward_duration, color, label, shuffle_window in [

                                                              # ('pre_stim', 'Random Delay', 400, 'blue', '400 no stim', None),
                                                              # ('stim', 'Random Delay', 400, 'red', '400 stim', None),
                                                              # ('post_stim', 'Random Delay', 400, 'black', '400 poststim', None),
                                                              
                                                              # ('pre_stim', 'Random Delay', 900, 'green', '900 no stim', None),
                                                              # ('stim', 'Random Delay', 900, 'purple', '900 stim', None),
                                                              # ('post_stim', 'Random Delay', 900, 'gray', '900 poststim', None),
                                                              
                                                              ('pre_stim', 'Fixed Delay', 'all', 'orange', 'Fixed no stim', None),
                                                              ('stim', 'Fixed Delay', 'all', 'purple', 'Fixed stim', None),
                                                              # ('post_stim', 'Fixed Delay', 'all', 'darkgray', 'Fixed poststim', None),
                                                             ]:
    
    pallet_dict[label] = color
    
    if data_type == 'lick':
        wheel_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                save=False,
                                                                )
    elif data_type == 'running_speed':
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=False,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=shuffle_window,
                                                                shuffle_seed=1,
                                                                save=False,
                                                                )
    
    if mouse_list is not None:
        wheel_ds = wheel_ds.sel(individue=[mouse for mouse in mouse_list if mouse in wheel_ds.individue])
    wheel_ds = wheel_ds.sel(times=slice(0.05, 9.95))
        
    metric_df = pd.concat([metric_df, compute_metrics(wheel_ds, slice(2.55, 2.9), label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    
    bins_size_s = wheel_ds.attrs['bins_size_s']
    
    median_running_array = wheel_ds.median(dim='individue')
    sem_running_array = wheel_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/bins_size_s))[:-1]
        sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/bins_size_s))[:-1]
    
    ax.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=1)
    
    ax.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)

add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay='training')
ax.legend(loc='lower right', ncol=1)
ax.set_ylim(ylim)
# fig.tight_layout()