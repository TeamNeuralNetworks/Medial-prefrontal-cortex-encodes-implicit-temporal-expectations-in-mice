# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 15:51:53 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import sem, bootstrap, ks_2samp
import pandas as pd
import seaborn as sns
import numpy as np
import pywt
from scipy.signal import decimate
import pingouin as pg
import xarray as xr

from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.extraction.licking import compute_average_licking_training_session
from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.extraction.ephy_data_extraction import compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, PlottingToolboxGUI
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics, permutation_stats, get_time_bin_df
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

def bootstrapt_metric_df(df, metrics, columns, n_boot=1000):
    
    if not isinstance(metrics, (list, tuple)):
        metrics = [metrics]
        
    if not isinstance(columns, (list, tuple)):
        columns = [columns]
    
    bootstrat_result_dict = {}
    for current_columns in columns:
        bootstrat_result_dict[current_columns] = []
    
    for current_metrics in metrics:
        bootstrat_result_dict[current_metrics] = []
        
    for current_columns, current_df in df.groupby(columns):
        for metric in metrics:
            bootstrap_ci = bootstrap((current_df[metric],), np.mean, confidence_level=0.95, random_state=1, method='percentile', n_resamples=n_boot)
            bt = bootstrap_ci.bootstrap_distribution
            bt = [float(value) for value in bt]
            bootstrat_result_dict[metric] = bootstrat_result_dict[metric] + bt
            
        for columns_index, columns_value in enumerate(current_columns):
            bootstrat_result_dict[columns[columns_index]] = bootstrat_result_dict[columns[columns_index]] + [columns_value]*n_boot
    
    return pd.DataFrame(bootstrat_result_dict)

def time_frequency_morlet(signal, sampling_rate, freqs, wavelet='cmor3.0-0.1', plot=True, title=None):
    """
    Compute time-frequency representation using PyWavelets' CWT.

    Parameters:
        signal (np.ndarray): 1D signal.
        sampling_rate (float): Sampling rate in Hz.
        freqs (np.ndarray): Frequencies to analyze.
        wavelet (str): Complex Morlet wavelet string.

    Returns:
        power (2D np.ndarray): Power (freqs x time).
        times (np.ndarray): Time axis.
    """
    scales = pywt.central_frequency(wavelet) * sampling_rate / freqs
    coef, _ = pywt.cwt(signal, scales, wavelet, 1/sampling_rate)
    power = np.abs(coef) ** 2
    times = np.arange(len(signal)) / sampling_rate
    if plot:
        plot_time_frequency(power=power, times=times, freqs=freqs, title=title)
    return power, times

def plot_time_frequency(power, times, freqs, title=None):
    plt.figure(figsize=(10, 5))
    plt.pcolormesh(times, freqs, power, shading='auto')
    plt.ylabel("Frequency (Hz)")
    plt.xlabel("Time (s)")
    if title is None:
        plt.title("Time-Frequency Power (Morlet Wavelet)")
    else:
        plt.title(title)
    plt.colorbar(label="Power")
    plt.tight_layout()
    plt.show()

sliding_mean_size = 0.4
# sliding_mean_size = 0
mean_normilise = True
zscore = False
reward_centered = False

bootstrap_boxplot = False
stats = True
stats_disp_style='full'
significant_only=False

linewidth = 1.5
for condition_lol in [
                        
                        # [
                        # ('Random Delay', 'all', 'pre_stim', 'green', 'no Stim variable', None), 
                        # ('Random Delay', 'all', 'stim', 'red', 'Stim variable', None), 
                        # ('Random Delay', 'all', 'post_stim', 'black', 'Post stim variable', None), 
                        # ],
                            
                        [
                        ('Random Delay', 400, 'pre_stim', 'black', 'No Stim 400', None), 
                        ('Random Delay', 400, 'stim', 'red', 'Stim 400', None), 
                        # ('Random Delay', 400, 'post_stim', 'black', 'Post stim 400', None), 
                        ],
                        
                        [
                        ('Random Delay', 900, 'pre_stim', 'black', 'no Stim 900', None), 
                        ('Random Delay', 900, 'stim', 'red', 'Stim 900', None), 
                        # ('Random Delay', 900, 'post_stim', 'black', 'Post stim 900', None), 
                        ],
                                                
                        [
                        ('Fixed Delay', 'all', 'pre_stim', 'black', 'Fixed', None),
                        ('Fixed Delay', 'all', 'stim', 'red', 'Fixed Stim', None),
                        # ('Fixed Delay', 'all', 'post_stim', 'black', 'Fixed post Stim', None),
                        ],
                        
                        # [
                        # ('Random Delay', 'all', 'pre_stim', 'Blue', 'No Stim 400', None), 
                        # ('Random Delay', 400, 'stim', 'brown', 'Stim 400', None), 
                        # ('Random Delay', 900, 'stim', 'red', 'Stim 400', None), 
                        # # ('Random Delay', 400, 'post_stim', 'black', 'Post stim 400', None), 
                        # ],
                        
                        
                        # [
                        # ('Fixed Delay', 'all', 'pre_stim', 'orange', 'Fixed', None),
                        # ('Random Delay', 400, 'pre_stim', 'Blue', '400', None),
                        # ('Random Delay', 900, 'pre_stim', 'green', '900', None),
                        # ],   
                        
                        # [
                        # ('Fixed Delay', 'all', 'stim', 'purple', 'Fixed', None),
                        # ('Random Delay', 400, 'stim', 'brown', '400', None),
                        # ('Random Delay', 900, 'stim', 'red', '900', None),
                        # ],   
                        
                        # [
                        # ('Fixed Delay', 'all', 'post_stim', 'black', 'Fixed', None),
                        # ('Random Delay', 400, 'post_stim', 'grey', '400', None),
                        # ('Random Delay', 900, 'post_stim', 'silver', '900', None),
                        # ], 
                        
                        # [
                        # ('Fixed Delay', 'all', 'P0_first', 'orange', 'Fixed', None),
                        # ('Random Delay', 'all', 'P0_first', 'green', 'Variable', None),
                        # ], 

                        
                        # [
                        # ('Fixed Delay', 'all', 'pre_stim', 'gold', '0-10 pre_stim', [0, 10]), 
                        # ('Fixed Delay', 'all', 'pre_stim', 'goldenrod', '11-20 pre_stim', [11, 20]),
                        # ('Fixed Delay', 'all', 'pre_stim', 'orange', '21-30 pre_stim', [21, 30]),
                        # ('Fixed Delay', 'all', 'stim', 'darkorchid', '0-11 stim', [0, 10]), 
                        # ('Fixed Delay', 'all', 'stim', 'purple', '11-20 stim', [11, 20]), 
                        # ('Fixed Delay', 'all', 'stim', 'indigo', '21-30 stim', [21, 30]), 
                        # ('Fixed Delay', 'all', 'post_stim', 'silver', '0-11 post_stim', [0, 10]), 
                        # ('Fixed Delay', 'all', 'post_stim', 'grey', '11-20 post_stim', [11, 20]), 
                        # ('Fixed Delay', 'all', 'post_stim', 'black', '21-30 post_stim', [21, 30]), 
                        # ],
                        
                        # [
                        # ('Random Delay', 400, 'pre_stim', 'dodgerblue', '0-10 pre_stim', [0, 10]), 
                        # ('Random Delay', 400, 'pre_stim', 'blue', '11-20 pre_stim', [11, 20]),
                        # ('Random Delay', 400, 'pre_stim', 'darkblue', '21-30 pre_stim', [21, 30]),
                        # ('Random Delay', 400, 'stim', 'chocolate', '0-11 stim', [0, 10]), 
                        # ('Random Delay', 400, 'stim', 'brown', '11-20 stim', [11, 20]), 
                        # ('Random Delay', 400, 'stim', 'maroon', '21-30 stim', [21, 30]), 
                        # ('Random Delay', 400, 'post_stim', 'silver', '0-11 post_stim', [0, 10]), 
                        # ('Random Delay', 400, 'post_stim', 'grey', '11-20 post_stim', [11, 20]), 
                        # ('Random Delay', 400, 'post_stim', 'black', '21-30 post_stim', [21, 30]), 
                        # ],
                                                
                        # [
                        # ('Random Delay', 900, 'pre_stim', 'chartreuse', '0-10 pre_stim', [0, 10]), 
                        # ('Random Delay', 900, 'pre_stim', 'green', '11-20 pre_stim', [11, 20]),
                        # ('Random Delay', 900, 'pre_stim', 'darkgreen', '21-30 pre_stim', [21, 30]),
                        # ('Random Delay', 900, 'stim', 'salmon', '0-11 stim', [0, 10]), 
                        # ('Random Delay', 900, 'stim', 'red', '11-20 stim', [11, 20]), 
                        # ('Random Delay', 900, 'stim', 'darkred', '21-30 stim', [21, 30]), 
                        # ('Random Delay', 900, 'post_stim', 'silver', '0-11 post_stim', [0, 10]), 
                        # ('Random Delay', 900, 'post_stim', 'grey', '11-20 post_stim', [11, 20]), 
                        # ('Random Delay', 900, 'post_stim', 'black', '21-30 post_stim', [21, 30]), 
                        # ],
                        
                        # [
                        # ('Random Delay', 'all', 'pre_stim', 'chartreuse', '0-10 pre_stim', [0, 10]), 
                        # ('Random Delay', 'all', 'pre_stim', 'green', '11-20 pre_stim', [11, 20]),
                        # ('Random Delay', 'all', 'pre_stim', 'darkgreen', '21-30 pre_stim', [21, 30]),
                        # ('Random Delay', 'all', 'stim', 'brown', '0-11 stim', [0, 10]), 
                        # ('Random Delay', 'all', 'stim', 'maroon', '11-20 stim', [11, 20]), 
                        # ('Random Delay', 'all', 'stim', 'red', '21-30 stim', [21, 30]), 
                        # ('Random Delay', 'all', 'post_stim', 'silver', '0-11 post_stim', [0, 10]), 
                        # ('Random Delay', 'all', 'post_stim', 'grey', '11-20 post_stim', [11, 20]), 
                        # ('Random Delay', 'all', 'post_stim', 'black', '21-30 post_stim', [21, 30]), 
                        # ],
                        
                        # [
                        # ('Fixed Delay', 'all', 'pre_stim', 'gold', '0-15 pre_stim', [0, 15]), 
                        # ('Fixed Delay', 'all', 'pre_stim', 'orange', '16-30 pre_stim', [16, 30]),
                        # ('Fixed Delay', 'all', 'stim', 'brown', '0-15 stim', [0, 15]), 
                        # ('Fixed Delay', 'all', 'stim', 'red', '16-30 stim', [16, 30]), 
                        # ('Fixed Delay', 'all', 'post_stim', 'silver', '0-15 post_stim', [0, 15]), 
                        # ('Fixed Delay', 'all', 'post_stim', 'black', '16-30 post_stim', [16, 30]), 
                        # ],
                        
                        # [
                        # ('Random Delay', 400, 'pre_stim', 'chartreuse', '0-15 pre_stim', [0, 15]), 
                        # ('Random Delay', 400, 'pre_stim', 'darkgreen', '16-30 pre_stim', [16, 30]),
                        # ('Random Delay', 400, 'stim', 'brown', '0-15 stim', [0, 15]), 
                        # ('Random Delay', 400, 'stim', 'red', '16-30 stim', [16, 30]), 
                        # ('Random Delay', 400, 'post_stim', 'silver', '0-15 post_stim', [0, 15]), 
                        # ('Random Delay', 400, 'post_stim', 'black', '16-30 post_stim', [16, 30]), 
                        # ],
                        
                        # [
                        # ('Random Delay', 900, 'pre_stim', 'chartreuse', '0-15 pre_stim', [0, 15]), 
                        # ('Random Delay', 900, 'pre_stim', 'darkgreen', '16-30 pre_stim', [16, 30]),
                        # ('Random Delay', 900, 'stim', 'brown', '0-15 stim', [0, 15]), 
                        # ('Random Delay', 900, 'stim', 'red', '16-30 stim', [16, 30]), 
                        # ('Random Delay', 900, 'post_stim', 'silver', '0-15 post_stim', [0, 15]), 
                        # ('Random Delay', 900, 'post_stim', 'black', '16-30 post_stim', [16, 30]), 
                        # ],
                        
                        # [
                        # ('Random Delay', 'all', 'pre_stim', 'chartreuse', '0-15 pre_stim', [0, 15]), 
                        # ('Random Delay', 'all', 'pre_stim', 'darkgreen', '16-30 pre_stim', [16, 30]),
                        # ('Random Delay', 'all', 'stim', 'brown', '0-15 stim', [0, 15]), 
                        # ('Random Delay', 'all', 'stim', 'red', '16-30 stim', [16, 30]), 
                        # # ('Random Delay', 900, 'post_stim', 'silver', '0-15 post_stim', [0, 15]), 
                        # # ('Random Delay', 900, 'post_stim', 'black', '16-30 post_stim', [16, 30]), 
                        # ],
                        
                         ]:
    
    
    # mouse_list = ['6928', '6402', '174', '6456', '6924', '6401', '6457', '6409', '173']
    
    # mouse_list = ['6928', '6402', '174', '6456', '6924']
    
    # mouse_list = ['6401', '6457', '6409', '173']
    # fig.suptitle('Anticipation: 6401, 6457, 6409, 173')
    
    fig = plt.figure(figsize=(12, 12))
    gs = GridSpec(7, 2, figure=fig)
    
    ax_licking_trace = fig.add_subplot(gs[0, :2])
    # ax_licking_boxplot = fig.add_subplot(gs[0, 2])
    
    ax_running_speed_trace = fig.add_subplot(gs[1, :2])
    # ax_running_speed_boxplot = fig.add_subplot(gs[1, 2])
    
    ax_spike_trace = fig.add_subplot(gs[2, :2], sharex=ax_running_speed_trace)
    # ax_spike_boxplot = fig.add_subplot(gs[2, 2])
    

    ax_delta_kuramoto_trace = fig.add_subplot(gs[3, :2], sharex=ax_running_speed_trace)
    # ax_delta_kuramoto_boxplot = fig.add_subplot(gs[3, 2])
    
    ax_theta_kuramoto_trace = fig.add_subplot(gs[4, :2], sharex=ax_running_speed_trace)
    # ax_theta_kuramoto_boxplot = fig.add_subplot(gs[4, 2])
    
    ax_beta_kuramoto_trace = fig.add_subplot(gs[5, :2], sharex=ax_running_speed_trace)
    # ax_beta_kuramoto_boxplot = fig.add_subplot(gs[5, 2])
    
    ax_gamma_kuramoto_trace = fig.add_subplot(gs[6, :2], sharex=ax_running_speed_trace)
    # ax_gamma_kuramoto_boxplot = fig.add_subplot(gs[6, 2])
    
    # boxplot_dict = {
    #                 'licking':{'ax': ax_licking_boxplot, 'ax_trace': ax_licking_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},            
    #                 'running_speed':{'ax': ax_running_speed_boxplot, 'ax_trace': ax_running_speed_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
    #                 # 'running_speed':{'ax': ax_running_speed_boxplot, 'data': pd.DataFrame(), 'metric': 'slope'},
    #                 'spike':{'ax': ax_spike_boxplot, 'ax_trace': ax_spike_trace, 'data': pd.DataFrame(), 'metric': 'mean', 'permutation_data': []},
    #                 # 'spike':{'ax': ax_spike_boxplot, 'data': pd.DataFrame(), 'metric': 'ratio: mean'},
    #                 'delta_kuramoto':{'ax': ax_delta_kuramoto_boxplot, 'ax_trace': ax_delta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
    #                 'theta_kuramoto':{'ax': ax_theta_kuramoto_boxplot, 'ax_trace': ax_theta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
    #                 'beta_kuramoto':{'ax': ax_beta_kuramoto_boxplot, 'ax_trace': ax_beta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
    #                 'gamma_kuramoto':{'ax': ax_gamma_kuramoto_boxplot, 'ax_trace': ax_gamma_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
    #                 }
    boxplot_dict = {
                    'licking':{'ax_trace': ax_licking_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},            
                    'running_speed':{'ax_trace': ax_running_speed_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
                    # 'running_speed':{'ax': ax_running_speed_boxplot, 'data': pd.DataFrame(), 'metric': 'slope'},
                    'spike':{'ax_trace': ax_spike_trace, 'data': pd.DataFrame(), 'metric': 'mean', 'permutation_data': []},
                    # 'spike':{'ax': ax_spike_boxplot, 'data': pd.DataFrame(), 'metric': 'ratio: mean'},
                    'delta_kuramoto':{'ax_trace': ax_delta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
                    'theta_kuramoto':{'ax_trace': ax_theta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
                    'beta_kuramoto':{'ax_trace': ax_beta_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
                    'gamma_kuramoto':{'ax_trace': ax_gamma_kuramoto_trace, 'data': pd.DataFrame(), 'metric': 'median', 'permutation_data': []},
                    }
    
    palette_dict = {}
    
    order = []
    for delay, pre_reward_duration, data_set_mode, color, label, trial_subset in condition_lol:
        
        order.append(label)
        fig.suptitle(f'Effect of the stim on {delay} {f"{pre_reward_duration}ms trials" if pre_reward_duration != "all" else ""}')
        
        if reward_centered:
            reward_time = 0
        else:
            reward_time = 2+(pre_reward_duration/1000) if pre_reward_duration != 'all' else 2.5
        
        palette_dict[label] = color
        
        #################################################
        ################### licking #####################
        lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=reward_centered,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                trial_subset=trial_subset,
                                                                )
        # lick_ds = lick_ds.sel(times=slice(0.05, 9.95))
        # lick_ds = lick_ds.drop_sel(times=lick_ds.times[(lick_ds.times > reward_time) & (lick_ds.times <= reward_time+0.15)])
        
        mask = (lick_ds.times < reward_time-0.05) | (lick_ds.times > reward_time + 0.16)
        lick_ds = lick_ds.where(mask, np.nan)
        lick_ds = lick_ds.interpolate_na(dim="times", method="linear")
        
        if mean_normilise:
            lick_ds_attrs = lick_ds.attrs
            lick_ds = lick_ds - lick_ds.mean(dim="times")
            lick_ds.attrs = lick_ds_attrs  # ensure original metadata stays
        
        # for individue in lick_ds.individue:
        #     fig, ax = plt.subplots()
        #     fig.suptitle(str(individue))
        #     ax.plot(lick_ds.times, lick_ds.sel(individue=individue))
        #     add_band_to_plot(ax, reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay, plot_stim=True, reward_style='span')
        
        boxplot_dict['licking']['permutation_data'].append(lick_ds)
        boxplot_dict['licking']['time'] = lick_ds.times
        
        if 'ratio: ' in boxplot_dict['licking']['metric']:
            # boxplot_dict['licking']['data'] = pd.concat([boxplot_dict['licking']['data'], 
            #                                                     compute_ratio_metrics(lick_ds,
            #                                                                           [(0.2, 2), (2.4, 2.9)],
            #                                                                             label_dict={'label': label}, 
            #                                                                             bootstrap_data=False)])
            boxplot_dict['licking']['data'] = pd.concat([boxplot_dict['licking']['data'], 
                                                                compute_ratio_metrics(lick_ds,
                                                                                      [(0.2, 2), (reward_time+0.16, reward_time+.5)],
                                                                                        label_dict={'label': label}, 
                                                                                        bootstrap_data=False)])
        else:
            boxplot_dict['licking']['data'] = pd.concat([boxplot_dict['licking']['data'], 
                                                                compute_metrics(lick_ds, 
                                                                                slice(reward_time+0.15, reward_time+.5),
                                                                                label_dict={'label': label}, 
                                                                                bootstrap_data=False)])
        
        
        # boxplot_dict['licking']['ax'].set_title('Licking rate\nbetween 2 and 4s')
        ax_licking_trace.set_title('licking')
        
        
        median_running_array = lick_ds.median(dim='individue')
        sem_running_array = lick_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:-1]
            sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:-1]
        
        ax_licking_trace.plot(lick_ds.times, median_running_array, label=label, color=color, linewidth=linewidth)
        ax_licking_trace.fill_between(lick_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)
        ax_licking_trace.set_ylabel('Running speed (cm/s)')
        # ax_licking_trace.set_ylim(13, 38)
        ax_licking_trace.set_ylim(-2.5, 9)
        
        
        #################################################
        ################### Running speed ###############
        wheel_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
                                                                delay=delay, 
                                                                reward_center=reward_centered,
                                                                pre_reward_duration=pre_reward_duration,
                                                                bins_size_s=0.05,
                                                                shuffle_window=None,
                                                                shuffle_seed=1,
                                                                trial_subset=trial_subset,
                                                                )
        wheel_ds = wheel_ds.sel(times=slice(0.05, 9.95))
        
        if mean_normilise:
            wheel_ds_attr = wheel_ds.attrs
            wheel_ds = wheel_ds - wheel_ds.mean(dim="times")
            wheel_ds.attrs = wheel_ds_attr  # ensure original metadata stays
        
        # for individue in wheel_ds.individue:
        #     fig, ax = plt.subplots()
        #     fig.suptitle(str(individue))
        #     current_wheel_data = wheel_ds.sel(individue=individue)
        #     if sliding_mean_size > 0 and sliding_mean_size is not None:
        #         current_wheel_data = sliding_mean(current_wheel_data, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
                
        #     ax.plot(wheel_ds.times, current_wheel_data)
        #     add_band_to_plot(ax, reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay, plot_stim=True, reward_style='span')
        
        boxplot_dict['running_speed']['permutation_data'].append(wheel_ds)
        boxplot_dict['running_speed']['time'] = wheel_ds.times
        if 'ratio: ' in boxplot_dict['running_speed']['metric']:
            boxplot_dict['running_speed']['data'] = pd.concat([boxplot_dict['running_speed']['data'], 
                                                                compute_ratio_metrics(wheel_ds,
                                                                                      [(0.2, 2), (2.4, 2.9)],
                                                                                        label_dict={'label': label}, 
                                                                                        bootstrap_data=False)])
        else:
            boxplot_dict['running_speed']['data'] = pd.concat([boxplot_dict['running_speed']['data'], 
                                                                compute_metrics(wheel_ds, slice(reward_time-0.35, reward_time),
                                                                                label_dict={'label': label}, 
                                                                                bootstrap_data=False)])
        
        # boxplot_dict['running_speed']['ax'].set_title('Time of minimum runing speed\nbetween 2 and 4s')
        ax_running_speed_trace.set_title('Running speed')
        median_running_array = wheel_ds.median(dim='individue')
        sem_running_array = wheel_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            median_running_array = sliding_mean(median_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
            sem_running_array = sliding_mean(sem_running_array, int(sliding_mean_size/wheel_ds.attrs['bins_size_s']))[:-1]
        
        ax_running_speed_trace.plot(wheel_ds.times, median_running_array, label=label, color=color, linewidth=linewidth)
        ax_running_speed_trace.fill_between(wheel_ds.times, median_running_array-sem_running_array, median_running_array+sem_running_array, color=color, alpha=0.2, linewidth=0)
        ax_running_speed_trace.set_ylabel('Running speed (cm/s)')
        ax_running_speed_trace.set_ylim(-13, 7)
        
        #################################################
        ################### Firing rate #################
        spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                        convolved_spike=True,
                                        zscore=zscore, 
                                        pre_reward_duration=pre_reward_duration, 
                                        reward_center=reward_centered, 
                                        delay=delay,
                                        compute_phase_lock=False,
                                        trial_subset=trial_subset,
                                        )
        
        spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
        
        if mean_normilise:
            spike_ds_attr = spike_ds.attrs
            spike_ds = spike_ds - spike_ds.mean(dim="times")
            spike_ds.attrs = spike_ds_attr  # ensure original metadata stays
        
        boxplot_dict['spike']['permutation_data'].append(spike_ds)
        boxplot_dict['spike']['time'] = spike_ds.times
        if 'ratio: ' in boxplot_dict['spike']['metric']:
            boxplot_dict['spike']['data'] = pd.concat([boxplot_dict['spike']['data'], 
                                                            compute_ratio_metrics(spike_ds,
                                                                                  [(0.2, 2), (2.4, 2.55)],
                                                                                    label_dict={'label': label}, 
                                                                                    bootstrap_data=False)])
        else:
            boxplot_dict['spike']['data'] = pd.concat([boxplot_dict['spike']['data'], 
                                                                compute_metrics(spike_ds,
                                                                                slice(2.4, 2.55),
                                                                                label_dict={'label': label}, 
                                                                                bootstrap_data=False)])
                
        # boxplot_dict['spike']['ax'].set_title('Increase firing rate\nbetween 2.4 to 2.55s')
        ax_spike_trace.set_title('Mean firing rate')
        spike_mean = spike_ds.mean(dim='individue')
        spike_sem = spike_ds.reduce(sem, dim='individue')
        ax_spike_trace.plot(spike_ds.times, spike_mean, label=label, color=color, linewidth=linewidth)
        ax_spike_trace.fill_between(spike_ds.times,
                        spike_mean-spike_sem,
                        spike_mean+spike_sem,
                        color=color,
                        alpha=0.2)
        ax_spike_trace.set_ylabel('Mean firing rate')
        ax_spike_trace.set_ylim(-0.5, 1)
        
        #######################################################
        ################## Kuramoto Delta rate ################
        kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                        delay=delay, 
                                        band='Delta', 
                                        data_type='kuramoto', 
                                        reward_center=reward_centered, 
                                        pre_reward_duration=pre_reward_duration,
                                        trial_subset=trial_subset)
        
        individue = kuramoto_ds.individue
        sampling = kuramoto_ds.sampling_rate
        start_time = kuramoto_ds.times[0]
        stop_time = kuramoto_ds.times[-1]
        kuramoto_ds = decimate(kuramoto_ds.data, 100, axis=1)
        sampling = kuramoto_ds.shape[1]/(stop_time-start_time)
        time_map = np.arange(start_time, stop_time, 1/sampling)
        kuramoto_ds = xr.DataArray(
                                kuramoto_ds,
                                dims=["individue", "times"],
                                coords={
                                    "individue": individue,
                                    "times": time_map
                                },
                                attrs={'sampling_rate': sampling},
                                name=label, 
                            )
        
        # kuramoto_ds = kuramoto_ds.sel(individue=mouse_list)
        boxplot_dict['delta_kuramoto']['permutation_data'].append(kuramoto_ds)
        boxplot_dict['delta_kuramoto']['time'] = kuramoto_ds.times
        boxplot_dict['delta_kuramoto']['data'] = pd.concat([boxplot_dict['delta_kuramoto']['data'], 
                                                            compute_metrics(kuramoto_ds, 
                                                                            slice(reward_time, reward_time+0.15),
                                                                            # slice(0, 0.5),
                                                                            label_dict={'label': label}, 
                                                                            bootstrap_data=False)])
        
        # boxplot_dict['delta_kuramoto']['ax'].set_title('Max kuramto index during reward')
        ax_delta_kuramoto_trace.set_title('Delta Kuramoto index')
            
        kuramoto_mean = kuramoto_ds.mean(dim='individue')
        kuramoto_sem = kuramoto_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            kuramoto_mean = sliding_mean(kuramoto_mean, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_mean)]
            kuramoto_sem = sliding_mean(kuramoto_sem, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_sem)]
        
        ax_delta_kuramoto_trace.plot(kuramoto_ds.times, kuramoto_mean, label=label, color=color, linewidth=linewidth)
        ax_delta_kuramoto_trace.fill_between(kuramoto_ds.times,
                        kuramoto_mean-kuramoto_sem,
                        kuramoto_mean+kuramoto_sem, 
                        color=color,
                        alpha=0.2)
        ax_delta_kuramoto_trace.set_ylabel('Delta Kuramoto index')
        # ax_delta_kuramoto_trace.set_ylim(0.05, 0.55)
       
        #######################################################
        ################## Kuramoto Theta rate ################
        kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                        delay=delay, 
                                        band='Theta', 
                                        data_type='kuramoto', 
                                        reward_center=reward_centered, 
                                        pre_reward_duration=pre_reward_duration,
                                        trial_subset=trial_subset)
        individue = kuramoto_ds.individue
        sampling = kuramoto_ds.sampling_rate
        start_time = kuramoto_ds.times[0]
        stop_time = kuramoto_ds.times[-1]
        kuramoto_ds = decimate(kuramoto_ds.data, 100, axis=1)
        sampling = kuramoto_ds.shape[1]/(stop_time-start_time)
        time_map = np.arange(start_time, stop_time, 1/sampling)
        kuramoto_ds = xr.DataArray(
                                kuramoto_ds,
                                dims=["individue", "times"],
                                coords={
                                    "individue": individue,
                                    "times": time_map
                                },
                                attrs={'sampling_rate': sampling},
                                name=label, 
                            )
        
        
        # kuramoto_ds = kuramoto_ds.sel(individue=mouse_list)
        boxplot_dict['theta_kuramoto']['permutation_data'].append(kuramoto_ds)
        boxplot_dict['theta_kuramoto']['time'] = kuramoto_ds.times
        boxplot_dict['theta_kuramoto']['data'] = pd.concat([boxplot_dict['theta_kuramoto']['data'], 
                                                            compute_metrics(kuramoto_ds, 
                                                                            slice(reward_time-0.35, reward_time),
                                                                            # slice(0, 0.5),
                                                                            label_dict={'label': label}, 
                                                                            bootstrap_data=False)])
        
        # boxplot_dict['theta_kuramoto']['ax'].set_title('Max kuramto index during reward')
        ax_theta_kuramoto_trace.set_title('Theta Kuramoto index')
            
        kuramoto_mean = kuramoto_ds.mean(dim='individue')
        kuramoto_sem = kuramoto_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            kuramoto_mean = sliding_mean(kuramoto_mean, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_mean)]
            kuramoto_sem = sliding_mean(kuramoto_sem, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_sem)]
        
        ax_theta_kuramoto_trace.plot(kuramoto_ds.times, kuramoto_mean, label=label, color=color, linewidth=linewidth)
        ax_theta_kuramoto_trace.fill_between(kuramoto_ds.times,
                        kuramoto_mean-kuramoto_sem,
                        kuramoto_mean+kuramoto_sem, 
                        color=color,
                        alpha=0.2)
        ax_theta_kuramoto_trace.set_ylabel('Theta Kuramoto index')
        ax_theta_kuramoto_trace.set_ylim(0, 0.6)
        #######################################################
        ################## Kuramoto Beta rate ################
        kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                        delay=delay, 
                                        band='Beta', 
                                        data_type='kuramoto', 
                                        reward_center=reward_centered, 
                                        pre_reward_duration=pre_reward_duration,
                                        trial_subset=trial_subset)
        
        individue = kuramoto_ds.individue
        sampling = kuramoto_ds.sampling_rate
        start_time = kuramoto_ds.times[0]
        stop_time = kuramoto_ds.times[-1]
        kuramoto_ds = decimate(kuramoto_ds.data, 100, axis=1)
        sampling = kuramoto_ds.shape[1]/(stop_time-start_time)
        time_map = np.arange(start_time, stop_time, 1/sampling)
        kuramoto_ds = xr.DataArray(
                                kuramoto_ds,
                                dims=["individue", "times"],
                                coords={
                                    "individue": individue,
                                    "times": time_map
                                },
                                attrs={'sampling_rate': sampling},
                                name=label, 
                            )

        boxplot_dict['beta_kuramoto']['permutation_data'].append(kuramoto_ds)
        boxplot_dict['beta_kuramoto']['time'] = kuramoto_ds.times
        boxplot_dict['beta_kuramoto']['data'] = pd.concat([boxplot_dict['beta_kuramoto']['data'], 
                                                            compute_metrics(kuramoto_ds, 
                                                                            slice(reward_time, reward_time+0.15),
                                                                            # slice(0, 0.5),
                                                                            label_dict={'label': label}, 
                                                                            bootstrap_data=False)])
        
        # boxplot_dict['beta_kuramoto']['ax'].set_title('Max kuramto index during reward')
        ax_beta_kuramoto_trace.set_title('Beta ITPC index')
            
        kuramoto_mean = kuramoto_ds.mean(dim='individue')
        kuramoto_sem = kuramoto_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            kuramoto_mean = sliding_mean(kuramoto_mean, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_mean)]
            kuramoto_sem = sliding_mean(kuramoto_sem, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_sem)]
        
        ax_beta_kuramoto_trace.plot(kuramoto_ds.times, kuramoto_mean, label=label, color=color, linewidth=linewidth)
        ax_beta_kuramoto_trace.fill_between(kuramoto_ds.times,
                        kuramoto_mean-kuramoto_sem,
                        kuramoto_mean+kuramoto_sem, 
                        color=color,
                        alpha=0.2)
        ax_beta_kuramoto_trace.set_ylabel('Beta Kuramoto index')
        ax_beta_kuramoto_trace.set_ylim(0, 0.6)
        
        #######################################################
        ################## Kuramoto gamma rate ################
        kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                        delay=delay, 
                                        band='Gamma', 
                                        data_type='kuramoto', 
                                        reward_center=reward_centered, 
                                        pre_reward_duration=pre_reward_duration,
                                        trial_subset=trial_subset)
        
        individue = kuramoto_ds.individue
        sampling = kuramoto_ds.sampling_rate
        start_time = kuramoto_ds.times[0]
        stop_time = kuramoto_ds.times[-1]
        kuramoto_ds = decimate(kuramoto_ds.data, 100, axis=1)
        sampling = kuramoto_ds.shape[1]/(stop_time-start_time)
        time_map = np.arange(start_time, stop_time, 1/sampling)
        kuramoto_ds = xr.DataArray(
                                kuramoto_ds,
                                dims=["individue", "times"],
                                coords={
                                    "individue": individue,
                                    "times": time_map
                                },
                                attrs={'sampling_rate': sampling},
                                name=label, 
                            )

        boxplot_dict['gamma_kuramoto']['permutation_data'].append(kuramoto_ds)
        boxplot_dict['gamma_kuramoto']['time'] = kuramoto_ds.times
        boxplot_dict['gamma_kuramoto']['data'] = pd.concat([boxplot_dict['gamma_kuramoto']['data'], 
                                                            compute_metrics(kuramoto_ds, 
                                                                            slice(reward_time, reward_time+0.15),
                                                                            # slice(0, 0.5),
                                                                            label_dict={'label': label}, 
                                                                            bootstrap_data=False)])
        
        # boxplot_dict['gamma_kuramoto']['ax'].set_title('Max kuramto index during reward')
        ax_gamma_kuramoto_trace.set_title('Gamma ITPC index')
            
        kuramoto_mean = kuramoto_ds.mean(dim='individue')
        kuramoto_sem = kuramoto_ds.reduce(sem, dim='individue')
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            kuramoto_mean = sliding_mean(kuramoto_mean, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_mean)]
            kuramoto_sem = sliding_mean(kuramoto_sem, int(0.2/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_sem)]
        
        ax_gamma_kuramoto_trace.plot(kuramoto_ds.times, kuramoto_mean, label=label, color=color, linewidth=linewidth)
        ax_gamma_kuramoto_trace.fill_between(kuramoto_ds.times,
                        kuramoto_mean-kuramoto_sem,
                        kuramoto_mean+kuramoto_sem, 
                        color=color,
                        alpha=0.2)
        ax_gamma_kuramoto_trace.set_ylabel('Gamma ITPC')
        ax_gamma_kuramoto_trace.set_ylim(0, 0.6)
        
    for current_ax in [ax_running_speed_trace, 
                       ax_spike_trace, 
                       ax_delta_kuramoto_trace, 
                       ax_theta_kuramoto_trace,
                       ax_beta_kuramoto_trace,
                       ax_gamma_kuramoto_trace,
                       ax_licking_trace
                       ]:
        add_band_to_plot(current_ax, 
                         reward_centered=False, 
                         pre_reward_duration=pre_reward_duration, 
                         delay=delay, 
                         plot_stim=True, 
                         reward_style='span')
    
    for data_type in boxplot_dict.keys():
        
        # result_dict = permutation_stats(boxplot_dict[data_type]['permutation_data'][1], boxplot_dict[data_type]['permutation_data'][0])
        # for indx, cluster_pvals in enumerate(result_dict['cluster_pvals']):
        #     if cluster_pvals <= 0.05:
        #         time_indx = result_dict['clusters'][indx]
        #         boxplot_dict[data_type]['ax_trace'].axvspan(float(boxplot_dict[data_type]['time'][result_dict['clusters'][indx][0]]), float(boxplot_dict[data_type]['time'][result_dict['clusters'][indx][1]]), color='k', alpha=0.2)
        
        

        window = [2.4, 3.05]
        
        current_data_list = []
        mean_value = []
        std_value = []
        for current_ds in boxplot_dict[data_type]['permutation_data']:
            current_data = current_ds.sel(times=slice(window[0], window[1]))
            mean_value.append(current_data.mean())
            std_value.append(current_data.std())
            current_data = current_data.to_dataframe().reset_index()
            current_data['data'] = current_data[current_ds.name]
            current_data['label'] = [current_ds.name]*len(current_data)
            current_data = current_data.drop(columns=[current_ds.name])
            current_data_list.append(current_data)
        
        current_data = pd.concat(current_data_list)
        aov = pg.rm_anova(
                data=current_data,
                dv='data',                    # dependent variable
                within=['times', 'label'], # e.g., ['time_bin', 'condition']
                subject='individue',            # participant ID column
                detailed=True
            )
        

        
        w_inter = current_data.pivot_table(
            index='individue',
            columns=['times', 'label'],
            values='data'
        )
        
        spher_inter = pg.sphericity(w_inter)
        if spher_inter.pval < 0.05:
            pval_to_use  ='p-GG-corr'
        else:
            pval_to_use = 'p-unc'
            
        if aov['p-unc'][1] < (0.05) or aov[pval_to_use][2] < (0.05):
            boxplot_dict[data_type]['ax_trace'].axvspan(window[0], window[1], color='grey', alpha=0.2)
            boxplot_dict[data_type]['ax_trace'].set_title(f"{aov['F'][1]} {aov['p-unc'][1]}; {aov['F'][2]} {aov[pval_to_use][2]}")
            # boxplot_dict[data_type]['ax_trace'].set_title(f"{float(mean_value[0])} {float(std_value[0])}; {float(mean_value[1])} {float(std_value[1])}")
            # boxplot_dict[data_type]['ax_trace'].set_title(f"{len(current_data['individue'].unique())}")
            
            
        
        if bootstrap_boxplot:
            boxplot_dict[data_type]['data'] = bootstrapt_metric_df(boxplot_dict[data_type]['data'], metrics=boxplot_dict[data_type]['metric'], columns='label')
            paired = False
            individu_label = None
            stats_func = 'effect_size'
        else:
            paired = True
            individu_label = 'individue'
            stats_func = 't_test'
            
        # sns.boxplot(data=boxplot_dict[data_type]['data'],
        #             x='label', 
        #             y=boxplot_dict[data_type]['metric'],
        #             # hue='label', 
        #             ax=boxplot_dict[data_type]['ax'], 
        #             palette=palette_dict,
        #             order=order,
        #             )
        
        # color_line_boxplot(boxplot_dict[data_type]['ax'], palette_dict)
        
        # # if data_type in ['spike', 'delta_kuramoto']:
        # #     continue
        # # if data_type == 'spike':
        # #     continue
        
        # if stats:
        #     add_stats_on_boxplot(boxplot_dict[data_type]['data'],
        #                          boxplot_dict[data_type]['ax'],
        #                         'label',
        #                         boxplot_dict[data_type]['metric'], 
        #                         individu_label=individu_label,  
        #                         stats_func=stats_func, 
        #                         paired=paired,
        #                         stats_disp_style=stats_disp_style,
        #                         significant_only=significant_only,
        #                         modify_title=False)
    
    fig.tight_layout()
    # boxplot_dict['running_speed']['ax'].set_ylim(1.8, 4.5)
    # boxplot_dict['running_speed']['ax'].axhline(reward_time, linestyle='--', alpha=0.8, color='k', label='reward time')
    
    # boxplot_dict['spike']['ax'].set_ylim(-2, 15)
    # boxplot_dict['spike']['ax'].axhline(1, linestyle='--', alpha=0.8, color='k')
    
    # boxplot_dict['theta_kuramoto']['ax'].set_ylim(0, 1)
    # boxplot_dict['delta_kuramoto']['ax'].set_ylim(0, 1)

    # lag=-0.1
    # for i in np.arange(0, 9, 0.475):
    #     ax_theta_kuramoto_trace.axvline(i+lag, color='k', alpha=1)
    
    # lag=0.16
    # for i in np.arange(0, 9, 0.475):
    #     ax_delta_kuramoto_trace.axvline(i+lag, color='k', alpha=1)
    
move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=3, nb_of_row=1, change_lim_window=True)
