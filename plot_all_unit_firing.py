# -*- coding: utf-8 -*-
"""
Created on Fri Aug 30 16:24:29 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import sem
import seaborn as sns
from matplotlib.gridspec import GridSpec
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot, PlottingToolboxGUI, add_mean_median_boxplot, color_line_boxplot
from core.processing.compute_metrics import compute_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

def get_time_of_max_min(spike_ds, plot=True):
    max_time_dict = {'unit_id': [],
                     'max': [],
                     'min': []}

    for unit in spike_ds.individue.data:
        current_spike_ds = spike_ds.sel(individue=unit)
        
        max_time = current_spike_ds.argmax().data
        max_time = current_spike_ds.times.data[max_time]
        
        min_time = current_spike_ds.argmin().data
        min_time = current_spike_ds.times.data[min_time]
        
        max_time_dict['unit_id'].append(unit)
        max_time_dict['max'].append(max_time)
        max_time_dict['min'].append(min_time)

    max_time_df = pd.DataFrame(max_time_dict)
    
    return max_time_df


    
def selected_unit_list_based_on_time_of_max_min(max_time_df, window, sign='max', plot=True):
    
    list_max = [round(max_time, 2) for max_time in max_time_df[sign].tolist()]
    list_max.sort()
    fig, ax = plt.subplots()
    ax.set_title(sign)
    ax.hist(list_max, bins=25)
    ax.axvline(window[0], linestyle='--', color='r')
    ax.axvline(window[1], linestyle='--', color='r')

    return max_time_df[(max_time_df[sign] > window[0]) & (max_time_df[sign] < window[1])]['unit_id'].tolist()
        
def plot_unit(spike_ds, delay, unit_list, reward_center, pre_reward_duration, aditional_title_info=None):
    
    for unit in unit_list:
        current_spike_ds = spike_ds.sel(individue=unit)
        fig, ax = plt.subplots()
        ax.set_ylabel('Firing rate (spikes/s)')
        ax.set_xlabel('Time (s)')
        title = str(unit)
        if aditional_title_info is not None:
            title = f'{title}, {aditional_title_info}'
        ax.set_title(title)
        ax.plot(current_spike_ds.times, current_spike_ds)
        add_band_to_plot(ax, 
                          reward_centered=reward_center,
                          pre_reward_duration=pre_reward_duration, 
                          delay=delay,)
        
def plot_unit_modulated_at_reward(data_set_mode, delay, window, pre_reward_duration_for_sel='all', pre_reward_duration_for_plot='all', sign='both', zscore_for_plot=False, plot_hist=True):

    spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                    zscore=True, 
                                    pre_reward_duration=pre_reward_duration_for_sel, 
                                    reward_center=True, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(times=slice(-2, 5.7))
    max_time_df = get_time_of_max_min(spike_ds, plot=True)
    total_number_of_plot = 0
    if sign == 'max' or sign == 'both':
        selected_units_max = selected_unit_list_based_on_time_of_max_min(max_time_df, window, sign='max', plot=plot_hist)
        if plot_hist:
            total_number_of_plot += 1 + len(selected_units_max)
    if sign == 'min' or sign == 'both':
        selected_units_min = selected_unit_list_based_on_time_of_max_min(max_time_df, window, sign='min', plot=plot_hist)
        if plot_hist:
            total_number_of_plot += 1 + len(selected_units_min)
    
    spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                    zscore=zscore_for_plot, 
                                    pre_reward_duration=pre_reward_duration_for_plot, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    
    if sign == 'max' or sign == 'both':
        plot_unit(spike_ds, delay, selected_units_max, False, pre_reward_duration_for_plot, aditional_title_info=f'\nmax time between {window[0]} and {window[1]} for {pre_reward_duration_for_sel} prereward')
    if sign == 'min' or sign == 'both':
        plot_unit(spike_ds, delay, selected_units_min, False, pre_reward_duration_for_plot, aditional_title_info=f'\nmin time between {window[0]} and {window[1]} for {pre_reward_duration_for_sel} prereward')
    
    
def plot_individual_unit(data_set_mode, delay, zscore=False, convolved_spike=True, pre_reward_duration='all', reward_center=False, unit_list=None, plot_mean=True, ax_mean=None, label=None):
    spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                    convolved_spike=convolved_spike,
                                    zscore=zscore, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=reward_center, 
                                    delay=delay,
                                    compute_phase_lock=False,
                                    )
    if unit_list is None:
        unit_list = np.unique(spike_ds.individue)
    
    plot_unit(spike_ds, delay, unit_list, reward_center, pre_reward_duration, aditional_title_info=None)
    
def plot_all_unit(data_set_mode, delay, color, zscore=False, convolved_spike=True, pre_reward_duration='all', reward_center=False, unit_list=None, plot_mean=True, ax_mean=None, label=None, phase_lock=None, band=None, window=[0, 9]):
    
    spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                    convolved_spike=convolved_spike,
                                    zscore=zscore, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=reward_center, 
                                    delay=delay,
                                    )
    
    if unit_list is not None:
        spike_ds = spike_ds.sel(individue=unit_list)
    
    if phase_lock is not None:
        if phase_lock:
            spike_ds = spike_ds.sel(individue=spike_ds.Delta_locked)
        else:
            spike_ds = spike_ds.sel(individue=~spike_ds.Delta_locked)
    
    if convolved_spike:
        if reward_center:
            spike_ds = spike_ds.sel(times=slice(-2, 5.7))
        else:
            spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    
    # plot_unit(spike_ds, delay, spike_ds.individue.data, reward_center, pre_reward_duration, aditional_title_info=None)
    if ax_mean is None:
        fig_mean, ax_mean = plt.subplots()
    
    data_df = compute_metrics(spike_ds, 
                                        slice(window[0], window[1]),
                                        # slice(0, 0.5),
                                        label_dict={'label': label}, 
                                        shuffle=False,
                                        bootstrap_data=False)
    
    spike_mean = spike_ds.mean(dim='individue')
    spike_sem = spike_ds.reduce(sem, dim='individue')
    ax_mean.plot(spike_ds.times, spike_mean, label=label, color=color)
    ax_mean.fill_between(spike_ds.times,
                    spike_mean-spike_sem,
                    spike_mean+spike_sem,
                    color=color,
                    alpha=0.3)
    if zscore:
        ax_mean.set_ylabel('Zscored firing rate')
    else:
        ax_mean.set_ylabel('Firing rate (spikes/s)')
    ax_mean.set_xlabel('Time (s)')
    ax_mean.set_title('mean')
    add_band_to_plot(ax_mean, 
                      reward_centered=reward_center,
                      pre_reward_duration='all', 
                      delay='all',
                      plot_stim=True,
                      reward_style='line',
                      alpha=0.1)
    
    return data_df
  
if __name__ == "__main__":
    
    zscore = False
    reward_center = False
    fig_mean, ax_mean = plt.subplots()
    # fig_mean.suptitle(title)
    
    data_list = []
    palette_dict = {}
    for delay, pre_reward_duration, unit_list, title, color, locked in [
                                                            # ('Random Delay', 900, [41, 25, 100, 54, 15, 12, 16, 33, 1, 23, 59, 49, 39, 78, 58], '900 stim'),
                                                            # ('Random Delay', 400, [99, 45, 82, 105, 87, 3, 73, 68, 58, 19],'400 stim'),
                                                            # ('Fixed Delay', 'all',  [219, 198, 115, 186, 171, 152, 191, 162, 211, 153, 169],'Fixed stim'),
                                                            
                                                            # ('Random Delay', 900, [99, 45, 82, 51, 96, 50 ,97, 64, 35, 11, 44, 70, 3, 83, 26, 62, 106, 66, 95, 27, 42], '900 reward'),
                                                            # ('Random Delay', 400, [2, 65, 50, 97, 64, 35, 44, 36, 4, 23, 103, 52, 66, 95, 27, 28, 79, 39, 29],'400 reward'),
                                                            # ('Fixed Delay', 'all',  [144, 150, 164, 217, 175, 141, 145, 182, 130, 210, 181, 200, 143, 136, 148, 158, 129, 139, 179, 138],'Fixed reward'),
                                                            
                                                            # ('Random Delay', 900, [1, 3, 11, 12, 15, 16, 23, 25, 26, 27, 33, 35, 39, 41, 42, 44, 45, 49, 50, 51, 54, 58, 59, 62, 64, 66, 70, 78, 82, 83, 95, 96, 97, 99, 100, 106], '900 all'),
                                                            # ('Random Delay', 400,[2, 3, 4, 19, 23, 27, 28, 29, 35, 36, 39, 44, 45, 50, 52, 58, 64, 65, 66, 68, 73, 79, 82, 87, 95, 97, 99, 103, 105],'400 all'),
                                                            # ('Fixed Delay', 'all',  [133, 139, 145, 152, 153, 162, 166, 169, 171, 181, 186, 188, 191, 195, 198, 203, 206, 209, 211, 217, 219, 115, 125, 126],'Fixed cancellation of reward modulation'),
                                                            
                                                            # ('Random Delay', 900, [1, 3, 11, 12, 15, 16, 23, 25, 26, 27, 33, 35, 39, 41, 42, 44, 45, 49, 50, 51, 54, 58, 59, 62, 64, 66, 70, 78, 82, 83, 95, 96, 97, 99, 100, 106], '900 all'),
                                                            # ('Random Delay', 400, [1, 3, 11, 12, 15, 16, 23, 25, 26, 27, 33, 35, 39, 41, 42, 44, 45, 49, 50, 51, 54, 58, 59, 62, 64, 66, 70, 78, 82, 83, 95, 96, 97, 99, 100, 106],'400 all'),
                                                            
                                                            # ('Random Delay', 900,[2, 3, 4, 19, 23, 27, 28, 29, 35, 36, 39, 44, 45, 50, 52, 58, 64, 65, 66, 68, 73, 79, 82, 87, 95, 97, 99, 103, 105], '900 all'),
                                                            # ('Random Delay', 400,[2, 3, 4, 19, 23, 27, 28, 29, 35, 36, 39, 44, 45, 50, 52, 58, 64, 65, 66, 68, 73, 79, 82, 87, 95, 97, 99, 103, 105],'400 all'),
                                                            
                                                            # ('Random Delay', 900, None, '900 all'),
                                                            # ('Random Delay', 400, None,'400 all'),
                                                            
                                                            # ('Random Delay', 'all', None,'Variable locked', 'green'),
                                                            # ('Random Delay', 'all', 'not phase locked','Variable not locked'),
                                                            
                                                            ('Fixed Delay', 500, None,'Fixed locked', 'orange', True),
                                                            ('Fixed Delay', 500, None, 'Fixed not locked', 'grey', False),
                                                            
                                                            # ('Random Delay', 'all', None,'Variable locked', 'green', True),
                                                            # ('Random Delay', 'all', None, 'Variable not locked', 'grey', False),
                                                            
                                                            # ('Random Delay', 'all', [3, 12, 20, 31, 40, 42, 50, 57, 62, 63, 71, 83], 'Variable all'),
                                                            # ('Fixed Delay', 'all', None,'Fixed cancellation of reward modulation'),
                                                        ]:
    
        palette_dict[title] = color

        if locked is None:
            data_list.append(plot_all_unit('P0_first', 
                          delay, 
                          zscore=zscore, 
                          convolved_spike=True, 
                          pre_reward_duration=pre_reward_duration, 
                          reward_center=reward_center, 
                          unit_list=unit_list, 
                          label=title,
                          color=color,
                          plot_mean=True, 
                          ax_mean=ax_mean,
                          phase_lock=None))
        else:
            if locked:
                data_list.append(plot_all_unit('P0_first', 
                              delay, 
                              zscore=zscore, 
                              convolved_spike=True, 
                              pre_reward_duration=pre_reward_duration, 
                              reward_center=reward_center, 
                              unit_list=unit_list, 
                              label=title,
                              color=color,
                              plot_mean=True, 
                              ax_mean=ax_mean,
                              phase_lock=True))
            else:
                data_list.append(plot_all_unit('P0_first', 
                                  delay, 
                                  zscore=zscore, 
                                  convolved_spike=True, 
                                  pre_reward_duration=pre_reward_duration, 
                                  reward_center=reward_center, 
                                  unit_list=unit_list, 
                                  label=title,
                                  color=color,
                                  plot_mean=True, 
                                  ax_mean=ax_mean,
                                  phase_lock=False))
                
        # plot_individual_unit('P0_first', 
        #               delay, 
        #               zscore=zscore, 
        #               convolved_spike=True, 
        #               pre_reward_duration=pre_reward_duration, 
        #               reward_center=reward_center, 
        #               unit_list=unit_list, 
        #               plot_mean=True, 
        #               ax_mean=ax_mean,
        #               label='No Stim')
        
        # plot_all_unit('stim', 
        #               delay, 
        #               zscore=zscore, 
        #               convolved_spike=True, 
        #               pre_reward_duration=pre_reward_duration, 
        #               reward_center=reward_center, 
        #               unit_list=unit_list, 
        #               plot_mean=True,
        #               ax_mean=ax_mean,
        #               label='Stim')
        fig_mean.legend()
    
    data_df = pd.concat(data_list)
    
    
    fig, ax = plt.subplots()
    sns.boxplot(data=data_df,
                x='label', 
                y='mean',
                # hue='label', 
                ax=ax, 
                palette=palette_dict,
                )
    
    color_line_boxplot(ax, palette_dict)
  
    paired = False
    individu_label = None
    stats_func = 't_test'
        
    add_stats_on_boxplot(data_df,
                         ax,
                        'label',
                        'mean', 
                        individu_label=individu_label,  
                        stats_func=stats_func, 
                        paired=paired,
                        stats_disp_style='simple',
                        significant_only=False,
                        modify_title=True)
    
    
    move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=4, nb_of_row=2, change_lim_window=True)
