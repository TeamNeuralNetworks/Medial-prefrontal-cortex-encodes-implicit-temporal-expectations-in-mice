# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 15:51:53 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from scipy.stats import sem
from scipy.signal import decimate
import pandas as pd
import seaborn as sns
import xarray as xr
from scipy.stats import ks_2samp
import pingouin as pg

from core.extraction.ephy_data_extraction import compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, PlottingToolboxGUI
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics, permutation_stats
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
import numpy as np


subsample = 100
metric = 'max'
reward_center=True
sliding_mean_size = 0
fig = plt.figure(figsize=(12, 12), constrained_layout=True)
gs  = fig.add_gridspec(
    nrows=4, ncols=2,
)
ax_list = []
for ax_indx, band in enumerate([
                                'Delta', 
                                'Theta', 
                                'Beta', 
                                'Gamma'
                                ]):
    
    
    
    for _, condition_lol in enumerate([
                                            # [
                                            # ('Random Delay', 400, 'pre_stim', 'Blue', 'No Stim 400', None, False), 
                                            # ('Random Delay', 400, 'stim', 'brown', 'Stim 400', None, False), 
                                            # # ('Random Delay', 400, 'post_stim', 'black', 'Post stim 400', None, False), 
                                            # ],
                                            
                                            # [
                                            # ('Random Delay', 900, 'pre_stim', 'green', 'no Stim 900', None, False), 
                                            # ('Random Delay', 900, 'stim', 'red', 'Stim 900', None, False), 
                                            # # ('Random Delay', 900, 'post_stim', 'black', 'Post stim 900', None, False), 
                                            # ],
                                                                    
                                            # [
                                            # ('Fixed Delay', 500, 'pre_stim', 'orange', 'Fixed', None, False),
                                            # ('Fixed Delay', 500, 'stim', 'purple', 'Fixed Stim', None, False),
                                            # # ('Fixed Delay', 500, 'post_stim', 'black', 'Fixed post Stim', None, False),
                                            # ]
                                            
                                            # [
                                            # ('Random Delay', 'all', 'P0_first', 'green', 'Random delay', None, False), 
                                            # # ('Random Delay', 400, 'P0_first', 'Blue', 'Random 400', None, False), 
                                            # # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None, False), 
                                            # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None, False),
                                            # ],
                                            
                                            [
                                            ('Random Delay', 'all', 'P0_first', 'green', 'Random delay', None, False), 
                                            ('Fixed Delay', 'all', 'P0_first', 'orange', 'Fixed delay', None, False), 
                                            ],
                                            
                                            # [
                                            # ('Random Delay', 'all', 'P0_first', 'green', 'Random delay', None, False), 
                                            # ('Random Delay', 'all', 'P0_first', 'grey', 'Random delay shuffle', None, True), 
                                            # # ('Random Delay', 400, 'P0_first', 'Blue', 'Random 400', None, False), 
                                            # # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None, False), 
                                            # # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None, False),
                                            # ],
                                            
                                            # [
                                            # ('Fixed Delay', 'all', 'P0_first', 'orange', 'Fixed delay', None, False), 
                                            # ('Fixed Delay', 'all', 'P0_first', 'grey', 'Fixed delay shuffle', None, True), 
                                            # # ('Random Delay', 400, 'P0_first', 'Blue', 'Random 400', None, False), 
                                            # # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None, False), 
                                            # # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None, False),
                                            # ]
                                            
                                            ]):
        value = []
        data_df = pd.DataFrame()
        palette_dict = {}
        ax_line = fig.add_subplot(gs[ax_indx, :2])
        # ax_boxplot = fig.add_subplot(gs[ax_indx, 2])
        delay_list = []
        pre_reward_duration_list = []
        for (delay, pre_reward_duration, data_set_mode, color, label, trial_subset, shuffle) in condition_lol:
            delay_list.append(delay)
            pre_reward_duration_list.append(pre_reward_duration)
            palette_dict[label] = color
            if reward_center:
                reward_time = 0
            else:
                reward_time = 2+(pre_reward_duration/1000)
            
            if shuffle:
                shuffle_window = [-3, 6.5]
            else:
                shuffle_window = None
            kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                            delay=delay, 
                                            band=band, 
                                            data_type='kuramoto', 
                                            reward_center=reward_center, 
                                            pre_reward_duration=pre_reward_duration,
                                            shuffle_window=shuffle_window,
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
            value.append(kuramoto_ds)
            data_df = pd.concat([data_df, 
                                    compute_metrics(kuramoto_ds, 
                                                    slice(reward_time, reward_time+0.15),
                                                    # slice(0, 0.5),
                                                    label_dict={'label': label}, 
                                                    bootstrap_data=False)])
    
            kuramoto_mean = kuramoto_ds.mean(dim='individue')
            kuramoto_sem = kuramoto_ds.reduce(sem, dim='individue')
            
            if sliding_mean_size > 0 and sliding_mean_size is not None:
                kuramoto_mean = sliding_mean(kuramoto_mean, int(sliding_mean_size/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_mean)]
                kuramoto_sem = sliding_mean(kuramoto_sem, int(sliding_mean_size/(1/kuramoto_ds.sampling_rate)))[:len(kuramoto_sem)]
            
            ax_line.plot(kuramoto_ds.times, kuramoto_mean, label=label, color=color, linewidth=2)
            ax_line.fill_between(kuramoto_ds.times,
                            kuramoto_mean-kuramoto_sem,
                            kuramoto_mean+kuramoto_sem, 
                            color=color,
                            alpha=0.2)
            
        add_band_to_plot(ax_line, 
                         reward_center, 
                         pre_reward_duration='all' if len(set(pre_reward_duration_list)) > 1 else pre_reward_duration_list[0],
                         delay='all' if len(set(delay_list)) > 1 else delay_list[0], 
                         plot_cues=False, 
                         plot_stim=False, 
                         alpha=0.2, 
                         reward_style='span')
        
        ax_line.set_title(f'ITPC {band}')
        ax_line.legend()
        ax_line.set_ylim(0, 0.5)
        # ax_line.set_xlim(-1, 1)
        
        # current_data_list = []
        # mean_value = []
        # std_value = []
        # for current_ds in value:
        #     current_data = current_ds.sel(times=slice(-1, 1))
        #     mean_value.append(current_data.mean())
        #     std_value.append(current_data.std())
        #     current_data = current_data.to_dataframe().reset_index()
        #     current_data['data'] = current_data[current_ds.name]
        #     current_data['label'] = [current_ds.name]*len(current_data)
        #     current_data = current_data.drop(columns=[current_ds.name])
        #     current_data_list.append(current_data)
        
        # current_data = pd.concat(current_data_list)
        # aov = pg.rm_anova(
        #         data=current_data,
        #         dv='data',                    # dependent variable
        #         within=['times', 'label'], # e.g., ['time_bin', 'condition']
        #         subject='individue',            # participant ID column
        #         detailed=True
        #     )
        

        
        # w_inter = current_data.pivot_table(
        #     index='individue',
        #     columns=['times', 'label'],
        #     values='data'
        # )
        
        # spher_inter = pg.sphericity(w_inter)
        # if spher_inter.pval < 0.05:
        #     pval_to_use  ='p-GG-corr'
        # else:
        #     pval_to_use = 'p-unc'
            
        # # if aov['p-unc'][1] < (0.05) or aov[pval_to_use][2] < (0.05):
        # ax_line.set_title(f"{aov['F'][1]} {aov['p-unc'][1]}; {aov['F'][2]} {aov[pval_to_use][2]}")
        #     # ax_line.set_title(f"{float(mean_value[0])} {float(std_value[0])}; {float(mean_value[1])} {float(std_value[1])}")
        stat, p = ks_2samp(value[0].sel(times=slice(0, 0.15)).mean(dim='individue').cumsum(), value[1].sel(times=slice(0, 0.15)).mean(dim='individue').cumsum())
        if p < 0.05:
            ax_line.set_title(f"{p} {value[0].sel(times=slice(0, 0.15)).mean(dim='times').mean(dim='individue')} {value[0].sel(times=slice(0, 0.15)).mean(dim='times').std(dim='individue')} {value[1].sel(times=slice(0, 0.15)).mean(dim='times').mean(dim='individue')} {value[1].sel(times=slice(0, 0.15)).mean(dim='times').std(dim='individue')}")
            
        # sns.boxplot(data=data_df,
        #             x='label', 
        #             y=metric,
        #             # hue='label', 
        #             ax=ax_boxplot, 
        #             palette=palette_dict,
        #             )
        
        # color_line_boxplot(ax_boxplot, palette_dict)
        
    
        # add_stats_on_boxplot(data_df,
        #                      ax_boxplot,
        #                     'label',
        #                     metric, 
        #                     individu_label='individue',  
        #                     stats_func='t_test', 
        #                     paired=True,
        #                     stats_disp_style='simple',
        #                     significant_only=False,
        #                     modify_title=True)
        
        # result_dict = permutation_stats(value[1], value[0])
        # for indx, cluster_pvals in enumerate(result_dict['cluster_pvals']):
        #     if cluster_pvals <= 0.05:
        #         time_indx = result_dict['clusters'][indx]
        #         ax_line.axvspan(kuramoto_ds.times[result_dict['clusters'][indx][0]], kuramoto_ds.times[result_dict['clusters'][indx][1]], color='k', alpha=0.2)
    
