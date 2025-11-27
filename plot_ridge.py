# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 15:07:55 2025

@author: Pierre.LE-CABEC
"""

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
from scipy.stats import zscore, sem
import numpy as np
import pandas as pd

from core.extraction.ephy_data_extraction import extract_raw_sig, extract_oscillation, compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, color_line_boxplot, add_mean_median_boxplot
from core.processing.compute_metrics import compute_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

bootstrap_data = True

fig = plt.figure(figsize=(20, 13))
gs = GridSpec(4, 3, figure=fig)

edge_effect_padding = 0.2

for ax_indx, band in enumerate([
                                'Delta',
                                'Theta',
                                'Beta',
                                'Gamma'
                                ]):
    
    if ax_indx == 0:
        ax = fig.add_subplot(gs[ax_indx, :2])
        ref_ax = ax
    else:
        ax = fig.add_subplot(gs[ax_indx, :2], 
                             # sharex=ref_ax,
                             # sharey=ref_ax
                             )
    
        
    ax.set_title(band, loc='left', fontweight='bold')
    metric_df = pd.DataFrame()
    pallette_dict = {}
    for delay, color, protocol, pre_reward_duration, label in (
                                                            # ('Random Delay', 'green', 'P0_first', 'all', 'Variable Delay'),
                                                            # ('Random Delay', 'green', 'P0_first', 900, 'Variable Delay (900)'),
                                                            ('Random Delay', 'Blue', 'P0_first', 400, 'Variable Delay (400)'),
                                                            ('Fixed Delay', 'orange', 'P0_first', 500, 'Fixed Delay')):
        
        
        oscillation_amplitude_ds = compute_ephy_data(data_set_mode=protocol, 
                                                         delay=delay, 
                                                         band=band, 
                                                         data_type='oscillation_amplitude', 
                                                         reward_center=False, 
                                                         pre_reward_duration=pre_reward_duration)
        
        # oscillation_amplitude_ds = oscillation_amplitude_ds.sel(individue=['6928', '6402', '174', '6456', '6924'])
        # fig.suptitle('No anticipation: 6928, 6402, 174, 6456, 6924')
        oscillation_amplitude_ds = oscillation_amplitude_ds.sel(individue=['6401', '6457', '6409', '173'])
        fig.suptitle('Anticipation: 6401, 6457, 6409, 173')
        
        if band == 'Gamma':
            try:
                oscillation_amplitude_ds = oscillation_amplitude_ds.drop_sel(individue='6402') #This is done because 6402 is an outlier (only one having a big Gamma response after reward)
            except:
                pass
            
        oscillation_amplitude_ds = oscillation_amplitude_ds*1000000
        if edge_effect_padding > 0:
            oscillation_amplitude_ds = oscillation_amplitude_ds.sel(times=slice(edge_effect_padding, 9-edge_effect_padding))
            ax.set_ylabel('Amplitude (µV)')
        else:
            ax.set_ylabel('Amplitude (µV)')
        ax.set_xlabel('Time (s)')
            
        mean_oscillation_amplitude_ds = oscillation_amplitude_ds.mean(dim='individue')
        sem_oscillation_amplitude_ds = oscillation_amplitude_ds.reduce(sem, dim='individue')
        
        ax.plot(mean_oscillation_amplitude_ds.times, mean_oscillation_amplitude_ds, color=color, label=label)
        ax.fill_between(mean_oscillation_amplitude_ds.times, 
                        mean_oscillation_amplitude_ds-sem_oscillation_amplitude_ds,
                        mean_oscillation_amplitude_ds+sem_oscillation_amplitude_ds,
                        alpha=0.3, color=color
                        )
        
        add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay='all', alpha=0.05)
        
        current_metric_df = compute_metrics(oscillation_amplitude_ds, 
                                    slice(0.2, 2.4), 
                                    label_dict={'label': label}, 
                                    bootstrap_data=bootstrap_data)
        
        metric_df = pd.concat([metric_df, current_metric_df])
        
        pallette_dict[label] = color
        # ax.set_ylim([100, 600])
        
    hue_order = ['Variable', 'Fixed']
    ax = fig.add_subplot(gs[ax_indx, 2])
    sns.boxplot(data=metric_df, x='label', y='slope', palette=pallette_dict, ax=ax, hue_order=hue_order)
    color_line_boxplot(ax, pallette_dict)
    ax.axhline(0, color='k', linestyle='--')
    ax.set_ylabel('Slope(µV/s)\n(0.2 to 2.4s)')
    add_mean_median_boxplot(ax, metric_df, 'label', 'slope', palette_dict=pallette_dict, text_color='k', display_line=False, display_mean=False)
    
    
    # default_color_list = plt.rcParams['axes.prop_cycle'].by_key()['color']
    # for indx, (new_id, current_metric_df) in enumerate(metric_df.groupby(['individue'])):
    #     individual_point = [float(current_metric_df[current_metric_df['label'] == label]['slope'].iloc[0]) for label in hue_order if (current_metric_df['label'] == label).any()]
    #     if indx >= len(default_color_list):
    #         indx = indx - (len(default_color_list)*(indx// len(default_color_list)))
    #     color = default_color_list[indx]
    #     # ax_box.scatter(range(len(individual_point)), individual_point, color=color, zorder=5, label=new_id[0])
    #     ax.plot(range(len(individual_point)), individual_point, color=color, zorder=6, label=new_id[0])
    
    if bootstrap_data:
        paired = False
        stats_func = 'effect_size'
    else:
        paired = True
        stats_func = 't_test'
    
    add_stats_on_boxplot(metric_df,
                             ax,  
                             'label',
                             'slope', 
                             individu_label='individue',  
                             stats_func=stats_func, 
                             paired=paired,
                             stats_disp_style='simple',
                             significant_only=False,
                             modify_title=False,
                             text_yposition_modifyer=0.05
                             )

            
        

fig.tight_layout()