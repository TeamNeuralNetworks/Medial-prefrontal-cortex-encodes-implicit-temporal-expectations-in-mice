# -*- coding: utf-8 -*-
"""
Created on Mon Aug 26 11:35:43 2024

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

def plot_fig3(ephy_files_path, 
              zscore_mean_oscillation=False, 
              edge_effect_padding=None, 
              same_ylim=False, 
              bootstrap_data=False, 
              stats=True, display_mean_median = True, save_path=None):
    
    if edge_effect_padding is None:
        edge_effect_padding = 0
    
    fig = plt.figure(figsize=(20, 13))
    # Define a 3x2 grid using GridSpec
    gs = GridSpec(4, 4, figure=fig)
    
    fig.suptitle('Fig 3', fontweight='bold')
    
    
    #################################################
    #################### COLUMN 1 ###################
    band = 'Theta'
    raw_sig, map_times, _ = extract_raw_sig(ephy_files_path, 'raw')
    ax1 = fig.add_subplot(gs[0, 0])
    # ax1.set_title('A. Raw signal (Mouse 6456 trial 57)')
    ax1.set_title('Ai.', loc='left', fontweight='bold')
    ax1.set_ylabel('Amplitude (mV)')
    ax1.set_xlabel('Time (s)')
    ax1.plot(map_times, raw_sig[:, 0]*1000, color='green')
    add_band_to_plot(ax1, reward_centered=False, pre_reward_duration=400, delay="Random Delay")
    
    oscillation_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
                                                     delay='Random Delay', 
                                                     band='LFP', 
                                                     data_type='raw_sig', 
                                                     reward_center=True, 
                                                     pre_reward_duration='all')
                                                 
    raw_sig, map_times, _ = extract_raw_sig(ephy_files_path, band)
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_title('Aii.', loc='left', fontweight='bold')
    # ax2.set_title('Filtered signal (Delta 1.5-4Hz, mouse 6456 trial 57)')
    ax2.set_ylabel('Amplitude (mV)')
    ax2.set_xlabel('Time (s)')
    ax2.plot(map_times, np.median(raw_sig, axis=1)*1000, color='green')
    add_band_to_plot(ax2, reward_centered=False, pre_reward_duration=400, delay="Random Delay")

    amplitude_map , map_times, _, freqs = extract_oscillation(ephy_files_path, band)
    median_amplitude_map = np.median(amplitude_map, axis=2)*1000
    ax3 = fig.add_subplot(gs[2, 0])
    time_freq_plot = ax3.pcolormesh(map_times, freqs, median_amplitude_map.T, shading='gouraud', cmap='viridis')
    fig.colorbar(time_freq_plot, ax=ax3, label='Amplitude (mV)', orientation='horizontal', shrink=0.8, aspect=50, pad=0.25)
    ax3.set_ylabel('Frequency (Hz)')
    ax3.set_xlabel('Time (s)')
    # ax3.set_title('Time-Frequency Plot (Delta 1.5-4Hz, mouse 6456 trial 57)')
    ax3.set_title('Aiii.', loc='left', fontweight='bold')
    add_band_to_plot(ax3, reward_centered=False, pre_reward_duration=400, delay="Random Delay")
    
    amplitude_map , map_times, _, freqs = extract_oscillation(ephy_files_path, band)
    median_amplitude_map = np.median(amplitude_map, axis=2)*1000
    mean_amplitude_map = np.median(median_amplitude_map, axis=1)
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.plot(map_times, mean_amplitude_map, color='green')
    ax4.set_ylabel('Amplitude (mV)')
    ax4.set_xlabel('Time (s)')
    # ax4.set_title('Delta mean amplitude (mouse 6456 trial 57)')
    ax4.set_title('Aiv.', loc='left', fontweight='bold')
    add_band_to_plot(ax4, reward_centered=False, pre_reward_duration=400, delay="Random Delay")
    
    #################################################
    ################## COLUMN 2/3/4 #################
    ax_amplitude_list = []
    ylim_amplitude = [None, None]
    
    ax_slope_list = []
    ylim_slope= [None, None]
    
    ax_kuramoto_list = []
    ylim_kuramoto= [None, None]
    for ax_indx, (band, title) in enumerate([('Delta', 'i.'), ('Theta', 'ii.'), ('Beta', 'iii.'), ('Gamma', 'iv.')]):
        ################## COLUMN 2 #################
        ax = fig.add_subplot(gs[ax_indx, 1])
        ax.set_title(f'B{title}', loc='left', fontweight='bold')
        ax_amplitude_list.append(ax)
        oscillation_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
                                                         delay='Random Delay', 
                                                         band=band, 
                                                         data_type='oscillation_amplitude', 
                                                         reward_center=False, 
                                                         pre_reward_duration='all')
        if band == 'Gamma':
            oscillation_amplitude_ds = oscillation_amplitude_ds.drop_sel(individue='6402') #This is done because 6402 is an outlier (only one having a big Gamma response after reward)
            
        oscillation_amplitude_ds = oscillation_amplitude_ds*1000000
        if edge_effect_padding > 0:
            oscillation_amplitude_ds = oscillation_amplitude_ds.sel(times=slice(edge_effect_padding, 9-edge_effect_padding))
        if zscore_mean_oscillation:
            oscillation_amplitude_ds = oscillation_amplitude_ds.reduce(zscore, dim='times')
            ax.set_ylabel('Zscored amplitude')
        else:
            ax.set_ylabel('Amplitude (µV)')
            
        mean_oscillation_amplitude_ds = oscillation_amplitude_ds.mean(dim='individue')
        sem_oscillation_amplitude_ds = oscillation_amplitude_ds.reduce(sem, dim='individue')
        
        ax.plot(mean_oscillation_amplitude_ds.times, mean_oscillation_amplitude_ds, color='green')
        ax.fill_between(mean_oscillation_amplitude_ds.times, 
                        mean_oscillation_amplitude_ds-sem_oscillation_amplitude_ds,
                        mean_oscillation_amplitude_ds+sem_oscillation_amplitude_ds,
                        alpha=0.3, color='green'
                        )
        
        # title = f'{band} mean amplitude of all mice ({band_param[band]["freq_low"]}-{band_param[band]["freq_high"]}Hz)'
        # if ax_indx == 0:
        
        ax.set_xlabel('Time (s)')
        add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay="Random Delay")
        
        if ylim_amplitude[0] is None or ax.get_ylim()[0] < ylim_amplitude[0]:
            ylim_amplitude[0] = ax.get_ylim()[0]
        if ylim_amplitude[1] is None or ax.get_ylim()[1] > ylim_amplitude[1]:
            ylim_amplitude[1] = ax.get_ylim()[1]
        
        ################## COLUMN 3 #################
        ax = fig.add_subplot(gs[ax_indx, 2])
        ax_slope_list.append(ax)
        pallette_dict = {"Not Shuffle": 'green', 'Shuffle': 'grey'}
        
        metric_df = compute_metrics(oscillation_amplitude_ds, 
                                    slice(edge_effect_padding, 2.4), 
                                    label_dict={'Shuffle': 'Not Shuffle'}, 
                                    bootstrap_data=bootstrap_data)
        
        shuffle_oscillation_amplitude_ds = compute_ephy_data(data_set_mode='P0_first', 
                                                         delay='Random Delay', 
                                                         band=band, 
                                                         data_type='oscillation_amplitude', 
                                                         reward_center=False, 
                                                         pre_reward_duration='all',
                                                         shuffle_window=[edge_effect_padding, 2.4],)
        
        shuffle_oscillation_amplitude_ds = shuffle_oscillation_amplitude_ds*1000000
        metric_df = pd.concat([metric_df, 
                               compute_metrics(shuffle_oscillation_amplitude_ds, 
                                               slice(edge_effect_padding, 2.4), 
                                               label_dict={'Shuffle': 'Shuffle'}, 
                                               bootstrap_data=bootstrap_data)
                               ])
        sns.boxplot(data=metric_df, x='Shuffle', y='slope', hue='Shuffle', ax=ax, palette=pallette_dict)
        color_line_boxplot(ax, pallette_dict)
        ax.axhline(0, color='k', linestyle='--')
        if display_mean_median:
            add_mean_median_boxplot(ax, metric_df, 'Shuffle', 'slope', pallette_dict, text_color='k', display_line=False, display_median=False)
        
        if bootstrap_data:
            paired = False
            stats_func = 'effect_size'
        else:
            paired = True
            stats_func = 't_test'
        
        if stats:
            add_stats_on_boxplot(metric_df,
                                     ax,  
                                     'Shuffle',
                                     'slope', 
                                     individu_label='individue',  
                                     stats_func=stats_func, 
                                     paired=paired,
                                     stats_disp_style='simple',
                                     significant_only=False,
                                     modify_title=False,
                                     text_yposition_modifyer=0.05
                                     )
        
        # title = f' Slope of {band} amplitude from {edge_effect_padding} to 2.4s'
        # if ax_indx == 0:
        #     title = f'C{title}'
        # if bootstrap_data:
        #     title = f'{title}\n(Bootstraped data)'
        ax.set_title(f'C{title}', loc='left', fontweight='bold')
        if zscore_mean_oscillation:
            unit = '(zscored amplitude/s)'
        else:
            unit = '(µV/s)'
            
        ax.set_ylabel(f'Slope {unit}')
        
        if ylim_slope[0] is None or ax.get_ylim()[0] < ylim_slope[0]:
            ylim_slope[0] = ax.get_ylim()[0]
        if ylim_slope[1] is None or ax.get_ylim()[1] > ylim_slope[1]:
            ylim_slope[1] = ax.get_ylim()[1]
        
        ################## COLUMN 4 #################
        ax = fig.add_subplot(gs[ax_indx, 3])
        ax_kuramoto_list.append(ax)
        kuramoto_ds = compute_ephy_data(data_set_mode='P0_first', 
                                        delay='Random Delay', 
                                        band=band, 
                                        data_type='kuramoto', 
                                        reward_center=True, 
                                        pre_reward_duration='all')
        
        mean_kuramoto_ds = kuramoto_ds.mean(dim='individue')
        sem_kuramoto_ds = kuramoto_ds.reduce(sem, dim='individue')
        
        ax.plot(mean_kuramoto_ds.times, mean_kuramoto_ds, color='green')
        ax.fill_between(mean_kuramoto_ds.times, 
                        mean_kuramoto_ds-sem_kuramoto_ds,
                        mean_kuramoto_ds+sem_kuramoto_ds,
                        alpha=0.3, color='green'
                        )
        
        # title = f'{band} mean kuramoto index of all mice ({band_param[band]["freq_low"]}-{band_param[band]["freq_high"]}Hz)'
        # if ax_indx == 0:
        #     title = f'D{title}'
        ax.set_title(f'D{title}', loc='left', fontweight='bold')
        ax.set_xlabel('Time (s)')
        add_band_to_plot(ax, reward_centered=True, pre_reward_duration='all', delay="Random Delay")
        
        if ylim_kuramoto[0] is None or ax.get_ylim()[0] < ylim_kuramoto[0]:
            ylim_kuramoto[0] = ax.get_ylim()[0]
        if ylim_kuramoto[1] is None or ax.get_ylim()[1] > ylim_kuramoto[1]:
            ylim_kuramoto[1] = ax.get_ylim()[1]
        
        
    if same_ylim:
        for ax in ax_amplitude_list:
            ax.set_ylim(ylim_amplitude)
        
        for ax in ax_slope_list:
            ax.set_ylim(ylim_slope)
    
    for ax in ax_kuramoto_list:
        ax.set_ylim(ylim_kuramoto)
            
    #################################################
    #################### COLUMN 4 ###################
    
    
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path)

if __name__ == "__main__":
    save_path = 'D:\PaperFede\Figures\Fig3.pdf'
    plot_fig3(r'D:/PaperFede/raw_data/Ephy/Group 17/6456 (CM16-Buz - Female)/Random Delay/P0/No Stim/2021-03-13T11-25-54McsRecording_1600um_6456_ER_P0.rbf', 
              zscore_mean_oscillation=False, 
              display_mean_median=False,
              edge_effect_padding=0.2, 
              same_ylim=False,
              bootstrap_data=True,
              stats=True,
              save_path=save_path)
    