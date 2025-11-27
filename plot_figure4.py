# -*- coding: utf-8 -*-
"""
Created on Wed Aug 28 13:55:12 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import seaborn as sns
import pandas as pd
from scipy.stats import sem
import numpy as np
import math

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import  color_line_boxplot, add_mean_median_boxplot, add_band_to_plot, get_plot_number_as_letter, sliding_mean
from core.structure.Expe_parameters import unit_summary_path
from core.processing.compute_metrics import compute_dimension_reduction, correlate_unit_with_PC, get_phased_lock_neuron_df


save_path = 'D:\PaperFede\Figures\Fig4.pdf'
save_path = None
min_unit_per_cluster = 1
convolved_spike = True
zscore = False

n_components = 6
clustering_method = 'pearson_corr' #PCA_weight, pearson_corr

display_mean_median = False
share_ylim = False

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
 

cluster_unit_id_df = pd.DataFrame()


for delay, pre_reward_duration, color, intresting_unit_list in [
                                            # ('Random Delay', 400, 'green', [72, 50, 56, 42, 46]), 
                                            # ('Random Delay', 900, 'blue', [72, 50, 56, 42, 46]), 
                                            # ('Random Delay', 'all', 'green', [72, 50, 56, 42, 46]), 
                                            ('Fixed Delay', 500,  'orange', [126, 202, 164, 157, 203])
                                            ]:
    
    
    fig = plt.figure(figsize=(20, 13))
    gs = GridSpec(6, 6, figure=fig)
    
    fig.suptitle('Fig 4.', fontweight='bold')
    mouse_list = ['6928', '6402', '174', '6456', '6924', '6401', '6457', '6409', '173']
    fig.suptitle('all mice')
    
    # mouse_list = ['6928', '6402', '174', '6456', '6924']
    # fig.suptitle('no anticipation: 6928, 6402, 174, 6456, 6924')
    
    # mouse_list = ['6401', '6457', '6409', '173']
    # fig.suptitle('Anticipation: 6401, 6457, 6409, 173')
   
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                    bins_size_s=0.05, 
                                    convolved_spike=convolved_spike, 
                                    zscore=zscore, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    mean_spike_ds = spike_ds.mean(dim='times')
    mean_spike_ds = mean_spike_ds.sel(individue=[ind for ind in pyramidal if ind in mean_spike_ds.individue.values]) #selecting only pyramidal cell
    
    pourcentage_locked_df, mean_firing_df = get_phased_lock_neuron_df(mean_spike_ds, additional_label_dict={'delay': delay})
       
    ax = fig.add_subplot(gs[:2, 0])
    ax.set_title('Ai.', loc='left', fontweight='bold')
    sns.barplot(pourcentage_locked_df, x='band', y='pourcenage', ax=ax, color=color)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for p in ax.patches:
        ax.annotate(format(p.get_height(), '.2f'),  # Format the height with two decimals
                    (p.get_x() + p.get_width() / 2., p.get_height()),  # Position the annotation
                    ha = 'center', va = 'center',  # Align center
                    xytext = (0, 9),  # Distance from bar to label
                    textcoords = 'offset points') 
    
    palette_dict = {'locked': color, 'not locked': 'grey'}
    for ax_indx, (band, title) in enumerate([('Delta', 'Aii.'), ('Theta', 'Aiii.'), ('Beta', 'Aiv.'), ('Gamma', 'Av.')]):
        ax_indx += 1
        ax = fig.add_subplot(gs[:2, ax_indx])
        current_mean_firing_df = mean_firing_df[mean_firing_df['band'] == band]
        
        sns.boxplot(current_mean_firing_df, x='locked', y='firing_rate', hue='locked', ax=ax, palette=palette_dict)
        add_stats_on_boxplot(current_mean_firing_df,
                            ax,  
                            x_label='locked',
                            y_label='firing_rate', 
                            stats_func='t_test', 
                            paired=False,
                            stats_disp_style='full',
                            modify_title=False,
                            significant_only=False)
        
        fig_spike_plot, ax_spike_plot = plt.subplots()
        fig.suptitle(f'{delay} {band}')
        current_spike_ds = spike_ds.sel(individue=spike_ds.coords[f"{band}_locked"])
        current_spike_ds_mean = current_spike_ds.mean(dim='individue')
        current_spike_ds_sem = current_spike_ds.reduce(sem, dim='individue')
        ax_spike_plot.plot(current_spike_ds_mean.times, current_spike_ds_mean, label=f'{band} locked')
        ax_spike_plot.fill_between(current_spike_ds_mean.times, 
                         current_spike_ds_mean-current_spike_ds_sem,
                         current_spike_ds_mean+current_spike_ds_sem,
                         alpha=0.2)
        
        current_spike_ds = spike_ds.sel(individue=~spike_ds.coords[f"{band}_locked"])
        current_spike_ds_mean = current_spike_ds.mean(dim='individue')
        current_spike_ds_sem = current_spike_ds.reduce(sem, dim='individue')
        ax_spike_plot.plot(current_spike_ds_mean.times, current_spike_ds_mean, label=f'{band} locked')
        ax_spike_plot.fill_between(current_spike_ds_mean.times, 
                         current_spike_ds_mean-current_spike_ds_sem,
                         current_spike_ds_mean+current_spike_ds_sem,
                         alpha=0.2)
        ax_spike_plot.legend()
        add_band_to_plot(ax_spike_plot, reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay)
        
        if display_mean_median:
            add_mean_median_boxplot(ax, current_mean_firing_df, 'locked', 'firing_rate', palette_dict=palette_dict, display_line=False)
        
        color_line_boxplot(ax, palette_dict)
        
        ax.set_xlabel('')
        
        ax.set_title(title, loc='left', fontweight='bold')
        if ax_indx > 1:
            ax.spines['left'].set_visible(False)
            ax.tick_params(left=False)
            ax.set_ylabel('')
            ax.set_yticklabels([])
    
    spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                    convolved_spike=True,
                                    zscore=False, 
                                    pre_reward_duration=pre_reward_duration, 
                                    reward_center=False, 
                                    delay=delay,
                                    )
    
    spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
    
    ax = fig.add_subplot(gs[2, 0])
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
    
    
    
    ax.set_ylabel('Firing rate (spikes/s)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Bi.', loc='left', fontweight='bold')
    mean_firing = spike_ds.mean(dim='individue')
    sem_firing = spike_ds.reduce(sem, dim='individue')
    ax.plot(spike_ds.times, mean_firing, color=color)
    ax.fill_between(spike_ds.times, 
                    mean_firing-sem_firing,
                    mean_firing+sem_firing,
                    alpha=0.3, color=color
                    )
    add_band_to_plot(ax, 
                      reward_centered=False,
                      pre_reward_duration='all', 
                      delay=delay,)
    
    # for ax_indx, unit in enumerate(intresting_unit_list):
    #     ax_indx += 1
    #     ax = fig.add_subplot(gs[2, ax_indx])
    #     current_spike_ds = spike_ds.sel(individue=unit)
        
    #     ax.set_ylabel('Firing rate (spikes/s)')
    #     ax.set_xlabel('Time (s)')
    #     ax.set_title(f'B{get_plot_number_as_letter(ax_indx)}', loc='left', fontweight='bold')
    #     ax.plot(current_spike_ds.times, current_spike_ds, color=color)
    #     add_band_to_plot(ax, 
    #                       reward_centered=False,
    #                     pre_reward_duration='all', 
    #                     delay=delay,)
    
    spike_to_display_ds = spike_ds.sel(times=slice(0.25, 8.8))
    croped_spike_ds = spike_ds.sel(times=slice(0.25, 4))
    principal_components, ExpVar, weights= compute_dimension_reduction(croped_spike_ds, rotate_data=True, n_components=None)
    
    explain_variance_threshold = 0.95
    elbow = np.cumsum(ExpVar['explained_variance'])
    fig_pca, axes_pca = plt.subplots(2, math.ceil((len(elbow[elbow <= explain_variance_threshold])+1)/2), figsize=(16, 8))
    axes_pca = axes_pca.flatten()
    fig_pca.suptitle(f'PCA summary for {pre_reward_duration}ms')
    axes_pca[0].set_title('Elbow_plot')
    axes_pca[0].plot(ExpVar['component'], elbow)
    axes_pca[0].axhline(explain_variance_threshold)
    axes_pca[0].set_ylabel('Variance explained')
    axes_pca[0].set_xlabel('Principal component')
    for pc_index in range(len(elbow[elbow <= explain_variance_threshold])):
        axes_pca[pc_index+1].set_title(f'PC{pc_index+1}. {round(ExpVar["explained_variance"].iloc[pc_index]*100, 1)}% explained variance')
        axes_pca[pc_index+1].plot(croped_spike_ds.times, principal_components[:, pc_index])
        add_band_to_plot(axes_pca[pc_index+1], reward_centered=False, pre_reward_duration=pre_reward_duration, delay=delay)
        # axes_pca[pc_index+1].set_xlim(0.2, 9)
        axes_pca[pc_index+1].set_xlabel('Time (s)')
        axes_pca[pc_index+1].set_ylabel('PC')
    fig_pca.tight_layout()
    
    print(ExpVar['explained_variance'].sum())
    if clustering_method == "pearson_corr":
        cluster_df = correlate_unit_with_PC(principal_components, n_components, croped_spike_ds, method='pearson_corr')
    if clustering_method == "PCA_weight":
        cluster_df = correlate_unit_with_PC(weights, n_components, croped_spike_ds, method='PCA_weight')
    cluster_df['delay'] = delay
    cluster_df.to_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{delay}_{pre_reward_duration}_{clustering_method}.xlsx', index=False)
    
    # ######################################################
    # ############### display with zscore ##################
    # spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
    #                                 convolved_spike=True,
    #                                 zscore=True, 
    #                                 pre_reward_duration=pre_reward_duration, 
    #                                 reward_center=False, 
    #                                 delay=delay,
    #                                 )
    # spike_to_display_ds = spike_ds.sel(times=slice(0.25, 8.8))
    # ######################################################
    
    PC_ylim = [0, 0]
    pc_axes = []
    
    neuron_ylim = [0, 0]
    neuron_axes = []
    
    for indx in range(n_components):
        ax = fig.add_subplot(gs[3, indx])
        # ax.set_title(f'PC{indx+1}\n({round(ExpVar.loc[indx, "explained_variance"]*100, 2)}% expl var)')
        ax.set_title(f'{chr(indx + 65 + 2)}i.', loc='left', fontweight='bold')
        ax.plot(croped_spike_ds.times, principal_components[:, indx], color=color)
        add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay=delay)
        ax.set_xlim(0.2, 9)
        ax.set_xlabel('Time (s)')
        
        pc_axes.append(ax)
        if PC_ylim[0] is None or ax.get_ylim()[0] < PC_ylim[0]:
            PC_ylim[0] = ax.get_ylim()[0]
        if PC_ylim[1] is None or ax.get_ylim()[1] > PC_ylim[1]:
            PC_ylim[1] = ax.get_ylim()[1]
        
        if clustering_method == "pearson_corr":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['pearson_coef'] > 0.5)
                                            ]
        if clustering_method == "PCA_weight":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['PCA_weight'] > 0)
                                            ]
        if len(current_cluster_df) >= min_unit_per_cluster:
            ax = fig.add_subplot(gs[4, indx])
            ax.set_title(f'Neuron positively correlated\n(n={len(current_cluster_df)})')
            # ax.set_title(f'{chr(indx + 65 + 2)}ii.', loc='left', fontweight='bold')
            mean_firing = spike_to_display_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing = spike_to_display_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_to_display_ds.times, mean_firing, color=color)
            ax.fill_between(spike_to_display_ds.times, 
                            mean_firing-sem_firing,
                            mean_firing+sem_firing,
                            alpha=0.3, color=color
                            )
            add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay=delay)
            ax.set_ylabel('Firing rate (spikes/s)')
            ax.set_xlabel('Time (s)')
            cluster_unit_id_df = pd.concat([cluster_unit_id_df, pd.DataFrame({'unit_id': current_cluster_df['unit'].tolist(), 
                                                              'PC': [f'PC{indx+1} pos']*len(current_cluster_df['unit'].tolist()),
                                                              'delay': [delay]*len(current_cluster_df['unit'].tolist()),
                                                              'pre_reward_duration': [pre_reward_duration]*len(current_cluster_df['unit'].tolist()),
                                                              })])
            
            neuron_axes.append(ax)
            if neuron_ylim[0] is None or ax.get_ylim()[0] < neuron_ylim[0]:
                neuron_ylim[0] = ax.get_ylim()[0]
            if neuron_ylim[1] is None or ax.get_ylim()[1] > neuron_ylim[1]:
                neuron_ylim[1] = ax.get_ylim()[1]
        else:
            ax = fig.add_subplot(gs[4, indx])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis='x', which='both', bottom=False)
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', which='both', left=False)
            ax.text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')

        if clustering_method == "pearson_corr":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) & (cluster_df['pearson_coef'] < -0.5)]
        if clustering_method == "PCA_weight":
            current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) 
                                            & (cluster_df['PCA_weight'] < 0)
                                            ]
        if len(current_cluster_df) >= min_unit_per_cluster:
            ax = fig.add_subplot(gs[5, indx])
            ax.set_title(f'Neuron negatively correlated\n(n={len(current_cluster_df)})')
            # ax.set_title(f'{chr(indx + 65 + 2)}iii.', loc='left', fontweight='bold')
            mean_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
            sem_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
            ax.plot(spike_ds.times, spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue'), color=color)
            ax.fill_between(spike_ds.times, 
                            mean_firing-sem_firing,
                            mean_firing+sem_firing,
                            alpha=0.3, color=color
                            )
            add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay=delay)
            ax.set_ylabel('Firing rate (spikes/s)')
            ax.set_xlabel('Time (s)')
            cluster_unit_id_df = pd.concat([cluster_unit_id_df, pd.DataFrame({'unit_id': current_cluster_df['unit'].tolist(), 
                                                              'PC': [f'PC{indx+1} neg']*len(current_cluster_df['unit'].tolist()),
                                                              'delay': [delay]*len(current_cluster_df['unit'].tolist()),
                                                              'pre_reward_duration': [pre_reward_duration]*len(current_cluster_df['unit'].tolist()),
                                                              })])
            
            neuron_axes.append(ax)
            if neuron_ylim[0] is None or ax.get_ylim()[0] < neuron_ylim[0]:
                neuron_ylim[0] = ax.get_ylim()[0]
            if neuron_ylim[1] is None or ax.get_ylim()[1] > neuron_ylim[1]:
                neuron_ylim[1] = ax.get_ylim()[1]
        else:
            ax = fig.add_subplot(gs[5, indx])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis='x', which='both', bottom=False)
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', which='both', left=False)
            ax.text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')
    
    if share_ylim:
        for ax in pc_axes:
            ax.set_ylim(PC_ylim)
        
        for ax in neuron_axes:
            ax.set_ylim(neuron_ylim)
    
    fig.add_artist(plt.Line2D([0, 1], [0.65, 0.65], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0, 1], [0.49, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0.174, 0.174], [0, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0.34, 0.34], [0, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0.505, 0.505], [0, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0.666, 0.666], [0, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    fig.add_artist(plt.Line2D([0.84, 0.84], [0, 0.49], transform=fig.transFigure, color="black", linewidth=1))
    
    
    fig.tight_layout()
    
    if save_path is not None:
        fig.savefig(save_path)
    
cluster_unit_id_df.to_excel(rf'D:\PaperFede\processed_data\spike\unit_cluster_{clustering_method}.xlsx')
      