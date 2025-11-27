# -*- coding: utf-8 -*-
"""
Created on Thu Aug 29 16:14:54 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import sem
from scipy.signal import decimate
from matplotlib.gridspec import GridSpec

from core.processing.compute_metrics import compute_metrics, get_phased_lock_neuron_df
from core.extraction.ephy_data_extraction import compute_ephy_data
from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, get_plot_number_as_letter, plot_boxplot
from core.structure.Expe_parameters import unit_summary_path


save_path = 'D:\PaperFede\Figures\Fig6.pdf'
save_path = None 

convolved_spike = True
zscore = True
sliding_mean_size = 0 #s

pourcentage_locked_dict = {'band': [], 'pourcenage': []}
mean_firing_dict = {'band': [], 'locked': [], 'units_id': [], 'firing_rate': []}


fig = plt.figure(figsize=(20, 8))
gs = GridSpec(3, 10, figure=fig)

fig.suptitle('Fig 6.', fontweight='bold')
spike_ylim = [0, 0]
kuramoto_ylim = [0, 0]

mouse_list = ['6928', '6402', '174', '6456', '6924', '6401', '6457', '6409', '173']
fig.suptitle('all mice')

# mouse_list = ['6928', '6402', '174', '6456', '6924']
# fig.suptitle('no anticipation: 6928, 6402, 174, 6456, 6924')

# mouse_list = ['6401', '6457', '6409', '173']
# fig.suptitle('Anticipation: 6401, 6457, 6409, 173')

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()


for indx, (delay, palette_dict) in enumerate([
                                            ('Random Delay', {'pre_stim': 'green', 'stim': 'red', 'post_stim': 'k'}), 
                                            ('Fixed Delay', {'pre_stim': 'orange', 'stim': 'purple', 'post_stim': 'grey'})
                                             ]):

    metric_spikes_df = pd.DataFrame()
    final_mean_firing_df = pd.DataFrame()
    final_pourcentage_locked_df = pd.DataFrame()
    # ax_spike_evolution = fig.add_subplot(gs[indx, :3])
    ax_spike_evolution = fig.add_subplot(gs[0, (indx*5):(indx*5)+3])
    ax_spike_evolution.set_title(f'A{get_plot_number_as_letter(indx*2)}', loc='left', fontweight='bold')
    ax_spike_evolution.set_ylabel('Firing rate zscored')
    ax_spike_evolution.set_xlabel('Time (s)')
    for data_set_mode in palette_dict.keys():
        spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                        bins_size_s=0.05, 
                                        convolved_spike=convolved_spike, 
                                        zscore=zscore, 
                                        pre_reward_duration='all', 
                                        reward_center=False, 
                                        compute_phase_lock=False,
                                        delay=delay,
                                        )
        
        
        
        spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
        
        spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
        
        metric_spikes_df = pd.concat([metric_spikes_df, 
                               compute_metrics(spike_ds, 
                                               slice(2.3, 2.5), 
                                               label_dict={'data_set_mode': data_set_mode}, 
                                               bootstrap_data=False)
                               ])
        
        
        current_spike_ds = spike_ds
        current_spike_ds = current_spike_ds.sel(times=slice(0.2, 9-0.2))
        spike_ds_mean = current_spike_ds.mean(dim='individue')
        spike_ds_sem = current_spike_ds.reduce(sem, dim='individue')
        
        ax_spike_evolution.plot(spike_ds_mean.times, spike_ds_mean, color=palette_dict[data_set_mode], label=data_set_mode)
        ax_spike_evolution.fill_between(spike_ds_mean.times, 
                        spike_ds_mean-spike_ds_sem,
                        spike_ds_mean+spike_ds_sem,
                        alpha=0.3
                        )
        
        if zscore:
            spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                            bins_size_s=0.05, 
                                            convolved_spike=convolved_spike, 
                                            compute_phase_lock=False,
                                            zscore=False, 
                                            pre_reward_duration='all', 
                                            reward_center=False, 
                                            delay=delay,
                                            )
            spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
            spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
        
        pourcentage_locked_df, mean_firing_df = get_phased_lock_neuron_df(spike_ds.mean(dim='times'), additional_label_dict={'delay': delay, 'data_set_mode': data_set_mode})
        final_pourcentage_locked_df = pd.concat([final_pourcentage_locked_df, pourcentage_locked_df])
        final_mean_firing_df = pd.concat([final_mean_firing_df, mean_firing_df])
        
    if spike_ylim[0] is None or ax_spike_evolution.get_ylim()[0] < spike_ylim[0]:
        spike_ylim[0] = ax_spike_evolution.get_ylim()[0]
    if spike_ylim[1] is None or ax_spike_evolution.get_ylim()[1] > spike_ylim[1]:
        spike_ylim[1] = ax_spike_evolution.get_ylim()[1]
        
    ax_spike_evolution.legend()
    add_band_to_plot(ax_spike_evolution, reward_centered=False, pre_reward_duration='all', delay="Random Delay", plot_stim=True)
    
    ax_spike_boxplot = fig.add_subplot(gs[0, (indx*5)+3:(indx*5)+5])
    ax_spike_boxplot.set_title(f'A{get_plot_number_as_letter(indx*2+1)}', loc='left', fontweight='bold')

    plot_boxplot(metric_spikes_df, x='data_set_mode', y='mean', ax=ax_spike_boxplot, palette_dict=palette_dict,
                 stats=True, individue_label='individue', stats_func='t_test', paired=True, stats_disp_style='star', modify_title=False, significant_only=True)

    
    metric_kuramoto_df = pd.DataFrame()
    ax_kuramoto_evolution = fig.add_subplot(gs[1, (indx*5):(indx*5)+3])
    ax_kuramoto_evolution.set_title(f'B{get_plot_number_as_letter(indx*2)}', loc='left', fontweight='bold')
    ax_kuramoto_evolution.set_ylabel('Kuramoto ndex')
    ax_kuramoto_evolution.set_xlabel('Time (s)')
    for data_set_mode in palette_dict.keys():
        
        kuramoto_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                        delay=delay, 
                                        band='Delta', 
                                        data_type='kuramoto', 
                                        reward_center=True, 
                                        pre_reward_duration='all')
        
        kuramoto_ds = kuramoto_ds.sel(individue=[individue for individue in kuramoto_ds.individue.data if individue in mouse_list])
        
        metric_kuramoto_df = pd.concat([metric_kuramoto_df, 
                               compute_metrics(kuramoto_ds, 
                                               slice(0, 0.15), 
                                               label_dict={'data_set_mode': data_set_mode}, 
                                               bootstrap_data=False)
                               ])
        
        
        kuramoto_ds_mean = kuramoto_ds.mean(dim='individue')
        kuramoto_ds_sem = kuramoto_ds.reduce(sem, dim='individue')
        times = kuramoto_ds.times
        
        kuramoto_ds_mean = decimate(kuramoto_ds_mean, 20)
        kuramoto_ds_sem = decimate(kuramoto_ds_sem, 20)
        times = decimate(kuramoto_ds.times, 20)
        
        if sliding_mean_size > 0 and sliding_mean_size is not None:
            kuramoto_ds_mean = sliding_mean(kuramoto_ds_mean, int(sliding_mean_size/(1/20000)))[:len(kuramoto_ds_mean)]
            kuramoto_ds_sem = sliding_mean(kuramoto_ds_sem, int(sliding_mean_size/(1/20000)))[:len(kuramoto_ds_sem)]
        
        ax_kuramoto_evolution.plot(times, kuramoto_ds_mean, color=palette_dict[data_set_mode], label=data_set_mode)
        ax_kuramoto_evolution.fill_between(times, 
                        kuramoto_ds_mean-kuramoto_ds_sem,
                        kuramoto_ds_mean+kuramoto_ds_sem,
                        alpha=0.3
                        )
    if kuramoto_ylim[0] is None or ax_kuramoto_evolution.get_ylim()[0] < kuramoto_ylim[0]:
        kuramoto_ylim[0] = ax_kuramoto_evolution.get_ylim()[0]
    if kuramoto_ylim[1] is None or ax_kuramoto_evolution.get_ylim()[1] > kuramoto_ylim[1]:
        kuramoto_ylim[1] = ax_kuramoto_evolution.get_ylim()[1]
    
    ax_kuramoto_evolution.legend()
    add_band_to_plot(ax_kuramoto_evolution, reward_centered=True, pre_reward_duration='all', delay="Random Delay", plot_stim=True)
    
    ax_kuramoto_boxplot = fig.add_subplot(gs[1, (indx*5)+3:(indx*5)+5])
    ax_kuramoto_boxplot.set_title(f'B{get_plot_number_as_letter(indx*2+1)}', loc='left', fontweight='bold')
    metric = 'maximum'
    plot_boxplot(metric_kuramoto_df, x='data_set_mode', y=metric, ax=ax_kuramoto_boxplot, palette_dict=palette_dict,
                 stats=True, individue_label='individue', stats_func='t_test', paired=True, stats_disp_style='star', modify_title=False, significant_only=True)

    
    # #######################################################
    # ################# Delta phase locked ##################
    # ax_phase_lock_propotion = fig.add_subplot(gs[2, (indx*5)])
    # ax_phase_lock_propotion.set_title(f'C{get_plot_number_as_letter((indx*5))}', loc='left', fontweight='bold')
    # sns.barplot(final_pourcentage_locked_df, x='band', y='pourcenage', hue='data_set_mode', ax=ax_phase_lock_propotion, palette=palette_dict)
    # ax_phase_lock_propotion.spines['top'].set_visible(False)
    # ax_phase_lock_propotion.spines['right'].set_visible(False)
    # plt.xticks(rotation=45)
    # ax_phase_lock_propotion.legend().remove()

    
    # for phase_indx, band in enumerate(final_mean_firing_df['band'].unique()):
    #     ax_phase_lock_firing =  fig.add_subplot(gs[2, (indx*5)+phase_indx+1])
    #     ax_phase_lock_firing.set_title(f'C{get_plot_number_as_letter((indx*5)+phase_indx+1)}', loc='left', fontweight='bold')
    #     current_mean_firing_df = final_mean_firing_df[final_mean_firing_df['band'] == band]
        
    #     phase_palette_dict = {}
    #     for key in palette_dict.keys():
    #         phase_palette_dict[f'{key}_locked'] = palette_dict[key]
            
    #     plot_boxplot(current_mean_firing_df, x='data_set_mode', y='firing_rate', hue='locked', 
    #                   ax=ax_phase_lock_firing, base_color='grey' if delay=='Random Delay' else 'black',
    #                     palette_dict=phase_palette_dict, flier_size=3, median_width=1.5, whisker_caps_width=1,
    #                     stats=True, stats_func='t_test', paired=False, stats_disp_style='star', modify_title=False, significant_only=True)
        
    #     plt.xticks(rotation=45)
    #     plt.setp(ax_phase_lock_firing.get_xticklabels(), visible=False)
    #     ax_phase_lock_firing.tick_params(axis='x', which='both', bottom=False)
    #     ax_phase_lock_firing.legend().remove()
    
    
    
ax_spike_evolution.set_ylim(spike_ylim)
ax_kuramoto_evolution.set_ylim(kuramoto_ylim)
plt.tight_layout()
fig.add_artist(plt.Line2D([0.502, 0.502], [0.93, 0], transform=fig.transFigure, color="black", linewidth=1))

if save_path is not None:
    fig.savefig(save_path)