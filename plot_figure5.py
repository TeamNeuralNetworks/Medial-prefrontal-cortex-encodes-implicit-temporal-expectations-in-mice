# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 16:43:29 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import sem
from matplotlib.gridspec import GridSpec
import numpy as np

from core.extraction.ephy_data_extraction import compute_ephy_data
from core.extraction.licking import compute_average_licking_training_session
from core.extraction.running_speed import compute_average_wheel_speed_training_session
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics, get_phased_lock_neuron_df
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, add_mean_median_boxplot, get_plot_number_as_letter
from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.structure.Expe_parameters import unit_summary_path

save_path = 'D:\PaperFede\Figures\Fig5.pdf'
save_path = None

reward_center = False
sliding_mean_size = 0.2 #s
pre_reward_duration = 'all'
bootstrap_data = False
display_mean_median = False

if bootstrap_data:
    paired = False
    stats = False
    stats_func = 'effect_size'
else:
    paired = True
    stats = False
    stats_func = 't_test'

fig = plt.figure(figsize=(20, 13))
gs = GridSpec(3, 5, figure=fig)
gs = GridSpec(1, 5, figure=fig)
fig.suptitle('Fig 5.', fontweight='bold')
metric = 'slope'
window_lick = (0, 2.4)
window_kuramoto = (0, 0.15)

ax_lick = fig.add_subplot(gs[0, :4])
ax_lick.set_title('Ai.', loc='left', fontweight='bold')
ax_lick.set_ylabel('Licking rate (lick/s)')
ax_lick.set_xlabel('Time (s)')


# ax_kuramoto = fig.add_subplot(gs[2, :4])
# ax_kuramoto.set_title('Ci.', loc='left', fontweight='bold')
# ax_kuramoto.set_ylabel('Kuramoto index')
# ax_kuramoto.set_xlabel('Time (s)')

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()

metric_lick_df = pd.DataFrame()
metric_kuramoto_df = pd.DataFrame()

palette_dict = {}

final_pourcentage_locked_df = pd.DataFrame()
final_mean_firing_df = pd.DataFrame()

unit_nb_dict = {}
hue_order = []

for data_set_mode, delay, pre_reward_duration, color, label in [
                                                                # ('training', '-4', 'all', 'black', 'Training day -4'), 
                                                                # ('training', '-3', 'all', 'blue', 'Training day -3'), 
                                                                # ('training', '-2', 'all', 'yellow', 'Training day -2'), 
                                                                # ('training', '-1', 'all', 'red', 'Training day -1'), 
                                                                ('P0_first', 'Random Delay', 'all', 'green', 'Variable delay'),                                                      
                                                                # ('P0_first', 'Random Delay', 900, 'green', 'Variable delay 900'),
                                                                # ('P0_first', 'Random Delay', 400, 'blue', 'Variable delay 400'),
                                                                ('P0_first', 'Fixed Delay', 'all', 'orange', 'Fixed delay'),
                                                                ]:
    
    hue_order.append(label)
    ###################################################
    ###################### lick #######################
    lick_ds = compute_average_licking_training_session(data_set_mode=data_set_mode, 
                                                        delay=delay, 
                                                        reward_center=reward_center,
                                                        pre_reward_duration=pre_reward_duration,
                                                        bins_size_s=0.05,
                                                        )
            
    if reward_center:
        mask = (lick_ds.times < 0) | (lick_ds.times > 0 + 0.16)
        lick_ds = lick_ds.where(mask, np.nan)
        lick_ds = lick_ds.interpolate_na(dim="times", method="linear")
    
    # lick_ds = compute_average_wheel_speed_training_session(data_set_mode=data_set_mode, 
    #                                                     delay=delay, 
    #                                                     reward_center=False,
    #                                                     pre_reward_duration=pre_reward_duration,
    #                                                     bins_size_s=0.05)
    # lick_ds = lick_ds.sel(times=slice(0.175, 9.8))
    
    # if not reward_centered:
    #     lick_ds = lick_ds.sel(times=slice(0.12, 9.88))
    if 'ratio' in metric:
        metric_lick_df = pd.concat([metric_lick_df, compute_ratio_metrics(lick_ds, window_lick, label_dict={'label': label}, bootstrap_data=bootstrap_data)])
    else:
        metric_lick_df = pd.concat([metric_lick_df, compute_metrics(lick_ds, 
                                                                    slice(window_lick[0], window_lick[1]), 
                                                                    label_dict={'label': label},
                                                                    bootstrap_data=bootstrap_data)])
    
    
    
    median_licking_rate_array = lick_ds.mean(dim='individue')
    sem_licking_rate_array = lick_ds.reduce(sem, dim='individue')
    
    if sliding_mean_size > 0 and sliding_mean_size is not None:
        median_licking_rate_array = sliding_mean(median_licking_rate_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:len(median_licking_rate_array)]
        sem_licking_rate_array = sliding_mean(sem_licking_rate_array, int(sliding_mean_size/lick_ds.attrs['bins_size_s']))[:len(sem_licking_rate_array)]
    
    ax_lick.plot(lick_ds.times, median_licking_rate_array, label=label, color=color, linewidth=1)
    
    ax_lick.fill_between(lick_ds.times, median_licking_rate_array-sem_licking_rate_array, median_licking_rate_array+sem_licking_rate_array, color=color, alpha=0.2, linewidth=0)
    
    palette_dict[label] = color
    palette_dict[delay] = color
    
    # #################################################
    # ################# phase locked ##################
    # spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
    #                                 bins_size_s=0.05, 
    #                                 convolved_spike=True, 
    #                                 zscore=False, 
    #                                 pre_reward_duration='all', 
    #                                 reward_center=False, 
    #                                 delay=delay,
    #                                 )
        
    # spike_ds = spike_ds.sel(individue=[individue for individue in spike_ds.individue.data if spike_ds.sel(individue=[individue]).mouse.data[0] in mouse_list])
    # mean_spike_ds = spike_ds.mean(dim='times')
    # mean_spike_ds = mean_spike_ds.sel(individue=[ind for ind in pyramidal if ind in mean_spike_ds.individue.values]) #selecting only pyramidal cell

    # unit_nb_dict[delay] = len(mean_spike_ds.individue)

    # pourcentage_locked_df, mean_firing_df = get_phased_lock_neuron_df(mean_spike_ds, additional_label_dict={'delay': delay})
    # final_pourcentage_locked_df = pd.concat([final_pourcentage_locked_df, pourcentage_locked_df])
    # final_mean_firing_df = pd.concat([final_mean_firing_df, mean_firing_df])
    
    # ##################################################
    # ################# Beta kuramoto ##################
    
    # kuramoto_ds = compute_ephy_data(data_set_mode='P0_first', 
    #                                 delay=delay, 
    #                                 band='Beta', 
    #                                 data_type='kuramoto', 
    #                                 reward_center=True, 
    #                                 pre_reward_duration=pre_reward_duration)
    
    # kuramoto_ds = kuramoto_ds.sel(individue=mouse_list)
    
    # metric_kuramoto_df = pd.concat([metric_kuramoto_df, 
    #                                 compute_metrics(kuramoto_ds, slice(window_kuramoto[0], window_kuramoto[1]),
    #                                                 label_dict={'label': label}, 
    #                                                 bootstrap_data=bootstrap_data)])
    
    # median_kuramoto_ds = kuramoto_ds.mean(dim='individue')
    # sem_kuramoto_ds = kuramoto_ds.reduce(sem, dim='individue')
    
    # if sliding_mean_size > 0 and sliding_mean_size is not None:
    #     median_kuramoto_ds = sliding_mean(median_kuramoto_ds, int(sliding_mean_size/(1/20000)))[:len(median_kuramoto_ds)]
    #     sem_kuramoto_ds = sliding_mean(sem_kuramoto_ds, int(sliding_mean_size/(1/20000)))[:len(sem_kuramoto_ds)]
    
    # ax_kuramoto.plot(kuramoto_ds.times, median_kuramoto_ds, label=label, color=color, linewidth=1)
    
    # ax_kuramoto.fill_between(kuramoto_ds.times, median_kuramoto_ds-sem_kuramoto_ds, median_kuramoto_ds+sem_kuramoto_ds, color=color, alpha=0.2, linewidth=0)

###################################################
###################### lick #######################

add_band_to_plot(ax_lick, reward_centered=reward_center, pre_reward_duration='all', delay=delay)
ax_lick_slope = fig.add_subplot(gs[0, 4])
sns.boxplot(data=metric_lick_df, x='label', y=metric, hue='label', ax=ax_lick_slope, palette=palette_dict, hue_order=hue_order)
color_line_boxplot(ax_lick_slope, palette_dict)
ax_lick_slope.axhline(0, color='k', linestyle='--')

default_color_list = plt.rcParams['axes.prop_cycle'].by_key()['color']
for indx, (new_id, current_metric_df) in enumerate(metric_lick_df.groupby(['individue'])):
    individual_point = [float(current_metric_df[current_metric_df['label'] == label][metric].iloc[0]) for label in hue_order if (current_metric_df['label'] == label).any()]
    if indx >= len(default_color_list):
        indx = indx - (len(default_color_list)*(indx// len(default_color_list)))
    color = default_color_list[indx]
    # ax_box.scatter(range(len(individual_point)), individual_point, color=color, zorder=5, label=new_id[0])
    ax_lick_slope.plot(range(len(individual_point)), individual_point, color=color, zorder=6, label=new_id[0])
# plt.legend()

if display_mean_median:
    add_mean_median_boxplot(ax_lick_slope, 
                            metric_lick_df, 
                            'label',
                            metric, 
                            palette_dict=palette_dict, 
                            text_color='k', 
                            display_line=False, 
                            display_mean=True,
                            display_median=False)

if stats:
    add_stats_on_boxplot(metric_lick_df,
                            ax_lick_slope, 
                            'label',
                            metric, 
                            individu_label='individue',
                            stats_func=stats_func, 
                            paired=paired,
                            stats_disp_style='simple',
                            modify_title=False,
                            significant_only=False)

# # title = f' {metric.capitalize()} of the licking rate from {window_lick[0]} to {window_lick[1]}s'
# # if bootstrap_data:
# #     title = f'{title}\n(Bootstraped data)'
# ax_lick_slope.set_title('Aii.', loc='left', fontweight='bold')
# if metric == 'slope':
#     unit = '(lick/s/s)'
# if 'Time' in metric:
#     unit = '(s)'
# else:
#     unit = '(lick/s)'
    
# ax_lick_slope.set_ylabel(f'{metric} {unit}')


# #######################################################
# ################# Delta phase locked ##################
# ax_phase_lock_propotion = fig.add_subplot(gs[1, 0])
# ax_phase_lock_propotion.set_title(f'Bi.\nFixed Delay:{unit_nb_dict["Fixed Delay"]}, Random Delay:{unit_nb_dict["Random Delay"]}', loc='left', fontweight='bold')
# sns.barplot(final_pourcentage_locked_df, x='band', y='pourcenage', hue='delay', ax=ax_phase_lock_propotion, palette=palette_dict)
# ax_phase_lock_propotion.spines['top'].set_visible(False)
# ax_phase_lock_propotion.spines['right'].set_visible(False)
# for p in ax_phase_lock_propotion.patches:
#     ax_phase_lock_propotion.annotate(format(p.get_height(), '.1f'),  # Format the height with two decimals
#                                 (p.get_x() + p.get_width() / 2., p.get_height()),  # Position the annotation
#                                 ha = 'center', va = 'center',  # Align center
#                                 xytext = (0, 9),  # Distance from bar to label
#                                 textcoords = 'offset points') 


# for indx, band in enumerate(final_mean_firing_df['band'].unique()):
#     ax_phase_lock_firing = fig.add_subplot(gs[1, indx+1])
#     ax_phase_lock_firing.set_title(f'B{get_plot_number_as_letter(indx+1)}', loc='left', fontweight='bold')
#     current_mean_firing_df = final_mean_firing_df[final_mean_firing_df['band'] == band]
    
#     current_mean_firing_df['label'] = current_mean_firing_df['locked'] + [' ']*len(current_mean_firing_df) + current_mean_firing_df['delay']
#     palette_dict_locked = {'locked Random Delay': 'green', 'not locked Random Delay': 'grey', 'locked Fixed Delay': 'orange', 'not locked Fixed Delay': 'black'}
#     sns.boxplot(data=current_mean_firing_df, x='label', y='firing_rate', hue='label', ax=ax_phase_lock_firing, palette=palette_dict_locked )
#     color_line_boxplot(ax_phase_lock_firing, palette_dict_locked)
    
#     if stats:
#         add_stats_on_boxplot(current_mean_firing_df,
#                                  ax_phase_lock_firing, 
#                                  'label',
#                                  'firing_rate', 
#                                  individu_label='individue',  
#                                  stats_func=stats_func, 
#                                  paired=False,
#                                  stats_disp_style='simple',
#                                  modify_title=False,
#                                  significant_only=True)
#     if display_mean_median:
#         add_mean_median_boxplot(ax_phase_lock_firing, current_mean_firing_df, 'label', 'firing_rate', palette_dict=palette_dict_locked, text_color='k', display_line=False, display_mean=True, display_median=False)
#     plt.setp(ax_phase_lock_firing.get_xticklabels(), visible=False)
#     ax_phase_lock_firing.tick_params(axis='x', which='both', bottom=False)
    

# ##################################################
# # ################# Beta kuramoto ##################
# add_band_to_plot(ax_kuramoto, reward_centered=True, pre_reward_duration='all', delay=delay)



# metric = 'maximum'
# ax_kuramoto_boxplot = fig.add_subplot(gs[2, 4])
# ax_kuramoto_boxplot.set_title('Cii.', loc='left', fontweight='bold')
# sns.boxplot(data=metric_kuramoto_df, x='label', y=metric, hue='label', ax=ax_kuramoto_boxplot, palette=palette_dict)
# color_line_boxplot(ax_kuramoto_boxplot, palette_dict)
# if stats:
#     add_stats_on_boxplot(metric_kuramoto_df,
#                               ax_kuramoto_boxplot,
#                               'label',
#                               metric, 
#                               individu_label='individue',  
#                               stats_func=stats_func, 
#                               paired=True,
#                               stats_disp_style='simple',
#                               modify_title=False,
#                               significant_only=False)
# if display_mean_median:
#     add_mean_median_boxplot(ax_kuramoto_boxplot, metric_kuramoto_df, 'label', metric, palette_dict=palette_dict, text_color='k', display_line=False, display_mean=True, display_median=True)
# ax_kuramoto_boxplot.set_ylim(0, 1)

# fig.tight_layout()
# ax_lick.legend()
# if save_path is not None:
#     fig.savefig(save_path)



