# -*- coding: utf-8 -*-
"""
Created on Wed Jul 23 15:51:53 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from scipy.stats import sem
import pandas as pd
import seaborn as sns
import numpy as np
import xarray as xr

from core.extraction.ephy_data_extraction import compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, sliding_mean, color_line_boxplot, PlottingToolboxGUI
from core.processing.compute_metrics import compute_metrics, compute_ratio_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot


def MAD(a,axis=None):
     '''
     Computes median absolute deviation of an array along given axis
     '''
     #Median along given axis but keep reduced axis so that result can still broadcast along a

     med = np.nanmedian(a, axis=axis, keepdims=True)
     mad = np.nanmedian(np.abs(a-med),axis=axis) #MAD along the given axis

     return mad
 
# def bootstrap_ridge_slope(slope_dataframe, split_by_delay, shuffle_dict=None, run=100, N=7, input_method='average', output_method='average'):
    
#     '''
#     Bootstraps synaptic patterns and returns median or average pattern
    
#     patterns (list of arrays) : the patterns (data)
#     run (int) : the amount of runs for average/median
#     N (int) : number of draws for each cycle
#     input_method (str) : 'median' , 'average' stores median or average value for each run 
#     output_method (str) : 'median' or 'average' : returns medianed or averaged pattern
    
#     If shuffle is False patterns contain the slope value.
    
#     If shuffle is True the slope for the pattern will be computed by randomly shuffling the ridge (to cancel any ramping activity).
#     A different shuffling is done at every cycle to maximise randomisation.
    
#     It return a dictionary with the bootstrap ditribution of the slope for every delay, protocol, condition and pre reward duration.     
#     '''
#     if shuffle_dict is not None: 
#         slope_dataframe_shuffle_list = []
#         for i in range(run):
#             print(i)
#             seed = np.random.randint(0,10000)
#             slope_dataframe_shuffle = ridge_slope_computation.ridge_slope_computation_main(shuffle_dict['ridge_dict'], \
#                                                                                            band, plot=shuffle_dict['plot'], shuffle=True, seed=seed)
                
                
#             slope_dataframe_shuffle = averaging_slope_dataframe.averaging_slope_dataframe(slope_dataframe_shuffle, split_by_delay=split_by_delay)
                        
#             slope_dataframe_shuffle_list.append(slope_dataframe_shuffle)
                        
#     bootstrap_dic = {}
#     for delay in set(slope_dataframe['delay'].tolist()):
#         bootstrap_dic[delay] = {}
        
#         for protocol in set(slope_dataframe['protocol'].tolist()):
#             bootstrap_dic[delay][protocol] = {}
            
#             for condition in set(slope_dataframe['condition'].tolist()):
#                 if condition == 'Stim' and protocol in ['P0', 'P0+First_ctrl', 'P0_first_half', 'P0_second_half']:
#                     continue
                
#                 bootstrap_dic[delay][protocol][condition] = {}
                
#                 working_dataframe = slope_dataframe.loc[(slope_dataframe['delay']==delay)&\
#                                                             (slope_dataframe['protocol']==protocol)&\
#                                                             (slope_dataframe['condition']==condition)][['slope', 'mouse', 'pre_reward_duration']]
                    
#                 for pre_reward_duration in set(working_dataframe['pre_reward_duration'].tolist()):
                    
#                     if shuffle_dict is None:
#                         patterns = list(working_dataframe.loc[(working_dataframe['pre_reward_duration']==pre_reward_duration)]['slope'])
                        
#                     endCycle = []
                    
#                     for i in range(run):
#                         if shuffle_dict is not None:

#                             shuffle_dataframe = slope_dataframe_shuffle_list[i]
#                             patterns = list(shuffle_dataframe.loc[(shuffle_dataframe['delay']==delay)&\
#                                                                  (shuffle_dataframe['protocol']==protocol)&\
#                                                                  (shuffle_dataframe['condition']==condition)&\
#                                                                  (shuffle_dataframe['pre_reward_duration']==pre_reward_duration)]['slope'])
                            
                            
                            
#                         temp = []
                        
#                         for j in range(N):
                            
#                             randIndex = np.random.randint(0,len(patterns),size=1)[0]

                                        
#                             temp.append(patterns[randIndex])
                            
#                             if len(temp) == N:
#                                 pass
#                             else:
#                                 continue
                                
#                         if input_method == 'median' : 
#                             endCycle.append(np.nanmedian(temp, axis=0))
                        
#                         elif input_method == 'average' : 
#                             endCycle.append(np.nanmean(temp, axis=0))
                
                
#                     if output_method == 'median': 
#                         out_bootstrap = np.nanmedian(endCycle, axis=0) 
#                         out_deviation = MAD(endCycle, axis=0)
                        
#                     elif output_method == 'average': 
#                         out_bootstrap = np.nanmean(endCycle, axis=0)
#                         out_deviation = np.nanstd(endCycle, axis=0)
                        
#                     bootstrap_dic[delay][protocol][condition][pre_reward_duration] = {'out_bootstrap': np.asarray(out_bootstrap), 'out_deviation': np.asarray(out_deviation), 'endCycle': endCycle}
        
#     return bootstrap_dic

window = (1.5, 2.4)
metric = 'slope'
bootstrap_data = True
reward_center = False
fig = plt.figure(figsize=(12, 12), constrained_layout=True)
gs  = fig.add_gridspec(
    nrows=4, ncols=3,
)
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
                                            # # ('Random Delay', 'all', 'P0_first', 'green', 'Random delay', None, False), 
                                            # # ('Random Delay', 400, 'P0_first', 'Blue', 'Random 400', None, False), 
                                            # # ('Random Delay', 900, 'P0_first', 'green', 'Random 900', None, False), 
                                            # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None, False),
                                            # ],
                                            
                                            # [
                                            # ('Fixed Delay', 500, 'P0_first', 'orange', 'Fixed Delay', None, False),
                                            # ('Fixed Delay', 500, 'P0_first', 'grey', 'Fixed Delay shuffle', None, True),
                                            # ],
                                            
                                            [
                                            ('Random Delay', 'all', 'P0_first', 'green', 'Variable Delay', None, False),
                                            ('Random Delay', 'all', 'P0_first', 'grey', 'Variable Delay shuffle', None, True),
                                            ],
                   
                                            
                                            ]):
    
        data_df = pd.DataFrame()
        palette_dict = {}
        ax_line = fig.add_subplot(gs[ax_indx, :2])
        ax_boxplot = fig.add_subplot(gs[ax_indx, 2])
        delay_list = []
        pre_reward_duration_list = []
        for (delay, pre_reward_duration, data_set_mode, color, label, trial_subset, shuffle) in condition_lol:
            delay_list.append(delay)
            pre_reward_duration_list.append(pre_reward_duration)
            palette_dict[label] = color
                
            oscillation_amplitude_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                            delay=delay, 
                                            band=band, 
                                            data_type='oscillation_amplitude', 
                                            reward_center=reward_center, 
                                            pre_reward_duration=pre_reward_duration,
                                            trial_subset=trial_subset)
            
            oscillation_amplitude_ds = oscillation_amplitude_ds*1000000
            
            
            
            if reward_center:
                reward_time = 0
            else:
                if pre_reward_duration == 'all':
                    reward_time = 2.4
                else:
                    reward_time = 2+(pre_reward_duration/1000)
                oscillation_amplitude_ds = oscillation_amplitude_ds.sel(times=slice(0.2, 8.8))
            
            oscillation_amplitude_ds = (oscillation_amplitude_ds - oscillation_amplitude_ds.mean(dim="times")) / oscillation_amplitude_ds.std(dim="times")
                
            data_df = pd.concat([data_df, 
                                compute_metrics(oscillation_amplitude_ds, 
                                                slice(window[0], window[1]),
                                                # slice(0, 0.5),
                                                label_dict={'label': label}, 
                                                shuffle=shuffle,
                                                bootstrap_data=bootstrap_data)])

            oscillation_amplitude_mean = oscillation_amplitude_ds.mean(dim='individue')
            oscillation_amplitude_sem = oscillation_amplitude_ds.reduce(sem, dim='individue')
    
            ax_line.plot(oscillation_amplitude_ds.times, oscillation_amplitude_mean, label=label, color=color, linewidth=2)
            ax_line.fill_between(oscillation_amplitude_ds.times,
                            oscillation_amplitude_mean-oscillation_amplitude_sem,
                            oscillation_amplitude_mean+oscillation_amplitude_sem, 
                            color=color,
                            alpha=0.2)
            
        add_band_to_plot(ax_line, 
                         reward_center, 
                         pre_reward_duration='all' if len(set(pre_reward_duration_list)) > 1 else pre_reward_duration_list[0],
                         delay='all' if len(set(delay_list)) > 1 else delay_list[0], 
                         plot_cues=True, 
                         plot_stim=True, 
                         alpha=0.2, 
                         reward_style='span')
        
        ax_line.set_title(f'{band} amplitude')
        ax_line.legend()
        
    
        sns.boxplot(data=data_df,
                    x='label', 
                    y=metric,
                    # hue='label', 
                    ax=ax_boxplot, 
                    palette=palette_dict,
                    )
        
        color_line_boxplot(ax_boxplot, palette_dict)
        
        if bootstrap_data:
            paired = False
            individu_label = None
            stats_func = 'effect_size'
        else:
            paired = True
            individu_label = 'individue'
            stats_func = 't_test'
            
        add_stats_on_boxplot(data_df,
                             ax_boxplot,
                            'label',
                            metric, 
                            individu_label=individu_label,  
                            stats_func=stats_func, 
                            paired=paired,
                            stats_disp_style='simple',
                            significant_only=False,
                            modify_title=True)
        # ax_boxplot.set_ylim(-0.8, 1.2)
        ax_boxplot.axhline(0, linestyle='--', color='grey')
