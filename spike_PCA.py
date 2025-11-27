# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 10:12:31 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from scipy.stats import sem

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.structure.Expe_parameters import unit_summary_path

from core.processing.compute_metrics import compute_dimension_reduction, correlate_unit_with_PC, compute_metrics

tracking_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_tracking.xlsx')
tracking_df['new_id'] = range(len(tracking_df))

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()

##########################
time_window = (0, 2.4)
metric = 'slope'
tracking_between_delay = False
pre_reward_duration = 400
color = 'blue'
neuron_n_lim = 5
n_components = 77
ylim = (0, 11)
#########################



n_row = 4 if tracking_between_delay else 3
fig, axes = plt.subplots(n_components, n_row, figsize=(12, 8))

fig.suptitle(f"P0_first, pre reward duration: {pre_reward_duration}")

data_param_dict = {'data_set_mode': 'P0_first',
                    'delay': 'Random Delay',
                    'convolved_spike': True,
                    'zscore': False,
                    'pre_reward_duration': pre_reward_duration,
                    'reward_center': False,
                    }

   
spike_ds = compute_spiking_rate(**data_param_dict)
spike_ds = spike_ds.sel(times=slice(0.2, 8.8))

spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell

if tracking_between_delay:
    unit_list = [unit for unit in spike_ds.individue.data if unit in tracking_df['Unit1'].tolist()]
    spike_ds = spike_ds.sel(individue=unit_list)

    data_param_fixed_dict = {'data_set_mode': 'P0_first',
                        'delay': 'Fixed Delay',
                        'convolved_spike': True,
                        'zscore': False, 
                        'pre_reward_duration': 'all',
                        'reward_center': False,
                        }
    
       
    spike_ds_fixed = compute_spiking_rate(**data_param_fixed_dict)
    spike_ds_fixed = spike_ds_fixed.sel(times=slice(0.2, 8.8))


croped_spike_ds = spike_ds.sel(times=slice(0.2, 4))
# croped_spike_ds = spike_ds

principal_components, ExpVar = compute_dimension_reduction(croped_spike_ds, rotate_data=True, n_components=n_components)
cluster_df = correlate_unit_with_PC(principal_components, croped_spike_ds)


#############elbow plot ######################
fig_elbow, ax_elbow = plt.subplots()
ax_elbow.set_title(f'Cumulative explain variance acrros component\nPre reward duration: {pre_reward_duration}')
ax_elbow.plot(ExpVar['explained_variance'].cumsum()*100)
ax_elbow.set_ylabel('Pourcentage of explained variance')
ax_elbow.set_xlabel('Number of component')
#############################################


for indx, ax in enumerate(axes):
    ax_list = [ax[0], ax[1], ax[2]]
    ax[0].set_title(f'PC{indx} ({round(ExpVar.loc[indx, "explained_variance"]*100, 2)}% expl var)')
    ax[0].plot(croped_spike_ds.times, principal_components[:, indx], color='k')
    
    
    current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) & (cluster_df['pearson_coef'] >= 0.5)]
    if len(current_cluster_df) >= neuron_n_lim:
        ax[1].set_title(f'PC{indx} ({len(current_cluster_df)} neurons)')
        spike_mean = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
        sem_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
        ax[1].plot(spike_ds.times, spike_mean, color=color, label='Random Delay')
        ax[1].fill_between(spike_ds.times, 
                        spike_mean-sem_firing,
                        spike_mean+sem_firing,
                        alpha=0.3, color=color
                        )
        
        if tracking_between_delay:
            spike_mean = spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()).mean(dim='individue')
            sem_firing = spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()).reduce(sem, dim='individue')
            
            ax[1].plot(spike_ds_fixed.times, spike_mean, color='orange', label='Fixed Delay')
            ax[1].fill_between(spike_ds.times, 
                            spike_mean-sem_firing,
                            spike_mean+sem_firing,
                            alpha=0.3, color='orange'
                            )
            metric_df = compute_metrics(spike_ds.sel(individue=current_cluster_df['unit'].tolist()), 
                                        slice(time_window[0], time_window[1]), 
                                        label_dict={'label': f'PC{indx} pos',
                                                    'delay': 'Random Delay',
                                                    'new_id': tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['new_id'].tolist()})
            metric_df = pd.concat([metric_df,
                                   compute_metrics(spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()), 
                                                   slice(time_window[0], time_window[1]), 
                                                    label_dict={'label': f'PC{indx} pos',
                                                                'delay': 'Fixed Delay',
                                                                'new_id': tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['new_id'].tolist()})
                                   ])
        
        ax[1].set_ylim(ylim)
    
    else:
        ax_list[1] = None
        ax[1].spines['top'].set_visible(False)
        ax[1].spines['right'].set_visible(False)
        ax[1].spines['left'].set_visible(False)
        ax[1].spines['bottom'].set_visible(False)
        plt.setp(ax[1].get_xticklabels(), visible=False)
        ax[1].tick_params(axis='x', which='both', bottom=False)
        plt.setp(ax[1].get_yticklabels(), visible=False)
        ax[1].tick_params(axis='y', which='both', left=False)
        ax[1].text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')
        
    current_cluster_df = cluster_df[(cluster_df['best_component'] == indx) & (cluster_df['pearson_coef'] <= -0.5)]
    if len(current_cluster_df) >= neuron_n_lim:
        ax[2].set_title(f'PC{indx} ({len(current_cluster_df)} neurons)')
        spike_mean = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).mean(dim='individue')
        sem_firing = spike_ds.sel(individue=current_cluster_df['unit'].tolist()).reduce(sem, dim='individue')
        ax[2].plot(spike_ds.times, spike_mean, color=color, label='Random Delay')
        ax[2].fill_between(spike_ds.times, 
                        spike_mean-sem_firing,
                        spike_mean+sem_firing,
                        alpha=0.3, color=color
                        )
        ax[2].plot(spike_ds.times, spike_mean, color=color, label='Random Delay')
        
        if tracking_between_delay:
            spike_mean = spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()).mean(dim='individue')
            sem_firing = spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()).reduce(sem, dim='individue')
            
            ax[2].plot(spike_ds_fixed.times, spike_mean, color='orange', label='Fixed Delay')
            ax[2].fill_between(spike_ds.times, 
                            spike_mean-sem_firing,
                            spike_mean+sem_firing,
                            alpha=0.3, color='orange'
                            )
        
            metric_df = pd.concat([metric_df,
                                   compute_metrics(spike_ds.sel(individue=current_cluster_df['unit'].tolist()), 
                                                                          slice(time_window[0], time_window[1]), 
                                                                          label_dict={'label': f'PC{indx} neg',
                                                                                      'delay': 'Random Delay',
                                                                                      'new_id': tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['new_id'].tolist()})
                                   ])
            
            metric_df = pd.concat([metric_df,
                                   compute_metrics(spike_ds_fixed.sel(individue=tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['Unit2'].tolist()), 
                                                   slice(time_window[0], time_window[1]), 
                                                   label_dict={'label': f'PC{indx} neg',
                                                               'delay': 'Fixed Delay',
                                                               'new_id':tracking_df[tracking_df['Unit1'].isin(current_cluster_df['unit'].tolist())]['new_id'].tolist()})
                                   ])
            
        ax[2].set_ylim(ylim)
        
    else:
        ax_list[2] = None
        ax[2].spines['top'].set_visible(False)
        ax[2].spines['right'].set_visible(False)
        ax[2].spines['left'].set_visible(False)
        ax[2].spines['bottom'].set_visible(False)
        plt.setp(ax[2].get_xticklabels(), visible=False)
        ax[2].tick_params(axis='x', which='both', bottom=False)
        plt.setp(ax[2].get_yticklabels(), visible=False)
        ax[2].tick_params(axis='y', which='both', left=False)
        ax[2].text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')
        
    if tracking_between_delay:
        palette_dict = {'Fixed Delay': 'orange',
                        'Random Delay': color}
        sns.boxplot(metric_df, x='label', y=metric, hue='delay', ax=ax[3], palette=palette_dict)
      
        add_stats_on_boxplot(metric_df,
                            ax[3],  
                            x_label='label',
                            y_label=metric, 
                            hue_label='delay',
                            individu_label='new_id',
                            stats_func='t_test', 
                            paired=True,
                            stats_disp_style='simple',
                            modify_title=True,
                            significant_only=True)

    
    for current_ax in ax_list:
        if current_ax is None:
            continue
        current_ax.axvspan(0, 0.5, color='green', alpha=0.3)
        current_ax.axvspan(1.5, 2, color='green', alpha=0.3)
        if data_param_dict['delay'] == 'Fixed Delay':
            current_ax.axvspan(2.5, 2.65, color='red', alpha=0.3)
        
        elif data_param_dict['delay'] == 'Random Delay':
            if data_param_dict['pre_reward_duration'] == 400 or data_param_dict['pre_reward_duration'] == 'all':
                current_ax.axvspan(2.4, 2.55, color='red', alpha=0.3)
            if data_param_dict['pre_reward_duration'] == 900 or data_param_dict['pre_reward_duration'] == 'all':
                current_ax.axvspan(2.9, 3.05, color='red', alpha=0.3)
plt.legend()
fig.tight_layout()

# fig = plt.figure()
# fig.suptitle(f"{data_param_dict['data_set_mode']}, {data_param_dict['delay']}")
# ax = fig.add_subplot(111, projection='3d')

# # Plot the surface
# ax.plot(principal_components[:, 0], principal_components[:, 1], principal_components[:, 2])

# # Set labels
# ax.set_xlabel(f'PC1 ({round(ExpVar.loc[0, "explained_variance"]*100, 2)}% expl var)')
# ax.set_ylabel(f'PC2 ({round(ExpVar.loc[1, "explained_variance"]*100, 2)}% expl var)')
# ax.set_zlabel(f'PC3 ({round(ExpVar.loc[2, "explained_variance"]*100, 2)}% expl var)')
    
        
