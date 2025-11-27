# -*- coding: utf-8 -*-
"""
Created on Thu Sep  5 11:12:32 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import sem
import seaborn as sns
from matplotlib.gridspec import GridSpec

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot, add_mean_median_boxplot, color_line_boxplot
from core.processing.compute_metrics import compute_metrics
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

save_path = 'D:\PaperFede\Figures\Fig 4supp_zscored_version.pdf'
save_path = None

data_set_mode = 'P0_first'
zscore = False
plot_individue = False
metric='slope'
PC_metric = 'PC2 pos'
window=(0, 2.4)
bootstrap_data = False
stats=True,
display_mean_median=False

cluster_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_cluster_new.xlsx')
cluster_df = cluster_df[cluster_df['delay'] == 'Random Delay']
tracking_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_tracking.xlsx')
fig = plt.figure(figsize=(20, 6))
fig_box = plt.figure(figsize=(20, 6))

fig.suptitle('Fig 4supp. Tracking neuron accross day')
gs = GridSpec(2, 5, figure=fig)
gs_box = GridSpec(2, 5, figure=fig_box)
min_max = [0, 0]
ax_box_list = []
for pc_indx in range(5):
    for sing_indx, sign in enumerate(['pos', 'neg']):
        PC = f'PC{pc_indx+1} {sign}'
        
        ax = fig.add_subplot(gs[sing_indx, pc_indx])
        ax_box = fig_box.add_subplot(gs_box[sing_indx, pc_indx])
        
        # unit_list = cluster_df[cluster_df['PC']==PC]['unit_id']
        if sign == 'pos':
            unit_list = cluster_df[(cluster_df['best_component']==pc_indx) & (cluster_df['pearson_coef']>0)]['unit']
        elif sign == 'neg':
            unit_list = cluster_df[(cluster_df['best_component']==pc_indx) & (cluster_df['pearson_coef']<0)]['unit']
        if len(unit_list) == 0:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(False)
            plt.setp(ax.get_xticklabels(), visible=False)
            ax.tick_params(axis='x', which='both', bottom=False)
            plt.setp(ax.get_yticklabels(), visible=False)
            ax.tick_params(axis='y', which='both', left=False)
            ax.text(0.05, 0.5, "Not enough unit correlated", fontweight='bold')
            continue
        
        unit_df = tracking_df[tracking_df['Unit1'].isin(unit_list)][['Unit1', 'Unit2']]
        unit_df['new_id'] = range(len(unit_df))
         
        
        spike_fixed_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                                convolved_spike=True,
                                                zscore=zscore, 
                                                pre_reward_duration='all', 
                                                reward_center=False, 
                                                delay='Fixed Delay',
                                                )
        
        spike_fixed_ds = spike_fixed_ds.sel(times=slice(0.2, 8.8))
        spike_fixed_ds = spike_fixed_ds.sel(individue=unit_df['Unit2'].tolist())
        
        spike_random_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                                convolved_spike=True,
                                                zscore=zscore, 
                                                pre_reward_duration='all', 
                                                reward_center=False, 
                                                delay='Random Delay',
                                                )
        
        spike_random_ds = spike_random_ds.sel(times=slice(0.2, 8.8))
        spike_random_ds = spike_random_ds.sel(individue=unit_df['Unit1'].tolist())
        
        if metric is not None:
            if window is None:
                window = (0, 9)
            
            label_dict = {'delay': 'Random Delay'}
            if not bootstrap_data:
                label_dict['new_id'] = unit_df['new_id'].tolist()
            metric_df = compute_metrics(spike_random_ds, slice(window[0], window[1]), label_dict=label_dict, bootstrap_data=bootstrap_data)
            label_dict['delay'] = 'Fixed Delay'
            metric_df = pd.concat([metric_df, compute_metrics(spike_fixed_ds, slice(window[0], window[1]), label_dict=label_dict, bootstrap_data=bootstrap_data)])
        
        
        if plot_individue:
            for row_indew, row in unit_df.iterrows():
                unit_random = row['Unit1']
                unit_fixed = row['Unit2']
                current_spike_fixed_ds = spike_fixed_ds.sel(individue=unit_fixed)
                current_spike_random_ds = spike_random_ds.sel(individue=unit_random)
                
                fig_individue, ax_individue = plt.subplots()
                if zscore:
                    ax_individue.set_ylabel('Zscored firing rate')
                else:
                    ax_individue.set_ylabel('Firing rate (spikes/s)')
                ax_individue.set_xlabel('Time (s)')
        
                ax_individue.set_title(f'Unit {unit_random}/{unit_fixed}  {PC}')
        
                ax_individue.plot(current_spike_fixed_ds.times, current_spike_fixed_ds, color='orange', label=f'Fixed {unit_fixed}')
                ax_individue.plot(current_spike_random_ds.times, current_spike_random_ds, color='green', label=f'Random {unit_random}')
                
                add_band_to_plot(ax_individue, 
                                  reward_centered=False,
                                  pre_reward_duration='all', 
                                  delay='all',
                                  )
                
        
                ax_individue.legend()
        
        
        if zscore:
            ax.set_ylabel('Zscored firing rate')
        else:
            ax.set_ylabel('Firing rate (spikes/s)')
        ax.set_xlabel('Time (s)')
        ax.set_title(PC)
        fixe_mean = spike_fixed_ds.mean(dim='individue')
        fixe_sem = spike_fixed_ds.reduce(sem, dim='individue')
        ax.plot(spike_fixed_ds.times, fixe_mean, color='orange', label=f'Fixed n={len(spike_fixed_ds.individue)}')
        ax.fill_between(spike_fixed_ds.times,
                        fixe_mean-fixe_sem,
                        fixe_mean+fixe_sem,
                        alpha=0.3, color='orange')
        
        random_mean = spike_random_ds.mean(dim='individue')
        random_sem = spike_random_ds.reduce(sem, dim='individue')
        ax.plot(spike_random_ds.times, random_mean, color='green', label=f'Random n={len(spike_random_ds.individue)}')
        ax.fill_between(random_mean.times,
                        random_mean-random_sem,
                        random_mean+random_sem,
                        alpha=0.3, color='green')
        
        add_band_to_plot(ax, 
                          reward_centered=False,
                          pre_reward_duration='all', 
                          delay='all',
                          )
        
        ax.legend()
        
        if metric is not None:
            ax_box.set_title(f'{PC}\n{metric} from {window[0]} to {window[1]}')
            palette_dict = {'Random Delay': 'green', 'Fixed Delay': 'orange'}
            hue_order = ['Random Delay', 'Fixed Delay']
            sns.boxplot(metric_df, x='delay', y=metric, hue='delay', ax=ax_box, palette=palette_dict, hue_order=hue_order)
            if bootstrap_data:
                stats_func = 'effect_size'
                paired = False
            else:
                stats_func = 't_test'
                paired = True
                
            add_stats_on_boxplot(metric_df,
                                ax_box,  
                                x_label='delay',
                                y_label=metric, 
                                individu_label='new_id',
                                stats_func=stats_func, 
                                paired=paired,
                                stats_disp_style='simple',
                                modify_title=True,
                                significant_only=True)
            
            color_line_boxplot(ax_box, palette_dict)
            if display_mean_median:
                add_mean_median_boxplot(ax_box, metric_df, 'delay', metric, palette_dict=palette_dict, display_line=False)
            
            default_color_list = plt.rcParams['axes.prop_cycle'].by_key()['color']
            for indx, (new_id, current_metric_df) in enumerate(metric_df.groupby(['new_id'])):
                individual_point = [float(current_metric_df[current_metric_df['delay'] == label][metric].iloc[0]) for label in hue_order if (current_metric_df['delay'] == label).any()]
                if indx >= len(default_color_list):
                    indx = indx - (len(default_color_list)*(indx// len(default_color_list)))
                color = default_color_list[indx]
                # ax_box.scatter(range(len(individual_point)), individual_point, color=color, zorder=5, label=new_id[0])
                ax_box.plot(range(len(individual_point)), individual_point, color=color, zorder=6)
            
            if ax_box.get_ylim()[0] < min_max[0]:
                min_max[0] = ax_box.get_ylim()[0]
            if ax_box.get_ylim()[1] > min_max[1]:
                min_max[1] = ax_box.get_ylim()[1]
            ax_box_list.append(ax_box)

for ax in ax_box_list:
    ax.set_ylim(min_max)
    
plt.tight_layout()

if save_path is not None:
    fig.savefig(save_path)

