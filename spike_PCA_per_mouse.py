# -*- coding: utf-8 -*-
"""
Created on Tue Aug 20 10:12:31 2024

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
from scipy.stats import sem
import seaborn as sns

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot

def plot_spike_pc(spike_ds, cluster_df, title=None, plot=True, color='green'):
    neuron_per_PC_dict = {'PC': [], 'count': [], 'pourcentage': []}
    
    if plot:
        fig = plt.figure(figsize=(20, 6))
        if title is not None:
            fig.suptitle(title)
        gs = GridSpec(2, 6, figure=fig)
    for pc_indx in range(5):
        for sing_indx, sign in enumerate(['pos', 'neg']):
            PC = f'PC{pc_indx+1} {sign}'
            
            if plot:
                ax = fig.add_subplot(gs[sing_indx, pc_indx])
                
            unit_list = cluster_df[cluster_df['PC']==PC]['unit_id']
            current_PC_spike_ds = spike_ds.sel(individue=[unit for unit in unit_list if unit in spike_ds.individue.data])
            
            if len(current_PC_spike_ds) == 0:
                if plot:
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
            
            neuron_per_PC_dict['PC'].append(PC)
            neuron_per_PC_dict['count'].append(len(current_PC_spike_ds.individue))
            neuron_per_PC_dict['pourcentage'].append(round((len(current_PC_spike_ds.individue)/len(unit_list))*100))
            
            if plot:
                ax.set_ylabel('Firing rate (spikes/s)')
                ax.set_xlabel('Time (s)')
                ax.set_title(PC)
                
                random_mean = current_PC_spike_ds.mean(dim='individue')
                random_sem = current_PC_spike_ds.reduce(sem, dim='individue')
                ax.plot(current_PC_spike_ds.times, random_mean, color=color, label=f'Random n={len(current_PC_spike_ds.individue)}')
                ax.fill_between(random_mean.times,
                                random_mean-random_sem,
                                random_mean+random_sem,
                                alpha=0.3, color=color)
                
                add_band_to_plot(ax, 
                                  reward_centered=False,
                                  pre_reward_duration='all', 
                                  delay='all',
                                  )
            if plot:
                ax.legend()
        
    neuron_per_PC_dict['mouse'] = [title]*len(neuron_per_PC_dict['count'])
    return pd.DataFrame(neuron_per_PC_dict)

data_set_mode = 'P0_first'
zscore = False
track_neuron = False
plot_cluster = False

tracking_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_tracking.xlsx')

clustering_method = 'pearson_corr' #PCA_weight, pearson_corr

for delay, pre_reward_duration, color in [
                                            ('Random Delay', 400, 'green'), 
                                            ('Random Delay', 900, 'blue'), 
                                            # ('Random Delay', 'all', 'green'), 
                                            ('Fixed Delay', 'all',  'orange')
                                            ]:
    cluster_df = pd.read_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{delay}_{pre_reward_duration}_{clustering_method}.xlsx')
    
    cluster_df = pd.read_excel(rf'D:/PaperFede/processed_data/spike/unit_cluster_{clustering_method}.xlsx')
    cluster_df = cluster_df[(cluster_df['delay'] == delay) & (cluster_df['pre_reward_duration'] == pre_reward_duration)]
    
    if track_neuron:
        cluster_df = cluster_df[cluster_df['unit_id'].isin(tracking_df['Unit1'])]
    
    spike_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                            convolved_spike=True,
                                            zscore=zscore, 
                                            pre_reward_duration=pre_reward_duration, 
                                            reward_center=False, 
                                            delay=delay,
                                            )
    
    spike_ds = spike_ds.sel(times=slice(0.2, 8.8))
    if track_neuron:
        spike_ds = spike_ds.sel(individue=tracking_df['Unit1'].tolist())
    
    # if plot_cluster:
    plot_spike_pc(spike_ds, cluster_df, title='all mice')
    plt.tight_layout()
    
    neuron_per_PC_dict = pd.DataFrame()
    for mouse in set(spike_ds.mouse.data):
        print(mouse)
        current_mouse_spike_ds = spike_ds.sel(individue=spike_ds.mouse == mouse)
        neuron_per_PC_dict = pd.concat([neuron_per_PC_dict, 
                                        plot_spike_pc(current_mouse_spike_ds, 
                                                      cluster_df, 
                                                      title=f'{mouse}_{delay}_{pre_reward_duration}', 
                                                      plot=plot_cluster, 
                                                      color=color)])
        plt.tight_layout()
    
    
    
    neuron_per_PC_dict.sort_values(by='PC', inplace=True)
    fig, ax = plt.subplots(figsize=(15, 12))
    title = f'Pourcentage of neuron per PC comming from each mice\n{delay}_{pre_reward_duration}'
    if track_neuron:
        title = f'{title}\nTracked neuron only'
    fig.suptitle(title)
        
    sns.barplot(neuron_per_PC_dict, x='PC', y='pourcentage', hue='mouse', ax=ax, palette={f'6409_{delay}_{pre_reward_duration}': 'red', 
                                                                                        f'6456_{delay}_{pre_reward_duration}': 'green',
                                                                                        f'6401_{delay}_{pre_reward_duration}': 'orange',
                                                                                        f'6924_{delay}_{pre_reward_duration}': 'purple',
                                                                                        f'174_{delay}_{pre_reward_duration}': 'cyan',
                                                                                        f'6457_{delay}_{pre_reward_duration}': 'magenta',
                                                                                        f'6928_{delay}_{pre_reward_duration}': 'yellow',
                                                                                        f'173_{delay}_{pre_reward_duration}': 'blue'})
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    for p in ax.patches:
        if p.get_height() == 0:
            continue
        ax.annotate(format(p.get_height(), '.0f'),  # Format the height with two decimals
                    (p.get_x() + p.get_width() / 2., p.get_height()),  # Position the annotation
                    ha = 'center', va = 'center',  # Align center
                    xytext = (0, 9),  # Distance from bar to label
                    textcoords = 'offset points') 
    
    for PC_number in range(len(neuron_per_PC_dict['PC'].unique())):
        if PC_number == len(neuron_per_PC_dict['PC'].unique())-1:
            continue
        ax.axvline(PC_number+0.5, color='k', linestyle='--')
    # move_and_arrange_figures(2, nb_fig_layer=4, nb_of_row=2)
    plt.tight_layout()