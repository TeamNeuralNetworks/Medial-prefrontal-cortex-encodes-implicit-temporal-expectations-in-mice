# -*- coding: utf-8 -*-
"""
Created on Thu Sep  5 13:49:43 2024

@author: Pierre.LE-CABEC
"""

import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import sem
import seaborn as sns
from matplotlib.gridspec import GridSpec
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import add_band_to_plot, boxplot_style_dict, add_mean_median_boxplot, color_line_boxplot
from core.processing.compute_metrics import compute_metrics, get_phased_lock_neuron_df
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.structure.Expe_parameters import unit_summary_path

save_path = 'D:\PaperFede\Figures\Fig 4supp.pdf'
save_path = None

data_set_mode = 'P0_first'
zscore = False
display_mean_median = False
band = 'Delta'

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()

tracking_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_tracking.xlsx')
tracking_df['new_id'] = range(len(tracking_df))
cluster_df = pd.read_excel(r'D:/PaperFede/processed_data/spike/unit_cluster.xlsx')
cluster_df = cluster_df[cluster_df['delay'] == 'Random Delay']

spike_fixed_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                        convolved_spike=True,
                                        zscore=zscore, 
                                        pre_reward_duration='all', 
                                        reward_center=False, 
                                        delay='Fixed Delay',
                                        )
spike_fixed_ds = spike_fixed_ds.mean(dim='times')

spike_random_ds = compute_spiking_rate(data_set_mode=data_set_mode, 
                                        convolved_spike=True,
                                        zscore=zscore, 
                                        pre_reward_duration='all', 
                                        reward_center=False, 
                                        delay='Random Delay',
                                        )
spike_random_ds = spike_random_ds.mean(dim='times')

spike_fixed_ds = spike_fixed_ds.sel(individue=tracking_df['Unit2'].tolist())
spike_random_ds = spike_random_ds.sel(individue=tracking_df['Unit1'].tolist())

# spike_fixed_ds = spike_fixed_ds.sel(individue=[unit for unit in spike_fixed_ds.individue.data if unit not in tracking_df['Unit2'].tolist()])
# spike_random_ds = spike_random_ds.sel(individue=[unit for unit in spike_random_ds.individue.data if unit not in tracking_df['Unit1'].tolist()])



spike_fixed_ds = spike_fixed_ds.sel(individue=[ind for ind in pyramidal if ind in spike_fixed_ds.individue.values])
spike_random_ds = spike_random_ds.sel(individue=[ind for ind in pyramidal if ind in spike_random_ds.individue.values])

fixed_pourcentage_locked_df, fixed_mean_firing_df = get_phased_lock_neuron_df(spike_fixed_ds, additional_label_dict={'delay': 'Fixed Delay'})
# fixed_mean_firing_df['new_id'] = [tracking_df[tracking_df['Unit2']==unit]['new_id'].tolist()[0] for unit in fixed_mean_firing_df['units_id']]

random_pourcentage_locked_df, random_mean_firing_df = get_phased_lock_neuron_df(spike_random_ds, additional_label_dict={'delay': 'Random Delay'})
# random_mean_firing_df['new_id'] = [tracking_df[tracking_df['Unit1']==unit]['new_id'].tolist()[0] for unit in random_mean_firing_df['units_id']]

pourcentage_locked_df = pd.concat([fixed_pourcentage_locked_df, random_pourcentage_locked_df])
mean_firing_df = pd.concat([fixed_mean_firing_df, random_mean_firing_df])


fig, ax = plt.subplots(1, 5, figsize=(20, 6))
palette_dict = {'Fixed Delay': 'orange', 'Random Delay': 'green'}
sns.barplot(pourcentage_locked_df, x='band', y='pourcenage', hue='delay', ax=ax[0], palette=palette_dict)
ax[0].spines['top'].set_visible(False)
ax[0].spines['right'].set_visible(False)
for p in ax[0].patches:
    if p.get_height() == 0:
        continue
    ax[0].annotate(format(p.get_height(), '.1f'),  # Format the height with two decimals
                (p.get_x() + p.get_width() / 2., p.get_height()),  # Position the annotation
                ha = 'center', va = 'center',  # Align center
                xytext = (0, 9),  # Distance from bar to label
                textcoords = 'offset points') 
    

mean_firing_df['label'] = [np.nan]*len(mean_firing_df)
for delay in mean_firing_df['delay'].unique():
    for locked in mean_firing_df['locked'].unique():
        mean_firing_df.loc[(mean_firing_df['delay'] == delay) & (mean_firing_df['locked'] == locked), ['label']] = f'{delay} {locked}'

# mean_firing_df = mean_firing_df[mean_firing_df['locked'] == 'locked']

palette_dict = {'Fixed Delay locked': 'orange', 'Random Delay locked': 'green', 'Fixed Delay not locked': 'black', 'Random Delay not locked': 'grey'}
for indx, band in enumerate(mean_firing_df['band'].unique()):
    ax[indx+1].set_title(band)
    current_mean_firing_df = mean_firing_df[mean_firing_df['band']==band]
    sns.boxplot(current_mean_firing_df, x='label', y='firing_rate', hue='label', ax=ax[indx+1], palette=palette_dict, **boxplot_style_dict)
    add_stats_on_boxplot(current_mean_firing_df,
                        ax[indx+1],  
                        x_label='label',
                        y_label='firing_rate', 
                        # individu_label='new_id',
                        stats_func='t_test', 
                        paired=False,
                        stats_disp_style='star',
                        modify_title=False,
                        significant_only=True)
    
    if display_mean_median:
        add_mean_median_boxplot(ax[indx+1], current_mean_firing_df, 'label', 'firing_rate', palette_dict=palette_dict, display_line=False)
    
    color_line_boxplot(ax[indx+1], palette_dict)
plt.tight_layout()
