# -*- coding: utf-8 -*-
"""
Created on Fri Aug 30 14:17:11 2024

@author: Pierre.LE-CABEC
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import sem
from matplotlib.gridspec import GridSpec


from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot
from core.plotting.plotting_toolbox import  add_band_to_plot, color_line_boxplot, add_mean_median_boxplot
from core.structure.Expe_parameters import unit_summary_path

save_path = 'D:\PaperFede\Figures\Fig 3supp.pdf'

convolved_spike = True
zscore = False

display_mean_median = False

unit_summary_df = pd.read_excel(unit_summary_path)
pyramidal = unit_summary_df[~unit_summary_df['interneuron']]['unit_id'].unique()
interneuron = unit_summary_df[unit_summary_df['interneuron']]['unit_id'].unique()

spike_ds = compute_spiking_rate(data_set_mode='P0_first', 
                                bins_size_s=0.05, 
                                convolved_spike=convolved_spike, 
                                zscore=zscore, 
                                pre_reward_duration='all', 
                                reward_center=False, 
                                delay='Random Delay',
                                compute_phase_lock=False,
                                )

spike_ds = spike_ds.sel(times=slice(0.2, 9-0.2))
pyramidal_spike_ds = spike_ds.sel(individue=[ind for ind in pyramidal if ind in spike_ds.individue.values]) #selecting only pyramidal cell
intereuron_spike_ds = spike_ds.sel(individue=[ind for ind in interneuron if ind in spike_ds.individue.values]) #selecting only interneuron cell

mean_pyramidal_spike_ds = pyramidal_spike_ds.mean(dim='individue')
sem_pyramidal_spike_ds = pyramidal_spike_ds.reduce(sem, dim='individue')

mean_intereuron_spike_ds = intereuron_spike_ds.mean(dim='individue')
sem_intereuron_spike_ds = intereuron_spike_ds.reduce(sem, dim='individue')

fig = plt.figure(figsize=(12, 6))
gs = GridSpec(2, 3, figure=fig)


ax1 = fig.add_subplot(gs[0, :2])
ax1.set_title('Ai.', loc='left', fontweight='bold')
ax1.set_ylabel('Firing rate (spikes/s)')
ax1.set_xlabel('Time (s)')

ax1.plot(mean_pyramidal_spike_ds.times, mean_pyramidal_spike_ds, color='brown', label="pyramidal")
ax1.fill_between(mean_pyramidal_spike_ds.times, 
        mean_pyramidal_spike_ds-sem_pyramidal_spike_ds, 
        mean_pyramidal_spike_ds+sem_pyramidal_spike_ds, 
        color='brown', alpha=0.3)

ax1.plot(mean_intereuron_spike_ds.times, mean_intereuron_spike_ds, color='b', label="interneuron")
ax1.fill_between(mean_intereuron_spike_ds.times, 
        mean_intereuron_spike_ds-sem_intereuron_spike_ds, 
        mean_intereuron_spike_ds+sem_intereuron_spike_ds, 
        color='b', alpha=0.3)

add_band_to_plot(ax1, reward_centered=False, pre_reward_duration='all', delay='Random Delay', plot_cues=True, plot_stim=False)
ax1.legend()

unit_summary_df['interneuron'] = unit_summary_df['interneuron'].replace({True: 'interneuron', False: 'pyramidal'})
unit_summary_df = unit_summary_df.rename(columns={'interneuron': 'Cell type'})
unit_summary_df['peak_to_valley'] = unit_summary_df['peak_to_valley']*1000
unit_summary_df['half_width'] = unit_summary_df['half_width']*1000
ax2 = fig.add_subplot(gs[1, :2])
ax2.set_title('Bi.', loc='left', fontweight='bold')
sns.scatterplot(unit_summary_df, x='peak_to_valley', y='half_width', hue='Cell type', palette={'interneuron': 'b', 'pyramidal': 'brown'})
ax2.set_ylabel('peak to valley (ms)')
ax2.set_xlabel('half width (ms)')
ax2.legend()

ax3 = fig.add_subplot(gs[0, -1])
ax3.set_title('Aii.', loc='left', fontweight='bold')
mean_pyramidal_spike_ds = pyramidal_spike_ds.mean(dim='times').to_dataframe()
mean_pyramidal_spike_ds['cell_type'] = ['pyramidal']*len(mean_pyramidal_spike_ds)
mean_intereuron_spike_ds = intereuron_spike_ds.mean(dim='times').to_dataframe()
mean_intereuron_spike_ds['cell_type'] = ['interneuron']*len(mean_intereuron_spike_ds)

firing_rate_df = pd.concat([mean_pyramidal_spike_ds, mean_intereuron_spike_ds])

palette_dict = {'pyramidal': 'brown', 'interneuron': 'b'}

sns.boxplot(firing_rate_df, x='cell_type', y='P0_first', ax=ax3, hue='cell_type', palette=palette_dict)

if display_mean_median:
    add_mean_median_boxplot(ax3, firing_rate_df, 'cell_type', 'P0_first', text_color='white', display_line=False, palette_dict=palette_dict)
    
add_stats_on_boxplot(firing_rate_df,
                    ax3,  
                    x_label='cell_type',
                    y_label='P0_first', 
                    stats_func='t_test', 
                    paired=False,
                    stats_disp_style='simple',
                    significant_only=False)

color_line_boxplot(ax3, palette_dict)


fig.tight_layout()

if save_path is not None:
    fig.savefig(save_path)