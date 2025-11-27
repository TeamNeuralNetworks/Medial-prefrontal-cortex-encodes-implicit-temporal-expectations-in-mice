# -*- coding: utf-8 -*-
"""
Created on Wed Aug 21 10:10:50 2024

@author: Pierre.LE-CABEC
"""
from viziphant.rasterplot import rasterplot_rates
from elephant import kernels, statistics
import matplotlib.pyplot as plt
import quantities as pq
import numpy as np

from core.extraction.extracte_spiking_rate import compute_spiking_rate
from core.plotting.plotting_toolbox import PlottingToolboxGUI

data_param_dict = {'data_set_mode': 'P0_first',
                    'delay': 'Random Delay',
                    'convolved_spike': True,
                    'zscore': False,
                    'pre_reward_duration': 'all',
                    'reward_center': False,
                    # 'fake': False,
                    }


final_spike_data_dict = compute_spiking_rate(**data_param_dict,
                                            save=False,
                                            return_spike_train=True,
                                            )

# for unit in [31, 42, 61, 50]:
for unit in [31, 50, 42, 61]:
# for unit in final_spike_data_dict.keys():
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.suptitle(unit)
    ax.axvspan(0, 0.5, color='g', alpha=0.3)
    ax.axvspan(1.5, 2, color='g', alpha=0.3)
    for pre_reward_duration in set(final_spike_data_dict[unit]['pre_reward_duration_list']):
        ax.axvspan(2+(pre_reward_duration/1000), 2.15+(pre_reward_duration/1000), color='r', alpha=0.3)
    rasterplot_rates(final_spike_data_dict[unit]['spike_train_list'], ax=ax, markerargs={'marker': '|'})
    plt.savefig(fr'\\EQUIPE2-NAS1\Pierre.LE-CABEC\Manuscrit\fig\results\paper fede\Raster_unit{unit}.pdf')
# move_and_arrange_figures = PlottingToolboxGUI(layer=1, nb_fig_layer=8, nb_of_row=2, change_lim_window=True)