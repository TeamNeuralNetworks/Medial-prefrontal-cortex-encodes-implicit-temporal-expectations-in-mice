# -*- coding: utf-8 -*-
"""
Created on Mon Sep  2 16:14:09 2024

@author: Pierre.LE-CABEC
"""

import os 
import matplotlib.pyplot as plt
import numpy as np

from core.extraction.ephy_data_extraction import extract_raw_sig, extract_oscillation, compute_ephy_data
from core.plotting.plotting_toolbox import add_band_to_plot, move_and_arrange_figures

good_channel_for_lfp = [8, 9, 10, 11, 12, 13, 14, 15]

ephy_folder_path = r'D:\PaperFede\raw_data\Ephy\Group 17\6457 (CM16-Buz - Female)\Random Delay\P0\No Stim'

ephy_files_path_list = [f for f in os.listdir(ephy_folder_path) if f.endswith('.rbf')]
ephy_files_path_list.sort()
ephy_files_path_list = [fr'{ephy_folder_path}\{f}' for f in ephy_files_path_list]

raw_sig_list = []

bad_index = [5, 6, 17, 24, 31, 35, 36, 56, 59]
for indx, file in enumerate(ephy_files_path_list):
    if indx in bad_index:
        continue
    raw_sig, map_times, _ = extract_raw_sig(file, 'LFP')
    raw_sig = np.median(raw_sig, axis=1)*1000
    raw_sig_list.append(raw_sig)
    fig, ax = plt.subplots()
    ax.set_title(f'A. Raw signal (Mouse 174 trial {indx+1})')
    ax.set_ylabel('Amplitude (mV)')
    ax.set_xlabel('Time (s)')
    ax.plot(map_times, raw_sig)
    add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay="Random Delay")

# fig, ax = plt.subplots()
# raw_sig = np.mean(raw_sig_list, axis=0)
# ax.set_title('A. Raw signal (Mouse 174 Mean)')
# ax.set_ylabel('Amplitude (mV)')
# ax.set_xlabel('Time (s)')
# ax.plot(map_times, raw_sig)
# add_band_to_plot(ax, reward_centered=False, pre_reward_duration='all', delay="Random Delay")

move_and_arrange_figures(layer=2, nb_fig_layer=30, nb_of_row=4)
