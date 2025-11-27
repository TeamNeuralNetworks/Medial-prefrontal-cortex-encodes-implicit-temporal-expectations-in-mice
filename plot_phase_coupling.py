# -*- coding: utf-8 -*-
"""
Created on Wed Mar 26 12:49:35 2025

@author: Pierre.LE-CABEC
"""
import matplotlib.pyplot as plt
import numpy as np
# from astropy.stats.circstats import vonmisesmle
from multiprocessing import Pool, cpu_count
from tqdm import tqdm

from core.extraction.ephy_data_extraction import compute_ephy_data
# from core.plotting.plotting_toolbox import  move_and_arrange_figures

def plot_data(phase_amplitude_ds, window, data_type, band):
    if window is not None:
        phase_amplitude_ds = phase_amplitude_ds.sel(times=slice(window[0], window[1]))
    
    if data_type == 'phase_phase':
        fig, ax = plt.subplots()
        fig.suptitle(f'{band}, {label}, {window}')
        ax.set_ylabel(f'Mean phase of {band.split("_")[1]}')
        ax.set_xlabel(f'Phase of {band.split("_")[0]}')
        for mouse in phase_amplitude_ds.individue.data:
            phase1 = phase_amplitude_ds.sel(individue=mouse).sel(band=band.split('_')[0]).round(1).data.flatten()
            phase1_unique = np.unique(phase1)
            phase2 = phase_amplitude_ds.sel(individue=mouse).sel(band=band.split('_')[1]).round(1).data.flatten()
            phase2_unique = np.array([phase2[phase1 == current_phase].mean() for current_phase in phase1_unique])
            
            ax.plot(phase1_unique, phase2_unique, label=mouse)
        ax.set_ylim(-np.pi, np.pi)
        fig.legend()
    
    elif data_type == 'phase_amplitude':
        fig, ax = plt.subplots()
        fig.suptitle(f'{band}, {label}, {window}')
        ax.set_ylabel(f'Mean amplitude of {band.split("_")[1]}')
        ax.set_xlabel(f'Phase of {band.split("_")[0]}')
        for mouse in phase_amplitude_ds.individue.data:
            amplitude = phase_amplitude_ds.sel(individue=mouse).sel(data_type='amplitude').data.flatten()
            phase = phase_amplitude_ds.sel(individue=mouse).sel(data_type='phase').round(1).data.flatten()
            phase_unique = np.unique(phase)
            amplitude_unique = np.array([amplitude[phase == current_phase].mean() for current_phase in phase_unique])
            ax.plot(phase_unique, amplitude_unique, label=mouse)
        fig.legend()
    

def compute_ephy_data_wrapper(args):
    data_set_mode, delay, band, rewarad_center, pre_reward_duration, data_type = args
    
    phase_amplitude_ds = compute_ephy_data(data_set_mode=data_set_mode, 
                                            delay=delay, 
                                            band=band, 
                                            data_type=data_type, 
                                            reward_center=rewarad_center, 
                                            pre_reward_duration=pre_reward_duration)
    
    if phase_amplitude_ds is None:
        return
    
    return phase_amplitude_ds, data_set_mode, delay, band, rewarad_center, pre_reward_duration, data_type

if __name__ == "__main__":
    # window = (3.05, 9)
    window = None
    
    multi_process = False
    plot = True
    
    args = []
    for data_type in [
                      'phase_phase', 
                      'phase_amplitude'
                      ]:
        for rewarad_center in [
                                # True, 
                                False
                                ]:
            for band_phase in [
                                'Delta', 
                                'Theta', 
                                'Beta', 
                                'Gamma'
                                ]:
                for band_amplitude in [
                                        'Delta', 
                                        'Theta', 
                                        'Beta', 
                                        'Gamma'
                                        ]:
                    if band_phase == band_amplitude:
                        continue
                    band = f'{band_phase}_{band_amplitude}'
                    for data_set_mode, delay, pre_reward_duration, color, label in [
                                                                                    # ('P0_first', 'Random Delay', 'all', 'green', 'Variable delay'),                                                      
                                                                                    ('P0_first', 'Random Delay', 900, 'green', 'Variable delay 900'),
                                                                                    # ('P0_first', 'Random Delay', 400, 'blue', 'Variable delay 400'),
                                                                                    # ('P0_first', 'Fixed Delay', 'all', 'orange', 'Fixed delay'),
                                                                                    ]:
                        
                        args.append([data_set_mode, delay, band, rewarad_center, pre_reward_duration, data_type])
        
    if multi_process:
        with Pool(processes=cpu_count()) as pool:
            for phase_amplitude_ds, data_set_mode, delay, band, rewarad_center, pre_reward_duration, data_type in tqdm(pool.imap_unordered(compute_ephy_data_wrapper, args), total=len(args), desc="computing"):
                if plot:
                    plot_data(phase_amplitude_ds, window, data_type, band)
    else:
        for arg in tqdm(args, total=len(args), desc="Processing files"):
            try:
                phase_amplitude_ds, data_set_mode, delay, band, rewarad_center, pre_reward_duration, data_type = compute_ephy_data_wrapper(arg)
            except:
                pass
            if plot:
                plot_data(phase_amplitude_ds, window, data_type, band, )           

    
    # move_and_arrange_figures(1, 
    #                          nb_fig_layer=6, 
    #                          nb_of_row=2,)