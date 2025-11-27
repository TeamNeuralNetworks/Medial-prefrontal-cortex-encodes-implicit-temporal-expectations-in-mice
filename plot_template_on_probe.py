# -*- coding: utf-8 -*-
"""
Created on Wed Oct 30 14:23:27 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import probeinterface as pi

y_scale = 25
x_scale = 4

unit_template_path = 'D:/PaperFede/processed_data/spike/Template/Unit_50_(org_id_53)_173.xlsx'
probe_map_path = 'D:/PaperFede/processed_data/spike/probes_map/CM16_Buz_Sparse.json'
unit_template_df = pd.read_excel(unit_template_path)

probe = pi.io.read_probeinterface(probe_map_path)
probe = probe.probes[0]

fig, ax = plt.subplots(figsize=(8, 10))
ax.set_title('Template of unit 50 projected on the shank 1')
for indx, channel in enumerate(probe.contact_ids):
    waveform = unit_template_df[int(channel)]
    if (waveform == 0).all():
        continue
    
    channel_position = probe.contact_positions[indx]
    waveform = np.array(waveform)+channel_position[1]*y_scale
    
    
    x = np.arange(channel_position[0]*x_scale, len(waveform)+channel_position[0]*x_scale)
    
    ax.plot(x, waveform, label=f'Channel {int(channel)+1}')

plt.legend()
plt.tight_layout()
