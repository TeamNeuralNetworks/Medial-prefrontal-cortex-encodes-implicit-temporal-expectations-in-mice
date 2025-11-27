# -*- coding: utf-8 -*-
"""
Created on Wed Sep  4 16:50:43 2024

@author: Pierre.LE-CABEC
"""

# -*- coding: utf-8 -*-
"""
Created on Fri Nov 10 16:27:42 2023

@author: Pierre.LE-CABEC
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import os

def drop_outliers_IQR(df, data_column_name):

   q1=df[data_column_name].quantile(0.25)

   q3=df[data_column_name].quantile(0.75)

   IQR=q3-q1

   not_outliers = df[~(df[data_column_name]>(q3+1.5*IQR))]
   outliers = df[(df[data_column_name]>(q3+1.5*IQR))]

   return not_outliers, outliers

def track_unit(metadata_summary_df_path, remove_duplicate, remove_outlier, plot):
    metadata_summary_df = pd.read_excel(metadata_summary_df_path).dropna(ignore_index=True) #dataFrame avec les info pour chaque unité
    tracking_df = pd.DataFrame()
    for mouse in metadata_summary_df['mouse'].unique(): # Iteration pour récupérer toutes les unité pour chaque souris
        current_metadata_summary_df = metadata_summary_df[metadata_summary_df['mouse']==mouse].reset_index()
        unit_id_list = []
        unit_delay_color = []
        unit_delay = []
        unit_position = np.zeros((len(current_metadata_summary_df), 16))
        for row_indx, row in current_metadata_summary_df.iterrows(): #chaque row correspond a 1 unité
            unit_id = row['unit_id']
            template_path = row['template_path'] #fichier excel qui correspond au template pour cette unité avec le dérouler du spike sur chaqune des électrode
            delay = row['delay'] #dans mon cas j'ai 2 délai qui correpsond à 2 jour différent
            template_df = pd.read_excel(template_path)
            unit_position[row_indx] = template_df.min() #je récupère uniquement la valeur min pour chaque électrode (max du spike)
            unit_id_list.append(unit_id)
            if delay == 'Fixed_Delay':
                unit_delay_color.append('#ff7f0e')
                unit_delay.append('Fixed')
            elif delay == 'Random_Delay':
                unit_delay_color.append('green')
                unit_delay.append('Random')
        
        pca = PCA(n_components=3) # Je fais une PCA avec toutes les unité pour 1 souri
        principal_components = pca.fit_transform(unit_position)
        
        if plot:
            fig= plt.figure(figsize=(12,8))
            ax = fig.add_subplot(111, projection='3d')
            ax.set_title(f'PCA of the relative position of all units\nMouse{mouse}')
            # Set labels for the axes
            ax.set_xlabel('Principal Component 1')
            ax.set_ylabel('Principal Component 2')
            ax.set_zlabel('Principal Component 3')
            ax.scatter(principal_components[:, 0],
                        principal_components[:, 1], 
                        principal_components[:, 2], 
                        color=unit_delay_color)
        
            for i, name in enumerate(unit_id_list):
                ax.text(principal_components[i, 0], principal_components[i, 1], principal_components[i, 2], name)
    
        distances = squareform(pdist(principal_components))
        pairs_1 = []
        pairs_delay_1 = []
        pairs_2 = []
        pairs_delay_2 = []
        min_distance = []
        for indx, current_distance in enumerate(distances):
            if indx+1 == len(distances):
                continue
            current_distance = current_distance[indx+1:]
            current_pair_indx = np.argmin(current_distance)
            min_distance_value = current_distance[current_pair_indx]
            current_pair_indx += indx+1
            current_pair_id = (unit_id_list[indx], unit_id_list[current_pair_indx])
            current_pair_delay = (unit_delay[indx], unit_delay[current_pair_indx])
            if 'Fixed' not in current_pair_delay or 'Random'not in current_pair_delay:
                continue
            min_distance.append(min_distance_value)
            pairs_1.append(current_pair_id[0])
            pairs_2.append(current_pair_id[1])
            pairs_delay_1.append(current_pair_delay[0])
            pairs_delay_2.append(current_pair_delay[1])
            
        current_tracking_df = pd.DataFrame({'Unit1': pairs_1, 'Delay1': pairs_delay_1 , 'Unit2': pairs_2, 'Delay2': pairs_delay_2, 'min_distance': min_distance})
        
        if remove_duplicate:
            value_counts = current_tracking_df['Unit2'].value_counts() #TODO make sure that 1 neuron is not paired with multiple neurons 
            values_occuring_multiple_times = value_counts[value_counts > 1]
            for duplicate_units in values_occuring_multiple_times.index.tolist():
                current_tracking_df_duplicate = current_tracking_df[current_tracking_df['Unit2'] == duplicate_units]
                row_to_remove = current_tracking_df_duplicate[~(current_tracking_df_duplicate['min_distance'] == current_tracking_df_duplicate['min_distance'].min())]
                current_tracking_df.drop(row_to_remove.index, inplace=True)
            
        
        if remove_outlier:
            current_tracking_df, outliers = drop_outliers_IQR(current_tracking_df, 'min_distance')
        
        if plot:
            plt.figure()
            plt.boxplot(current_tracking_df['min_distance'])
        
        tracking_df = pd.concat((tracking_df, current_tracking_df))
    return tracking_df

def manual_curation(tracking_df, unit_summary_plot_path):
    tracking_df.reset_index(inplace=True)
    curated_tracking_df = pd.DataFrame()
    for row_indx, unit_pair_row in tracking_df.iterrows():
        os.system(rf'start {unit_summary_plot_path}\Unit_{int(unit_pair_row["Unit1"])}.png')
        os.system(rf'start {unit_summary_plot_path}\Unit_{int(unit_pair_row["Unit2"])}.png')
        choice = input(f'Correct pair ({int(unit_pair_row["Unit1"])}-{int(unit_pair_row["Unit2"])})? (press "y" to accept "n"to reject pair)\n')
        while True:
            if choice == 'n':
                break
            elif choice == 'y':
                curated_tracking_df = pd.concat((curated_tracking_df, pd.DataFrame({'Unit1': [unit_pair_row['Unit1']],
                                                                                     'Delay1': [unit_pair_row['Delay1']],
                                                                                     'Unit2': [unit_pair_row['Unit2']],
                                                                                     'Delay2': [unit_pair_row['Delay2']],
                                                                                     'min_distance': [unit_pair_row['min_distance']],
                                                                                     })))
                break
            else:
                choice = input('Incorrect input. Press "y" to accept "n"to reject pair\n')

    return curated_tracking_df
            

# remove_duplicate = True
# remove_outlier = False
# plot = False
# metadata_summary_df_path = 'D:/PaperFede/processed_data/spike/All_units_summary.xlsx'
# tracking_df = track_unit(metadata_summary_df_path, remove_duplicate, remove_outlier, plot)
# tracking_df = manual_curation(tracking_df, r'D:\PaperFede\processed_data\spike\Unit_summary_plot\png_version')

# tracking_df.to_excel(r'D:\PaperFede\processed_data\spike\unit_tracking.xlsx')
tracking_df = pd.read_excel(r'D:\PaperFede\processed_data\spike\unit_tracking.xlsx')
tracking_df = manual_curation(tracking_df, r'D:\PaperFede\processed_data\spike\Unit_summary_plot\png_version')