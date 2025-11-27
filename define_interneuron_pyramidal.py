# -*- coding: utf-8 -*-
"""
Created on Fri Aug 30 11:29:13 2024

@author: Pierre.LE-CABEC
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from core.structure.Expe_parameters import unit_summary_path

class LassoSelector:
    def __init__(self, ax):
        self.ax = ax
        self.lasso = None
        self.selected_points = []

        self.scatter = ax.scatter([], [], marker='o', color='blue')
        self.ax.figure.canvas.mpl_connect('button_press_event', self.on_press)
        self.ax.figure.canvas.mpl_connect('motion_notify_event', self.on_motion)
        self.ax.figure.canvas.mpl_connect('button_release_event', self.on_release)

    def on_press(self, event):
        if event.button == 1:  # Left mouse button
            self.lasso = [(event.xdata, event.ydata)]
            self.selected_points = []

    def on_motion(self, event):
        if self.lasso:
            self.lasso.append((event.xdata, event.ydata))
            self.select_points_in_lasso()

    def on_release(self, event):
        if event.button == 1:  # Left mouse button
            if self.lasso:
                self.lasso.append((event.xdata, event.ydata))
                self.lasso = None
                print("\nSelected Points:")
                print(self.unit_selected)
                
                unit_summary_df['interneuron'] = unit_summary_df['unit_id'].isin(self.unit_selected)
                if save:
                    unit_summary_df.to_excel(unit_summary_path, index=False)
                    
    def select_points_in_lasso(self):
        if self.lasso:
            x1, y1 = self.lasso[0]
            x2, y2 = self.lasso[-1]  # Use the last point as the end of the lasso
            selected_indices = [i for i, (x, y) in enumerate(zip(first_dim, second_dim)) if
                               min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)]

            selected_points = [(first_dim[i], second_dim[i]) for i in selected_indices]

            self.selected_points = selected_points
            self.unit_selected = [unit_id[i] for i in selected_indices]
            if self.unit_selected:
                xs, ys = zip(*selected_points)  # Unpack x and y coordinates
                self.scatter.set_offsets(selected_points)
                self.scatter.set_color('red')
                self.ax.figure.canvas.draw()


save = False

metrics_to_plot = ['peak_to_valley', 'half_width']

unit_summary_df = pd.read_excel(unit_summary_path)
template_metrics_df = unit_summary_df[['unit_id', 'peak_to_valley', 'peak_trough_ratio', 'half_width', 'repolarization_slope', 'recovery_slope']].dropna()

fig = plt.figure(figsize=(12,8))
if len(metrics_to_plot) == 2:
    ax = fig.add_subplot(111)
    ax.set_title(f'Units {metrics_to_plot[0]} vs {metrics_to_plot[1]}')
    first_dim = np.array(template_metrics_df[metrics_to_plot[0]].tolist())
    ax.set_xlabel(metrics_to_plot[0])
    second_dim = np.array(template_metrics_df[metrics_to_plot[1]].tolist())
    ax.set_ylabel(metrics_to_plot[1])
    ax.scatter(first_dim,
               second_dim)
    unit_id = np.array(template_metrics_df['unit_id'])
    
    lasso_selector = LassoSelector(ax)

    
elif len(metrics_to_plot) == 3:
    ax = fig.add_subplot(111, projection='3d')
    ax.set_title(f'Units {metrics_to_plot[0]} vs {metrics_to_plot[1]} vs {metrics_to_plot[2]}')
    first_dim = template_metrics_df[metrics_to_plot[0]].tolist()
    ax.set_xlabel(metrics_to_plot[0])
    second_dim = template_metrics_df[metrics_to_plot[1]].tolist()
    ax.set_ylabel(metrics_to_plot[1])
    third_dim = template_metrics_df[metrics_to_plot[2]].tolist()
    ax.set_zlabel(metrics_to_plot[2])
    ax.scatter(first_dim,
               second_dim, 
               third_dim)


