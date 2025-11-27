# -*- coding: utf-8 -*-
"""
Created on Thu Aug 22 18:06:38 2024

@author: Pierre.LE-CABEC
"""
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch
import seaborn as sns
import tkinter as tk
import tkinter.ttk as ttk

from core.plotting.add_stats_on_boxplot import add_stats_on_boxplot

def get_plot_number_as_letter(indx):
    if indx == 0:
        return 'i.'
    elif indx == 1:
        return 'ii.'
    elif indx == 2:
        return 'iii.'
    elif indx == 3:
        return 'iv.'
    elif indx == 4:
        return 'v.'
    elif indx == 5:
        return 'vi.'
    elif indx == 6:
        return 'vii.'
    elif indx == 7:
        return 'viii.'
    elif indx == 8:
        return 'ix.'
    elif indx == 9:
        return 'x.'

def add_mean_median_boxplot(ax, metric_df, group_label, metric_label, display_mean=True, display_median=True, palette_dict=None, text_color='k', display_line=True):
    means = metric_df.groupby(group_label)[metric_label].mean().reset_index()
    median = metric_df.groupby(group_label)[metric_label].median().reset_index()
    tick_label_position = ax.get_xticklabels()
    for (index, row_mean), (index, row_median) in zip(means.iterrows(), median.iterrows()):
        for current_tick_label in tick_label_position:
            if current_tick_label.get_text() == str(row_mean[group_label]):
                current_position = current_tick_label.get_position()[0]
        
        if display_mean:
            ax.text(current_position, row_mean[metric_label], f'mean: {row_mean[metric_label]:.3f}', color=text_color, ha='center', va='bottom', fontweight='bold')
        if display_median:
            ax.text(current_position, row_median[metric_label], f'median: {row_median[metric_label]:.3f}', color=text_color, ha='center', va='top', fontweight='bold')
        
        if display_line:
            if palette_dict is None:
                color = None
            else:
                color = palette_dict[str(row_mean[group_label])]
            ax.axhline(row_mean[metric_label], color=color, linestyle='--')
    

def color_line_boxplot(ax, pallet_dict=None, data=None, x=None, y=None, hue=None, median_color='white', base_color=None, median_width=3, flier_size=10, whisker_caps_width=2):
    
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    
    x_order = ax.get_xticklabels()
    x_order_text = [text.get_text() for text in x_order]

    if hue is not None:
        hue_order_text = data[hue].unique()
    
    if hue is None:
        hue_order_text = [None]
    
    indx_line = 0
    indx_patch = 0
    for hue_label in hue_order_text:
        for x_label in x_order_text:
            if hue is None:
                label = x_label
            else:
                label = f'{x_label} {hue_label}'
            
            if pallet_dict is None:
                color = None
            else:
                try:
                    if hue is None:
                        color = pallet_dict[x_label]
                    else:
                        color = pallet_dict[f'{x_label}_{hue_label}']
                except KeyError:
                    color = base_color
            
            current_line_set = ax.lines[indx_line: indx_line+6]
            
            current_line_set[5].set_markersize(flier_size)
            if color is not None:
                current_line_set[5].set_markeredgecolor(color)
                current_line_set[5].set_markerfacecolor(color)
            
            current_line_set[4].set_c(median_color)#set medial color
            current_line_set[4].set_linewidth(median_width)
            
            for whisker_caps in current_line_set[:4]:
                if color is not None:
                    whisker_caps.set_c(color)
                whisker_caps.set_linewidth(whisker_caps_width)
            
            boxes = [patch for patch in ax.get_children() if isinstance(patch, PathPatch)][indx_patch]
            if color is not None:
                boxes.set_facecolor(color)
            boxes.set_label(label)
            boxes.set_linewidth(0)
            
            indx_line += 6
            indx_patch += 1
            
    if ax.legend_ is not None:
        ax.legend_.remove()  # Removes the legend


def plot_boxplot(df, x, y, hue=None, ax=None, palette_dict=None, base_color=None, 
                 stats=True, stats_func='t_test', paired=False, 
                 individue_label='individue', stats_disp_style='simple',
                 modify_title=True, significant_only=False,
                 median_color='white', median_width=3, flier_size=10, whisker_caps_width=2):
    
    if ax is None:
        fig, ax = plt.subplots()
    
    sns.boxplot(data=df, x=x, y=y, hue=hue, ax=ax, palette='dark:black' if base_color in ['k', 'black'] else base_color)
    
    if stats:
        add_stats_on_boxplot(df,
                            ax, 
                            x,
                            y, 
                            hue,
                            individu_label=individue_label,  
                            stats_func=stats_func, 
                            paired=paired,
                            stats_disp_style=stats_disp_style,
                            modify_title=modify_title,
                            significant_only=significant_only)
        
    color_line_boxplot(ax, palette_dict, data=df, x=x, y=y, hue=hue, 
                        median_color=median_color, base_color=base_color, median_width=median_width, 
                        flier_size=flier_size, whisker_caps_width=whisker_caps_width)

    return ax

def add_band_to_plot(ax, reward_centered, pre_reward_duration, delay=None, plot_reward=True, plot_cues=True, plot_stim=False, alpha=0.2, reward_style='span'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_xlim(ax.dataLim.x0, ax.dataLim.x1)
    if not reward_centered:
        if plot_cues:
            ax.axvspan(0, 0.5, color='green', alpha=alpha+0.1, linewidth=0)
            ax.axvspan(1.5, 2, color='green', alpha=alpha+0.1, linewidth=0)
        
        if delay is not None and plot_reward:
            if delay == 'Fixed Delay' or delay == 'all':
                if reward_style =='span':
                    ax.axvspan(2.5, 2.65, color='red', alpha=alpha, linewidth=0)
                elif reward_style =='line':
                    ax.axvline(2.5, color='red', linestyle='--', alpha=0.3)
                    
            if delay == 'Random Delay' or delay == 'training' or delay == 'all':
                if pre_reward_duration != 'all':
                    if reward_style =='span':
                        ax.axvspan(2+(pre_reward_duration/1000), 2.15+(pre_reward_duration/1000), color='red', alpha=alpha, linewidth=0)
                    elif reward_style =='line':
                        ax.axvline(2+(pre_reward_duration/1000), color='red', linestyle='--', alpha=0.5)
                else:
                    if reward_style =='span':
                        ax.axvspan(2.4, 2.55, color='red', alpha=alpha, linewidth=0)
                        ax.axvspan(2.9, 3.05, color='red', alpha=alpha, linewidth=0)
                    elif reward_style =='line':
                        ax.axvline(2.4, color='red', linestyle='--', alpha=0.3)
                        ax.axvline(2.9, color='red', linestyle='--', alpha=0.3)
        if plot_stim: 
            ax.axvspan(1.5, 2.295, 0, 0.05, color='blue', alpha=alpha+0.3, linewidth=0)
    else:
        if plot_reward:
            if reward_style =='span':
                ax.axvspan(0, 0.15, color='red', alpha=alpha, linewidth=0)
            elif reward_style =='line':
                ax.axvline(0, color='red', linestyle='--', alpha=0.3)
        if plot_cues:
            if pre_reward_duration == 400:
                ax.axvspan(-2.4, -1.9, color='green', alpha=alpha+0.1, linewidth=0)
                ax.axvspan(-.9, -0.4, color='green', alpha=alpha+0.1, linewidth=0)
            elif pre_reward_duration == 900:
                ax.axvspan(-2.9, -2.4, color='green', alpha=alpha+0.1, linewidth=0)
                ax.axvspan(-1.4, -.9, color='green', alpha=alpha+0.1, linewidth=0)
            elif pre_reward_duration == 500 or delay == 'Fixed Delay':
                ax.axvspan(-2.5, -2, color='green', alpha=alpha+0.1, linewidth=0)
                ax.axvspan(-1, -.5, color='green', alpha=alpha+0.1, linewidth=0)
            
        
def sliding_mean(data, window_size):
    # Pad the data to handle edge cases
    padded_data = np.pad(data, (window_size // 2, window_size // 2), mode='edge')

    # Use convolution to calculate the sliding mean
    weights = np.ones(window_size) / window_size
    sliding_mean_result = np.convolve(padded_data, weights, mode='valid')

    return sliding_mean_result

class PlottingToolboxGUI:
    def __init__(self, layer=1, nb_fig_layer=8, nb_of_row=2,
                 change_lim_window=False, xlim=(None, None), ylim=(None, None)):
        self.figures = [plt.figure(num) for num in plt.get_fignums()]
        self.layer = layer
        self.nb_fig_layer = nb_fig_layer
        self.nb_of_row = nb_of_row

        self.axis_dict = {}          # label → Axes object
        self.current_figures = []    # figures in the active layer

        self.build_gui(change_lim_window=change_lim_window)

    # ------------------------------------------------------------------ #
    #  Figure handling
    # ------------------------------------------------------------------ #
    def move_figures(self):
        """Position figures belonging to the active layer on‑screen
        and refresh the axis‑selection drop‑down."""
        if not self.figures:
            return

        manager = plt.get_current_fig_manager()
        screen = manager.window.screen()
        screen_width = screen.size().width()
        screen_height = screen.size().height()

        start_ind = (self.layer - 1) * self.nb_fig_layer
        end_ind   = self.layer * self.nb_fig_layer
        self.current_figures = self.figures[start_ind:end_ind]

        ncols = math.ceil(self.nb_fig_layer / self.nb_of_row)
        nrows = math.ceil(self.nb_fig_layer / ncols)

        fig_width  = screen_width // ncols
        fig_height = screen_height // nrows

        for i, fig in enumerate(self.current_figures):
            fig_x = (i % ncols) * fig_width
            fig_y = (i // ncols) * fig_height
            fig.canvas.manager.window.move(fig_x, fig_y)
            fig.set_size_inches(fig_width / 100, fig_height / 96 - 0.8)
            fig.tight_layout()
            fig.canvas.manager.window.activateWindow()

        # ⚠️  NEW: rebuild drop‑down whenever visible axes change
        self.update_axis_list()

    # ------------------------------------------------------------------ #
    #  Axis‑limit logic
    # ------------------------------------------------------------------ #
    def apply_gui_limits(self):
        try:
            xlim = (float(self.xmin_entry.get()) if self.xmin_entry.get() else None,
                    float(self.xmax_entry.get()) if self.xmax_entry.get() else None)
            ylim = (float(self.ymin_entry.get()) if self.ymin_entry.get() else None,
                    float(self.ymax_entry.get()) if self.ymax_entry.get() else None)
    
            sel = self.axis_combo.get()
            if sel == 'All' or not sel:                       # all visible axes
                targets = [ax for fig in self.current_figures for ax in fig.get_axes()]
            else:                                             # group or single
                targets = self.axis_dict.get(sel, [])
    
            for ax in targets:
                ax.set_xlim(*xlim)
                ax.set_ylim(*ylim)
                ax.figure.canvas.draw_idle()
    
        except ValueError:
            print("Invalid number in limits")


    # ------------------------------------------------------------------ #
    #  Navigation / layout callbacks (unchanged except for axis refresh)
    # ------------------------------------------------------------------ #
    def go_previous(self):
        if self.layer > 1:
            self.layer -= 1
            self.move_figures()
            self.root.lift()

    def go_next(self):
        max_layer = math.ceil(len(self.figures) / self.nb_fig_layer)
        if self.layer < max_layer:
            self.layer += 1
            self.move_figures()
            self.root.lift()

    def update_layout(self):
        try:
            rows = int(self.row_entry.get())
            figs_per_layer = int(self.fig_entry.get())
            if rows > 0 and figs_per_layer > 0:
                self.nb_of_row = rows
                self.nb_fig_layer = figs_per_layer
                self.move_figures()
                self.root.lift()
        except ValueError:
            print("Invalid input for rows or figs/layer")

    # ------------------------------------------------------------------ #
    #  NEW helper
    # ------------------------------------------------------------------ #
    def update_axis_list(self):
        """Rebuild the Combobox with:
           • 'All'
           • 'All Ax1', 'All Ax2', ...
           • 'FigX‑AxY' for every visible axis
        """
        self.axis_dict.clear()
        per_axis_index = {}         # idx (1‑based) ➜ list[Axes]
        labels = []
    
        for fig in self.current_figures:
            for j, ax in enumerate(fig.get_axes(), start=1):      # 1‑based numbering
                # Individual label
                ind_label = f"Fig{fig.number}-Ax{j}"
                self.axis_dict[ind_label] = [ax]
                labels.append(ind_label)
    
                # Collect for group labels
                per_axis_index.setdefault(j, []).append(ax)
    
        # Build group labels (“All Ax1”, …) **after** the per‑figure pass
        group_labels = []
        for idx, axes in sorted(per_axis_index.items()):
            grp_label = f"All Ax{idx}"
            self.axis_dict[grp_label] = axes
            group_labels.append(grp_label)
    
        # Order = All  ▶ group labels ▶ individual labels
        self.axis_combo['values'] = ['All'] + group_labels + labels
        self.axis_combo.current(0)


    # ------------------------------------------------------------------ #
    #  GUI construction
    # ------------------------------------------------------------------ #
    def build_gui(self, change_lim_window=False):
        self.root = tk.Tk()
        self.root.title("Figure Navigator")
        self.root.geometry("220x230" if change_lim_window else "220x130")

        # Navigation
        nav_frame = tk.Frame(self.root); nav_frame.pack(pady=5, fill=tk.X)
        tk.Button(nav_frame, text="Previous",
                  command=self.go_previous).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)
        tk.Button(nav_frame, text="Next",
                  command=self.go_next).pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=5)

        # Layout
        layout_frame = tk.Frame(self.root); layout_frame.pack(pady=5)
        tk.Label(layout_frame, text="Rows:").grid(row=0, column=0)
        self.row_entry = tk.Entry(layout_frame, width=5); self.row_entry.insert(0, self.nb_of_row)
        self.row_entry.grid(row=0, column=1)

        tk.Label(layout_frame, text="Figs/Layer:").grid(row=0, column=2)
        self.fig_entry = tk.Entry(layout_frame, width=5); self.fig_entry.insert(0, self.nb_fig_layer)
        self.fig_entry.grid(row=0, column=3)

        tk.Button(self.root, text="Apply Layout",
                  command=self.update_layout).pack(pady=5)

        # ------------------------------------ #
        # Axis‑limit widgets
        # ------------------------------------ #
        limits_frame = tk.Frame(self.root); limits_frame.pack(pady=5)

        if change_lim_window:
            # X limits
            tk.Label(limits_frame, text="X min:").grid(row=0, column=0)
            self.xmin_entry = tk.Entry(limits_frame, width=6); self.xmin_entry.grid(row=0, column=1)
            tk.Label(limits_frame, text="X max:").grid(row=0, column=2)
            self.xmax_entry = tk.Entry(limits_frame, width=6); self.xmax_entry.grid(row=0, column=3)

            # Y limits
            tk.Label(limits_frame, text="Y min:").grid(row=1, column=0)
            self.ymin_entry = tk.Entry(limits_frame, width=6); self.ymin_entry.grid(row=1, column=1)
            tk.Label(limits_frame, text="Y max:").grid(row=1, column=2)
            self.ymax_entry = tk.Entry(limits_frame, width=6); self.ymax_entry.grid(row=1, column=3)

        # ------------------------------------ #
        # NEW axis selector
        # ------------------------------------ #
        axis_sel_frame = tk.Frame(self.root); axis_sel_frame.pack(pady=5, fill=tk.X)
        tk.Label(axis_sel_frame, text="Axis:").pack(side=tk.LEFT)
        self.axis_combo = ttk.Combobox(axis_sel_frame, state='readonly', width=16)
        self.axis_combo.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # Apply limits button
        tk.Button(self.root, text="Apply Limits",
                  command=self.apply_gui_limits).pack(pady=5)

        # First layout & dropdown build
        self.move_figures()
        self.root.mainloop()