import seaborn as sns
import matplotlib.pyplot as plt

palette = ['#9900FF', '#3155D9', '#C58AF5', '#6540B5']
color_for_true = '#242033'

def set_plot_style():
    sns.set_theme(
        style='whitegrid',
        palette=palette,
        font='Arial',
        rc={
            'figure.figsize': (10, 5),
            'figure.dpi': 120,
            'figure.facecolor': 'white',
            'axes.facecolor': 'white',
            'axes.titlesize': 15,
            'axes.titleweight': 'bold',
            'axes.labelsize': 12,
            'axes.spines.top': False,
            'axes.spines.right': False,
            'axes.spines.left': False,
            'axes.spines.bottom': False,
            'grid.color': '#E8E5EF',
            'grid.linewidth': 0.7,
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'text.color': '#242033',
            'axes.labelcolor': '#242033',
            'savefig.dpi': 300
        }
    )