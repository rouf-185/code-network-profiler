"""
Generate visualizations for Dependency Density Evolution Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import os

# Set style
plt.style.use('default')
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

# Paths
CSV_DIR = "csv_results"
FIGURES_DIR = "figures"

# Create figures directory if it doesn't exist
os.makedirs(FIGURES_DIR, exist_ok=True)

def load_data():
    """Load all CSV data"""
    comparison = pd.read_csv(os.path.join(CSV_DIR, "dependency_density_comparison.csv"))
    hub_in_7 = pd.read_csv(os.path.join(CSV_DIR, "hub_files_in_degree_jdk17.csv"))
    hub_in_8 = pd.read_csv(os.path.join(CSV_DIR, "hub_files_in_degree_jdk18.csv"))
    hub_out_7 = pd.read_csv(os.path.join(CSV_DIR, "hub_files_out_degree_jdk17.csv"))
    hub_out_8 = pd.read_csv(os.path.join(CSV_DIR, "hub_files_out_degree_jdk18.csv"))
    all_classes_7 = pd.read_csv(os.path.join(CSV_DIR, "all_classes_with_degrees_jdk17.csv"))
    all_classes_8 = pd.read_csv(os.path.join(CSV_DIR, "all_classes_with_degrees_jdk18.csv"))
    
    return comparison, hub_in_7, hub_in_8, hub_out_7, hub_out_8, all_classes_7, all_classes_8

def plot_comparison_metrics(comparison):
    """Plot comparison of key metrics between JDK 1.7 and 1.8 - Compact version with larger text"""
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
    fig.suptitle('Dependency Density Evolution: JDK 1.7 → JDK 1.8', fontsize=14, fontweight='bold', y=1.05)
    
    # Filter relevant metrics
    metrics_to_plot = ['Average Out-Degree', 'Average In-Degree', 'Max Out-Degree', 'Max In-Degree']
    comparison_filtered = comparison[comparison['Metric'].isin(metrics_to_plot)]
    
    width = 0.35
    
    # Plot 1: Network Growth (moved from 4th position)
    ax1 = axes[0]
    growth_metrics = comparison[comparison['Metric'].isin(['Total Nodes', 'Total Edges'])]
    x = np.arange(len(growth_metrics))
    
    bars1 = ax1.bar(x - width/2, growth_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, growth_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax1.set_xlabel('Metric', fontsize=12)
    ax1.set_ylabel('Count', fontsize=12)
    ax1.set_title('Network Size', fontsize=13, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Nodes', 'Edges'], fontsize=11)
    ax1.tick_params(axis='y', labelsize=11)
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)
    ax1.set_yscale('log')  # Log scale for better visualization
    
    # Add value labels - Nodes on top, Edges inside
    for bars in [bars1, bars2]:
        for idx, bar in enumerate(bars):
            height = bar.get_height()
            bottom = bar.get_y()
            top = bottom + height
            
            # Index 0 is Nodes, Index 1 is Edges
            if idx == 0:  # Nodes - place on top
                ax1.text(bar.get_x() + bar.get_width()/2., top,
                        f'{int(height):,}', ha='center', va='bottom', fontsize=9,
                        color='black', fontweight='bold')
            else:  # Edges - place inside bar
                # For log scale, calculate middle position
                if bottom > 0:
                    text_y = np.sqrt(bottom * top)
                else:
                    text_y = height * 0.5
                # Ensure text_y is within bar bounds
                text_y = max(bottom + height * 0.1, min(text_y, top - height * 0.1))
                ax1.text(bar.get_x() + bar.get_width()/2., text_y,
                        f'{int(height):,}', ha='center', va='center', fontsize=9,
                        color='white', fontweight='bold')
    
    # Plot 2: Average Degrees Comparison
    ax2 = axes[1]
    avg_metrics = comparison_filtered[comparison_filtered['Metric'].str.contains('Average')]
    x = np.arange(len(avg_metrics))
    
    bars1 = ax2.bar(x - width/2, avg_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, avg_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax2.set_xlabel('Metric', fontsize=12)
    ax2.set_ylabel('Degree', fontsize=12)
    ax2.set_title('Average Degrees', fontsize=13, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Out', 'In'], fontsize=11)
    ax2.tick_params(axis='y', labelsize=11)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels inside bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            # Place text in the middle of the bar
            ax2.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'{height:.1f}', ha='center', va='center', fontsize=9, 
                    color='white', fontweight='bold')
    
    # Plot 3: Max Degrees Comparison
    ax3 = axes[2]
    max_metrics = comparison_filtered[comparison_filtered['Metric'].str.contains('Max')]
    x = np.arange(len(max_metrics))
    
    bars1 = ax3.bar(x - width/2, max_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax3.bar(x + width/2, max_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax3.set_xlabel('Metric', fontsize=12)
    ax3.set_ylabel('Degree', fontsize=12)
    ax3.set_title('Maximum Degrees', fontsize=13, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Out', 'In'], fontsize=11)
    ax3.tick_params(axis='y', labelsize=11)
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels inside bars
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            # Place text in the middle of the bar
            ax3.text(bar.get_x() + bar.get_width()/2., height/2,
                    f'{int(height)}', ha='center', va='center', fontsize=9,
                    color='white', fontweight='bold')
    
    # Plot 4: Percentage Change
    ax4 = axes[3]
    change_data = comparison_filtered.copy()
    change_data['Change (%)'] = change_data['Change (%)'].abs()
    colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in comparison_filtered['Change (%)']]
    
    # Shorten metric names for compact display
    metric_labels = ['Avg Out', 'Avg In', 'Max Out', 'Max In']
    bars = ax4.barh(metric_labels, comparison_filtered['Change (%)'], color=colors, alpha=0.7)
    ax4.set_xlabel('Change (%)', fontsize=12)
    ax4.set_title('Percentage Change', fontsize=13, fontweight='bold')
    ax4.set_yticks(range(len(metric_labels)))
    ax4.set_yticklabels(metric_labels, fontsize=11)
    ax4.tick_params(axis='x', labelsize=11)
    ax4.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax4.grid(axis='x', alpha=0.3)
    
    # Add value labels inside bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        # Place text inside the bar, offset slightly from the edge
        x_pos = width * 0.5 if abs(width) > 5 else width * 0.5
        ax4.text(x_pos, bar.get_y() + bar.get_height()/2.,
                f'{comparison_filtered.iloc[i]["Change (%)"]:.2f}%',
                ha='center', va='center', fontsize=9, color='white', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '1_comparison_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 1_comparison_metrics.png")

def plot_hub_files_comparison(hub_in_7, hub_in_8, hub_out_7, hub_out_8, all_classes_7, all_classes_8):
    """Plot comparison of hub files between versions - 3 plots with side-by-side bars"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
    fig.suptitle('Hub Files Evolution: Top 5 Classes', fontsize=14, fontweight='bold', y=1.05)
    
    width = 0.35  # Width of bars for side-by-side comparison
    
    # Get top 5 from both versions
    top_5_in_7 = hub_in_7.head(5)
    top_5_in_8 = hub_in_8.head(5)
    top_5_out_7 = hub_out_7.head(5)
    top_5_out_8 = hub_out_8.head(5)
    
    # Calculate total degree for both versions
    all_classes_7['total_degree'] = all_classes_7['in_degree'] + all_classes_7['out_degree']
    all_classes_8['total_degree'] = all_classes_8['in_degree'] + all_classes_8['out_degree']
    
    # Get top 5 by total degree
    top_5_total_7 = all_classes_7.nlargest(5, 'total_degree')
    top_5_total_8 = all_classes_8.nlargest(5, 'total_degree')
    
    # Plot 1: In-Degree Comparison
    ax1 = axes[0]
    y_pos = np.arange(len(top_5_in_8))
    
    # Get values for matching classes or use top 5 from each version
    # Use JDK 1.8 classnames as reference (most recent)
    
    # Get corresponding values from JDK 1.7 (match by classname)
    values_7 = []
    values_8 = []
    labels = []
    
    for idx, row_8 in top_5_in_8.iterrows():
        classname_8 = row_8['classname']
        labels.append(classname_8.split('.')[-1])
        values_8.append(row_8['in_degree'])
        
        # Find matching class in JDK 1.7
        matching = hub_in_7[hub_in_7['classname'] == classname_8]
        if len(matching) > 0:
            values_7.append(matching.iloc[0]['in_degree'])
        else:
            values_7.append(0)  # Class doesn't exist in JDK 1.7
    
    bars1 = ax1.barh(y_pos - width/2, values_7, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.barh(y_pos + width/2, values_8, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel('In-Degree', fontsize=12)
    ax1.set_title('Top 5 Hub Files by In-Degree', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='lower right')
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Plot 2: Out-Degree Comparison
    ax2 = axes[1]
    
    # Get values for matching classes
    values_7_out = []
    values_8_out = []
    labels_out = []
    
    for idx, row_8 in top_5_out_8.iterrows():
        classname_8 = row_8['classname']
        labels_out.append(classname_8.split('.')[-1])
        values_8_out.append(row_8['out_degree'])
        
        # Find matching class in JDK 1.7
        matching = hub_out_7[hub_out_7['classname'] == classname_8]
        if len(matching) > 0:
            values_7_out.append(matching.iloc[0]['out_degree'])
        else:
            values_7_out.append(0)  # Class doesn't exist in JDK 1.7
    
    bars1 = ax2.barh(y_pos - width/2, values_7_out, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.barh(y_pos + width/2, values_8_out, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_out, fontsize=9)
    ax2.set_xlabel('Out-Degree', fontsize=12)
    ax2.set_title('Top 5 Hub Files by Out-Degree', fontsize=13, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Plot 3: Total Degree Comparison
    ax3 = axes[2]
    y_pos_total = np.arange(len(top_5_total_8))
    
    # Get values for matching classes by total degree
    values_7_total = []
    values_8_total = []
    labels_total = []
    
    for idx, row_8 in top_5_total_8.iterrows():
        classname_8 = row_8['classname']
        labels_total.append(classname_8.split('.')[-1])
        values_8_total.append(row_8['total_degree'])
        
        # Find matching class in JDK 1.7
        matching = all_classes_7[all_classes_7['classname'] == classname_8]
        if len(matching) > 0:
            values_7_total.append(matching.iloc[0]['total_degree'])
        else:
            values_7_total.append(0)  # Class doesn't exist in JDK 1.7
    
    bars1 = ax3.barh(y_pos_total - width/2, values_7_total, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax3.barh(y_pos_total + width/2, values_8_total, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax3.set_yticks(y_pos_total)
    ax3.set_yticklabels(labels_total, fontsize=9)
    ax3.set_xlabel('Total Degree', fontsize=12)
    ax3.set_title('Top 5 Hub Files by Total Degree', fontsize=13, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '2_hub_files_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 2_hub_files_comparison.png")

def plot_degree_distributions(all_classes_7, all_classes_8):
    """Plot degree distributions - 3 plots side by side"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.5))
    fig.suptitle('Degree Distribution Analysis', fontsize=14, fontweight='bold', y=1.05)
    
    # Filter out zero degrees for better visualization
    in_deg_7 = all_classes_7[all_classes_7['in_degree'] > 0]['in_degree']
    out_deg_7 = all_classes_7[all_classes_7['out_degree'] > 0]['out_degree']
    in_deg_8 = all_classes_8[all_classes_8['in_degree'] > 0]['in_degree']
    out_deg_8 = all_classes_8[all_classes_8['out_degree'] > 0]['out_degree']
    
    # Calculate total degree (in_degree + out_degree)
    all_classes_7['total_degree'] = all_classes_7['in_degree'] + all_classes_7['out_degree']
    all_classes_8['total_degree'] = all_classes_8['in_degree'] + all_classes_8['out_degree']
    total_deg_7 = all_classes_7[all_classes_7['total_degree'] > 0]['total_degree']
    total_deg_8 = all_classes_8[all_classes_8['total_degree'] > 0]['total_degree']
    
    # Helper function to plot density curves
    def plot_density(ax, data_7, data_8, xlabel, title):
        # Create density curves using KDE
        if len(data_7) > 0:
            kde_7 = stats.gaussian_kde(data_7)
            x_range_7 = np.linspace(data_7.min(), data_7.max(), 200)
            density_7 = kde_7(x_range_7)
            # Plot with markers - sample every 10th point to avoid overcrowding
            ax.plot(x_range_7, density_7, color='#3498db', linewidth=2, label='JDK 1.7', alpha=0.8, marker='s', markevery=10, markersize=5)
            ax.fill_between(x_range_7, density_7, alpha=0.15, color='#3498db')
        
        if len(data_8) > 0:
            kde_8 = stats.gaussian_kde(data_8)
            x_range_8 = np.linspace(data_8.min(), data_8.max(), 200)
            density_8 = kde_8(x_range_8)
            # Plot with markers - sample every 10th point to avoid overcrowding
            ax.plot(x_range_8, density_8, color='#e74c3c', linewidth=2, label='JDK 1.8', alpha=0.8, marker='x', markevery=10, markersize=5)
            ax.fill_between(x_range_8, density_8, alpha=0.15, color='#e74c3c')
        
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(title, fontsize=13, fontweight='bold')
        ax.legend(fontsize=10, loc='upper right')
        ax.grid(alpha=0.3)
        ax.set_yscale('log')
    
    # Plot 1: In-Degree Distribution Comparison
    plot_density(axes[0], in_deg_7, in_deg_8, 'In-Degree', 'In-Degree Distribution')
    
    # Plot 2: Out-Degree Distribution Comparison
    plot_density(axes[1], out_deg_7, out_deg_8, 'Out-Degree', 'Out-Degree Distribution')
    
    # Plot 3: Total Degree Distribution Comparison
    plot_density(axes[2], total_deg_7, total_deg_8, 'Total Degree', 'Total Degree Distribution')
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '3_degree_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 3_degree_distributions.png")

def plot_degree_comparison_overlay(all_classes_7, all_classes_8):
    """Plot overlay comparison of degree distributions"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle('Degree Distribution Comparison: JDK 1.7 vs JDK 1.8', fontsize=16, fontweight='bold')
    
    # Filter out zero degrees
    in_deg_7 = all_classes_7[all_classes_7['in_degree'] > 0]['in_degree']
    out_deg_7 = all_classes_7[all_classes_7['out_degree'] > 0]['out_degree']
    in_deg_8 = all_classes_8[all_classes_8['in_degree'] > 0]['in_degree']
    out_deg_8 = all_classes_8[all_classes_8['out_degree'] > 0]['out_degree']
    
    # Plot 1: In-Degree Comparison
    ax1 = axes[0]
    ax1.hist(in_deg_7, bins=50, color='#3498db', alpha=0.6, label='JDK 1.7', edgecolor='black', linewidth=0.5)
    ax1.hist(in_deg_8, bins=50, color='#e74c3c', alpha=0.6, label='JDK 1.8', edgecolor='black', linewidth=0.5)
    ax1.set_xlabel('In-Degree')
    ax1.set_ylabel('Frequency (log scale)')
    ax1.set_title('In-Degree Distribution Comparison')
    ax1.set_yscale('log')
    ax1.legend()
    ax1.grid(alpha=0.3)
    
    # Plot 2: Out-Degree Comparison
    ax2 = axes[1]
    ax2.hist(out_deg_7, bins=50, color='#3498db', alpha=0.6, label='JDK 1.7', edgecolor='black', linewidth=0.5)
    ax2.hist(out_deg_8, bins=50, color='#e74c3c', alpha=0.6, label='JDK 1.8', edgecolor='black', linewidth=0.5)
    ax2.set_xlabel('Out-Degree')
    ax2.set_ylabel('Frequency (log scale)')
    ax2.set_title('Out-Degree Distribution Comparison')
    ax2.set_yscale('log')
    ax2.legend()
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '4_degree_comparison_overlay.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 4_degree_comparison_overlay.png")

def plot_hub_growth_analysis(hub_in_7, hub_in_8, hub_out_7, hub_out_8):
    """Analyze and plot hub file growth"""
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle('Hub Files Growth Analysis', fontsize=16, fontweight='bold')
    
    # Create mapping of classnames to degrees
    in_deg_7_dict = dict(zip(hub_in_7['classname'], hub_in_7['in_degree']))
    in_deg_8_dict = dict(zip(hub_in_8['classname'], hub_in_8['in_degree']))
    out_deg_7_dict = dict(zip(hub_out_7['classname'], hub_out_7['out_degree']))
    out_deg_8_dict = dict(zip(hub_out_8['classname'], hub_out_8['out_degree']))
    
    # Find common classes and calculate growth
    common_in = set(in_deg_7_dict.keys()) & set(in_deg_8_dict.keys())
    common_out = set(out_deg_7_dict.keys()) & set(out_deg_8_dict.keys())
    
    in_growth = [(name, in_deg_8_dict[name] - in_deg_7_dict[name]) 
                 for name in common_in if name in in_deg_7_dict]
    out_growth = [(name, out_deg_8_dict[name] - out_deg_7_dict[name]) 
                  for name in common_out if name in out_deg_7_dict]
    
    # Sort by growth
    in_growth.sort(key=lambda x: x[1], reverse=True)
    out_growth.sort(key=lambda x: x[1], reverse=True)
    
    # Plot 1: Top 15 In-Degree Growth
    ax1 = axes[0]
    top_growth_in = in_growth[:15]
    names = [name.split('.')[-1] for name, _ in top_growth_in]
    growths = [g for _, g in top_growth_in]
    colors = ['#2ecc71' if g >= 0 else '#e74c3c' for g in growths]
    
    bars = ax1.barh(range(len(top_growth_in)), growths, color=colors, alpha=0.7)
    ax1.set_yticks(range(len(top_growth_in)))
    ax1.set_yticklabels(names, fontsize=9)
    ax1.set_xlabel('Change in In-Degree')
    ax1.set_title('Top 15 Classes by In-Degree Growth (JDK 1.7 → JDK 1.8)')
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width):+d}', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    # Plot 2: Top 15 Out-Degree Growth
    ax2 = axes[1]
    top_growth_out = out_growth[:15]
    names = [name.split('.')[-1] for name, _ in top_growth_out]
    growths = [g for _, g in top_growth_out]
    colors = ['#2ecc71' if g >= 0 else '#e74c3c' for g in growths]
    
    bars = ax2.barh(range(len(top_growth_out)), growths, color=colors, alpha=0.7)
    ax2.set_yticks(range(len(top_growth_out)))
    ax2.set_yticklabels(names, fontsize=9)
    ax2.set_xlabel('Change in Out-Degree')
    ax2.set_title('Top 15 Classes by Out-Degree Growth (JDK 1.7 → JDK 1.8)')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width):+d}', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '5_hub_growth_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 5_hub_growth_analysis.png")

def plot_summary_dashboard(comparison, all_classes_7, all_classes_8):
    """Create a comprehensive summary dashboard"""
    fig = plt.figure(figsize=(20, 12))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Dependency Density Evolution: Comprehensive Dashboard', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Network Size Comparison (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    size_metrics = comparison[comparison['Metric'].isin(['Total Nodes', 'Total Edges'])]
    x = np.arange(len(size_metrics))
    width = 0.35
    bars1 = ax1.bar(x - width/2, size_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, size_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(['Nodes', 'Edges'])
    ax1.set_ylabel('Count')
    ax1.set_title('Network Size')
    ax1.legend()
    ax1.grid(axis='y', alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom', fontsize=8)
    
    # 2. Average Degrees (top middle)
    ax2 = fig.add_subplot(gs[0, 1])
    avg_metrics = comparison[comparison['Metric'].isin(['Average Out-Degree', 'Average In-Degree'])]
    x = np.arange(len(avg_metrics))
    bars1 = ax2.bar(x - width/2, avg_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, avg_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(['Out-Degree', 'In-Degree'], rotation=15, ha='right')
    ax2.set_ylabel('Average Degree')
    ax2.set_title('Average Degrees')
    ax2.legend()
    ax2.grid(axis='y', alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontsize=8)
    
    # 3. Max Degrees (top right)
    ax3 = fig.add_subplot(gs[0, 2])
    max_metrics = comparison[comparison['Metric'].isin(['Max Out-Degree', 'Max In-Degree'])]
    x = np.arange(len(max_metrics))
    bars1 = ax3.bar(x - width/2, max_metrics['JDK 1.7'], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax3.bar(x + width/2, max_metrics['JDK 1.8'], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax3.set_xticks(x)
    ax3.set_xticklabels(['Out-Degree', 'In-Degree'], rotation=15, ha='right')
    ax3.set_ylabel('Max Degree')
    ax3.set_title('Maximum Degrees')
    ax3.legend()
    ax3.grid(axis='y', alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=8)
    
    # 4. In-Degree Distribution Comparison (middle left)
    ax4 = fig.add_subplot(gs[1, 0])
    in_deg_7 = all_classes_7[all_classes_7['in_degree'] > 0]['in_degree']
    in_deg_8 = all_classes_8[all_classes_8['in_degree'] > 0]['in_degree']
    ax4.hist(in_deg_7, bins=50, color='#3498db', alpha=0.6, label='JDK 1.7', edgecolor='black', linewidth=0.3)
    ax4.hist(in_deg_8, bins=50, color='#e74c3c', alpha=0.6, label='JDK 1.8', edgecolor='black', linewidth=0.3)
    ax4.set_xlabel('In-Degree')
    ax4.set_ylabel('Frequency (log)')
    ax4.set_title('In-Degree Distribution')
    ax4.set_yscale('log')
    ax4.legend()
    ax4.grid(alpha=0.3)
    
    # 5. Out-Degree Distribution Comparison (middle middle)
    ax5 = fig.add_subplot(gs[1, 1])
    out_deg_7 = all_classes_7[all_classes_7['out_degree'] > 0]['out_degree']
    out_deg_8 = all_classes_8[all_classes_8['out_degree'] > 0]['out_degree']
    ax5.hist(out_deg_7, bins=50, color='#3498db', alpha=0.6, label='JDK 1.7', edgecolor='black', linewidth=0.3)
    ax5.hist(out_deg_8, bins=50, color='#e74c3c', alpha=0.6, label='JDK 1.8', edgecolor='black', linewidth=0.3)
    ax5.set_xlabel('Out-Degree')
    ax5.set_ylabel('Frequency (log)')
    ax5.set_title('Out-Degree Distribution')
    ax5.set_yscale('log')
    ax5.legend()
    ax5.grid(alpha=0.3)
    
    # 6. Percentage Changes (middle right)
    ax6 = fig.add_subplot(gs[1, 2])
    change_metrics = comparison[comparison['Metric'].isin(['Average Out-Degree', 'Average In-Degree', 
                                                           'Max Out-Degree', 'Max In-Degree'])]
    colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in change_metrics['Change (%)']]
    bars = ax6.barh(change_metrics['Metric'], change_metrics['Change (%)'], color=colors, alpha=0.7)
    ax6.set_xlabel('Change (%)')
    ax6.set_title('Percentage Changes')
    ax6.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax6.grid(axis='x', alpha=0.3)
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax6.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.2f}%', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    # 7. Statistics Text (bottom)
    ax7 = fig.add_subplot(gs[2, :])
    ax7.axis('off')
    
    stats_text = f"""
    KEY FINDINGS:
    • Network Growth: {comparison[comparison['Metric']=='Total Nodes']['Change'].values[0]:.0f} new classes (+{comparison[comparison['Metric']=='Total Nodes']['Change (%)'].values[0]:.2f}%)
    • Edge Growth: {comparison[comparison['Metric']=='Total Edges']['Change'].values[0]:.0f} new dependencies (+{comparison[comparison['Metric']=='Total Edges']['Change (%)'].values[0]:.2f}%)
    • Average Out-Degree: {comparison[comparison['Metric']=='Average Out-Degree']['JDK 1.7'].values[0]:.2f} → {comparison[comparison['Metric']=='Average Out-Degree']['JDK 1.8'].values[0]:.2f} ({comparison[comparison['Metric']=='Average Out-Degree']['Change (%)'].values[0]:+.2f}%)
    • Average In-Degree: {comparison[comparison['Metric']=='Average In-Degree']['JDK 1.7'].values[0]:.2f} → {comparison[comparison['Metric']=='Average In-Degree']['JDK 1.8'].values[0]:.2f} ({comparison[comparison['Metric']=='Average In-Degree']['Change (%)'].values[0]:+.2f}%)
    • Max Out-Degree increased by {comparison[comparison['Metric']=='Max Out-Degree']['Change'].values[0]:.0f} ({comparison[comparison['Metric']=='Max Out-Degree']['Change (%)'].values[0]:+.2f}%)
    • Max In-Degree increased by {comparison[comparison['Metric']=='Max In-Degree']['Change'].values[0]:.0f} ({comparison[comparison['Metric']=='Max In-Degree']['Change (%)'].values[0]:+.2f}%)
    """
    ax7.text(0.05, 0.5, stats_text, fontsize=11, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.savefig(os.path.join(FIGURES_DIR, '6_comprehensive_dashboard.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 6_comprehensive_dashboard.png")

def main():
    """Main function to generate all visualizations"""
    print("="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    comparison, hub_in_7, hub_in_8, hub_out_7, hub_out_8, all_classes_7, all_classes_8 = load_data()
    
    # Generate all plots
    print("\nGenerating plots...")
    plot_comparison_metrics(comparison)
    plot_hub_files_comparison(hub_in_7, hub_in_8, hub_out_7, hub_out_8, all_classes_7, all_classes_8)
    plot_degree_distributions(all_classes_7, all_classes_8)
    plot_degree_comparison_overlay(all_classes_7, all_classes_8)
    plot_hub_growth_analysis(hub_in_7, hub_in_8, hub_out_7, hub_out_8)
    plot_summary_dashboard(comparison, all_classes_7, all_classes_8)
    
    print("\n" + "="*60)
    print("All visualizations generated successfully!")
    print("="*60)
    print(f"\nFigures saved in: {FIGURES_DIR}/")
    print(f"CSV files saved in: {CSV_DIR}/")

if __name__ == "__main__":
    main()

