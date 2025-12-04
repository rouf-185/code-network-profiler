"""
Generate visualizations for Community Structure Evolution Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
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
CSV_DIR = "."
FIGURES_DIR = "figures"

# Create figures directory if it doesn't exist
os.makedirs(FIGURES_DIR, exist_ok=True)

def load_data():
    """Load all CSV data"""
    comparison = pd.read_csv(os.path.join(CSV_DIR, "community_structure_comparison.csv"))
    cluster_sizes_7 = pd.read_csv(os.path.join(CSV_DIR, "cluster_sizes_jdk17.csv"))
    cluster_sizes_8 = pd.read_csv(os.path.join(CSV_DIR, "cluster_sizes_jdk18.csv"))
    cluster_info_7 = pd.read_csv(os.path.join(CSV_DIR, "cluster_info_jdk17.csv"))
    cluster_info_8 = pd.read_csv(os.path.join(CSV_DIR, "cluster_info_jdk18.csv"))
    
    return comparison, cluster_sizes_7, cluster_sizes_8, cluster_info_7, cluster_info_8

def plot_comparison_metrics(comparison):
    """Plot comparison of key metrics - Enhanced with change indicators"""
    fig, ax = plt.subplots(1, 1, figsize=(5, 3.5))
    fig.suptitle('Community Structure Evolution: JDK 1.7 → JDK 1.8', fontsize=11, fontweight='bold', y=1.05)
    
    # Get metrics
    metrics_clusters = comparison[comparison['Metric'] == 'Number of Clusters']
    metrics_avg = comparison[comparison['Metric'] == 'Average Cluster Size']
    metrics_max = comparison[comparison['Metric'] == 'Largest Cluster Size']
    
    # Prepare data
    x = np.arange(3)
    width = 0.35
    
    values_7 = [
        metrics_clusters['JDK 1.7'].values[0], 
        metrics_avg['JDK 1.7'].values[0],
        metrics_max['JDK 1.7'].values[0]
    ]
    values_8 = [
        metrics_clusters['JDK 1.8'].values[0], 
        metrics_avg['JDK 1.8'].values[0],
        metrics_max['JDK 1.8'].values[0]
    ]
    
    changes = [
        metrics_clusters['Change (%)'].values[0],
        metrics_avg['Change (%)'].values[0],
        metrics_max['Change (%)'].values[0]
    ]
    
    # Create grouped bars
    bars1 = ax.bar(x - width/2, values_7, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax.bar(x + width/2, values_8, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    # Add connecting lines to show evolution
    for i in range(3):
        y1 = values_7[i]
        y2 = values_8[i]
        x1 = x[i] - width/2 + width
        x2 = x[i] + width/2
        ax.plot([x1, x2], [y1, y2], 'k--', linewidth=1.5, alpha=0.4, zorder=0)
    
    # Set labels
    ax.set_xticks(x)
    ax.set_xticklabels(['Number of\nClusters', 'Average Cluster\nSize', 'Largest Cluster\nSize'], fontsize=9)
    ax.set_ylabel('Value', fontsize=10)
    ax.legend(fontsize=9, loc='upper left')
    ax.grid(axis='y', alpha=0.3, zorder=0)
    
    # Add value labels on bars
    for bars in [bars1, bars2]:
        for i, bar in enumerate(bars):
            height = bar.get_height()
            if i == 0:
                label = f'{int(height)}'
            elif i == 1:
                label = f'{height:.2f}'
            else:
                label = f'{int(height):,}'
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    label, ha='center', va='bottom', fontsize=8,
                    color='black', fontweight='bold')
    
    # Add percentage change annotations above bars
    for i in range(3):
        max_val = max(values_7[i], values_8[i])
        change = changes[i]
        color = '#2ecc71' if change >= 0 else '#e74c3c'
        arrow = '↑' if change >= 0 else '↓'
        ax.text(x[i], max_val * 1.15, f'{arrow} {change:+.2f}%', 
               ha='center', va='bottom', fontsize=8, fontweight='bold',
               color=color, bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor=color))
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '1_comparison_metrics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 1_comparison_metrics.png")

def plot_cluster_size_distributions(cluster_sizes_7, cluster_sizes_8):
    """Plot cluster size distributions using density curves"""
    from scipy import stats
    
    fig, ax = plt.subplots(1, 1, figsize=(10, 3.5))
    fig.suptitle('Cluster Size Distribution Analysis', fontsize=14, fontweight='bold', y=1.05)
    
    sizes_7 = cluster_sizes_7['cluster_size'].values
    sizes_8 = cluster_sizes_8['cluster_size'].values
    
    # Filter out the largest cluster for better visualization
    sizes_7_filtered = sizes_7[sizes_7 < np.percentile(sizes_7, 99)]
    sizes_8_filtered = sizes_8[sizes_8 < np.percentile(sizes_8, 99)]
    
    # Create density curves using KDE
    if len(sizes_7_filtered) > 1:
        kde_7 = stats.gaussian_kde(sizes_7_filtered)
        x_range_7 = np.linspace(sizes_7_filtered.min(), sizes_7_filtered.max(), 200)
        density_7 = kde_7(x_range_7)
        ax.plot(x_range_7, density_7, color='#3498db', linewidth=2, label='JDK 1.7', alpha=0.8, marker='s', markevery=20, markersize=4)
        ax.fill_between(x_range_7, density_7, alpha=0.15, color='#3498db')
    
    if len(sizes_8_filtered) > 1:
        kde_8 = stats.gaussian_kde(sizes_8_filtered)
        x_range_8 = np.linspace(sizes_8_filtered.min(), sizes_8_filtered.max(), 200)
        density_8 = kde_8(x_range_8)
        ax.plot(x_range_8, density_8, color='#e74c3c', linewidth=2, label='JDK 1.8', alpha=0.8, marker='x', markevery=20, markersize=4)
        ax.fill_between(x_range_8, density_8, alpha=0.15, color='#e74c3c')
    
    ax.set_xlabel('Cluster Size', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title('Cluster Size Distribution (excluding largest cluster)', fontsize=13, fontweight='bold')
    ax.set_yscale('log')
    ax.legend(fontsize=10, loc='upper right')
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '2_cluster_size_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 2_cluster_size_distributions.png")

def plot_top_clusters(cluster_info_7, cluster_info_8):
    """Plot top clusters comparison"""
    fig, axes = plt.subplots(1, 2, figsize=(16, 3.5))
    fig.suptitle('Top 10 Largest Clusters', fontsize=14, fontweight='bold', y=1.05)
    
    # Get top 10 clusters
    top_10_7 = cluster_info_7.head(10).sort_values('size', ascending=True)
    top_10_8 = cluster_info_8.head(10).sort_values('size', ascending=True)
    
    # Plot 1: JDK 1.7
    ax1 = axes[0]
    y_pos = np.arange(len(top_10_7))
    bars = ax1.barh(y_pos, top_10_7['size'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([f"Cluster {int(id)}" for id in top_10_7['cluster_id']], fontsize=9)
    ax1.set_xlabel('Cluster Size', fontsize=12)
    ax1.set_title('Top 10 Clusters (JDK 1.7)', fontsize=13, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width):,}', ha='left', va='center', fontsize=9)
    
    # Plot 2: JDK 1.8
    ax2 = axes[1]
    y_pos = np.arange(len(top_10_8))
    bars = ax2.barh(y_pos, top_10_8['size'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"Cluster {int(id)}" for id in top_10_8['cluster_id']], fontsize=9)
    ax2.set_xlabel('Cluster Size', fontsize=12)
    ax2.set_title('Top 10 Clusters (JDK 1.8)', fontsize=13, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2.,
                f'{int(width):,}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '3_top_clusters.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 3_top_clusters.png")

def plot_cluster_size_statistics(cluster_sizes_7, cluster_sizes_8, comparison):
    """Plot detailed cluster size statistics"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 3.5))
    fig.suptitle('Cluster Size Statistics Comparison', fontsize=14, fontweight='bold', y=1.05)
    
    sizes_7 = cluster_sizes_7['cluster_size'].values
    sizes_8 = cluster_sizes_8['cluster_size'].values
    
    # Plot 1: Largest Cluster Size
    ax1 = axes[0]
    metrics_max = comparison[comparison['Metric'] == 'Largest Cluster Size']
    x = np.arange(1)
    width = 0.35
    bars1 = ax1.bar(x - width/2, metrics_max['JDK 1.7'].values[0], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, metrics_max['JDK 1.8'].values[0], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([''])
    ax1.set_ylabel('Largest Cluster Size', fontsize=12)
    ax1.set_title('Largest Cluster Size', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height):,}', ha='center', va='bottom', fontsize=9,
                    color='black', fontweight='bold')
    
    # Plot 2: Median Cluster Size
    ax2 = axes[1]
    metrics_median = comparison[comparison['Metric'] == 'Median Cluster Size']
    bars1 = ax2.bar(x - width/2, metrics_median['JDK 1.7'].values[0], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, metrics_median['JDK 1.8'].values[0], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([''])
    ax2.set_ylabel('Median Cluster Size', fontsize=12)
    ax2.set_title('Median Cluster Size', fontsize=13, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}', ha='center', va='bottom', fontsize=9,
                    color='black', fontweight='bold')
    
    # Plot 3: Percentage Change
    ax3 = axes[2]
    change_metrics = comparison[comparison['Metric'].isin(['Number of Clusters', 'Average Cluster Size', 'Largest Cluster Size'])]
    metric_labels = ['Num Clusters', 'Avg Size', 'Max Size']
    colors = ['#2ecc71' if x >= 0 else '#e74c3c' for x in change_metrics['Change (%)']]
    
    bars = ax3.barh(metric_labels, change_metrics['Change (%)'], color=colors, alpha=0.7)
    ax3.set_xlabel('Change (%)', fontsize=12)
    ax3.set_title('Percentage Changes', fontsize=13, fontweight='bold')
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width_val = bar.get_width()
        ax3.text(width_val, bar.get_y() + bar.get_height()/2.,
                f'{change_metrics.iloc[i]["Change (%)"]:.2f}%',
                ha='left' if width_val >= 0 else 'right', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '4_cluster_statistics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 4_cluster_statistics.png")

def plot_comprehensive_dashboard(comparison, cluster_sizes_7, cluster_sizes_8):
    """Create a comprehensive summary dashboard"""
    fig = plt.figure(figsize=(18, 4))
    gs = fig.add_gridspec(1, 4, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Community Structure Evolution: Comprehensive Dashboard', fontsize=14, fontweight='bold', y=1.02)
    
    width = 0.35
    
    # 1. Number of Clusters
    ax1 = fig.add_subplot(gs[0, 0])
    metrics_clusters = comparison[comparison['Metric'] == 'Number of Clusters']
    x = np.arange(1)
    bars1 = ax1.bar(x - width/2, metrics_clusters['JDK 1.7'].values[0], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, metrics_clusters['JDK 1.8'].values[0], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels([''])
    ax1.set_ylabel('Number of Clusters', fontsize=11)
    ax1.set_title('Number of Clusters', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=9)
    
    # 2. Modularity Score
    ax2 = fig.add_subplot(gs[0, 1])
    metrics_mod = comparison[comparison['Metric'] == 'Modularity Score']
    bars1 = ax2.bar(x - width/2, metrics_mod['JDK 1.7'].values[0], width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, metrics_mod['JDK 1.8'].values[0], width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([''])
    ax2.set_ylabel('Modularity Score', fontsize=11)
    ax2.set_title('Modularity Score', fontsize=12, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.4f}', ha='center', va='bottom', fontsize=9)
    
    # 3. Cluster Size Distribution
    ax3 = fig.add_subplot(gs[0, 2])
    sizes_7 = cluster_sizes_7['cluster_size'].values
    sizes_8 = cluster_sizes_8['cluster_size'].values
    sizes_7_filtered = sizes_7[sizes_7 < np.percentile(sizes_7, 99)]
    sizes_8_filtered = sizes_8[sizes_8 < np.percentile(sizes_8, 99)]
    ax3.hist(sizes_7_filtered, bins=30, color='#3498db', alpha=0.6, label='JDK 1.7', edgecolor='black', linewidth=0.2)
    ax3.hist(sizes_8_filtered, bins=30, color='#e74c3c', alpha=0.6, label='JDK 1.8', edgecolor='black', linewidth=0.2)
    ax3.set_xlabel('Cluster Size', fontsize=11)
    ax3.set_ylabel('Frequency (log)', fontsize=11)
    ax3.set_title('Cluster Size Distribution', fontsize=12, fontweight='bold')
    if len(sizes_7_filtered) > 0 and len(sizes_8_filtered) > 0:
        ax3.set_yscale('log')
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)
    
    # 4. Summary Statistics Text
    ax4 = fig.add_subplot(gs[0, 3])
    ax4.axis('off')
    
    stats_text = f"""
KEY FINDINGS:
• Clusters: {int(comparison[comparison['Metric']=='Number of Clusters']['JDK 1.7'].values[0])} → {int(comparison[comparison['Metric']=='Number of Clusters']['JDK 1.8'].values[0])} ({comparison[comparison['Metric']=='Number of Clusters']['Change (%)'].values[0]:+.2f}%)
• Modularity: {comparison[comparison['Metric']=='Modularity Score']['JDK 1.7'].values[0]:.4f} → {comparison[comparison['Metric']=='Modularity Score']['JDK 1.8'].values[0]:.4f}
• Avg Size: {comparison[comparison['Metric']=='Average Cluster Size']['JDK 1.7'].values[0]:.2f} → {comparison[comparison['Metric']=='Average Cluster Size']['JDK 1.8'].values[0]:.2f} ({comparison[comparison['Metric']=='Average Cluster Size']['Change (%)'].values[0]:+.2f}%)
• Largest: {int(comparison[comparison['Metric']=='Largest Cluster Size']['JDK 1.7'].values[0]):,} → {int(comparison[comparison['Metric']=='Largest Cluster Size']['JDK 1.8'].values[0]):,} ({comparison[comparison['Metric']=='Largest Cluster Size']['Change (%)'].values[0]:+.2f}%)
"""
    ax4.text(0.05, 0.5, stats_text, fontsize=10, verticalalignment='center',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.savefig(os.path.join(FIGURES_DIR, '5_comprehensive_dashboard.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 5_comprehensive_dashboard.png")

def main():
    """Main function to generate all visualizations"""
    print("="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    comparison, cluster_sizes_7, cluster_sizes_8, cluster_info_7, cluster_info_8 = load_data()
    
    # Generate all plots
    print("\nGenerating plots...")
    plot_comparison_metrics(comparison)
    plot_cluster_size_distributions(cluster_sizes_7, cluster_sizes_8)
    plot_top_clusters(cluster_info_7, cluster_info_8)
    plot_cluster_size_statistics(cluster_sizes_7, cluster_sizes_8, comparison)
    plot_comprehensive_dashboard(comparison, cluster_sizes_7, cluster_sizes_8)
    
    print("\n" + "="*60)
    print("All visualizations generated successfully!")
    print("="*60)
    print(f"\nFigures saved in: {FIGURES_DIR}/")

if __name__ == "__main__":
    main()

