"""
Generate visualizations for Centrality Drift Analysis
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
    centrality_7 = pd.read_csv(os.path.join(CSV_DIR, "centrality_jdk17.csv"))
    centrality_8 = pd.read_csv(os.path.join(CSV_DIR, "centrality_jdk18.csv"))
    comparison = pd.read_csv(os.path.join(CSV_DIR, "centrality_comparison.csv"))
    top_betweenness_increase = pd.read_csv(os.path.join(CSV_DIR, "top_betweenness_increase.csv"))
    top_eigenvector_increase = pd.read_csv(os.path.join(CSV_DIR, "top_eigenvector_increase.csv"))
    top_betweenness_7 = pd.read_csv(os.path.join(CSV_DIR, "top_betweenness_jdk17.csv"))
    top_betweenness_8 = pd.read_csv(os.path.join(CSV_DIR, "top_betweenness_jdk18.csv"))
    top_eigenvector_7 = pd.read_csv(os.path.join(CSV_DIR, "top_eigenvector_jdk17.csv"))
    top_eigenvector_8 = pd.read_csv(os.path.join(CSV_DIR, "top_eigenvector_jdk18.csv"))
    
    # Load Katz, Clustering, and PageRank data if available
    try:
        top_katz_7 = pd.read_csv(os.path.join(CSV_DIR, "top_katz_jdk17.csv"))
        top_katz_8 = pd.read_csv(os.path.join(CSV_DIR, "top_katz_jdk18.csv"))
        top_katz_increase = pd.read_csv(os.path.join(CSV_DIR, "top_katz_increase.csv"))
        top_clustering_7 = pd.read_csv(os.path.join(CSV_DIR, "top_clustering_jdk17.csv"))
        top_clustering_8 = pd.read_csv(os.path.join(CSV_DIR, "top_clustering_jdk18.csv"))
        top_clustering_increase = pd.read_csv(os.path.join(CSV_DIR, "top_clustering_increase.csv"))
        top_pagerank_7 = pd.read_csv(os.path.join(CSV_DIR, "top_pagerank_jdk17.csv"))
        top_pagerank_8 = pd.read_csv(os.path.join(CSV_DIR, "top_pagerank_jdk18.csv"))
        top_pagerank_increase = pd.read_csv(os.path.join(CSV_DIR, "top_pagerank_increase.csv"))
    except FileNotFoundError:
        top_katz_7 = top_katz_8 = top_katz_increase = None
        top_clustering_7 = top_clustering_8 = top_clustering_increase = None
        top_pagerank_7 = top_pagerank_8 = top_pagerank_increase = None
    
    return (centrality_7, centrality_8, comparison, top_betweenness_increase, 
            top_eigenvector_increase, top_betweenness_7, top_betweenness_8,
            top_eigenvector_7, top_eigenvector_8, top_katz_7, top_katz_8, top_katz_increase,
            top_clustering_7, top_clustering_8, top_clustering_increase,
            top_pagerank_7, top_pagerank_8, top_pagerank_increase)

def plot_centrality_comparison(centrality_7, centrality_8):
    """Plot comparison of average centrality measures"""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3))
    fig.suptitle('Centrality Measures: JDK 1.7 → JDK 1.8', fontsize=12, fontweight='bold', y=1.05)
    
    width = 0.35
    x = np.arange(1)
    
    # Plot 1: Average Betweenness Centrality
    ax1 = axes[0]
    avg_between_7 = centrality_7['betweenness'].mean()
    avg_between_8 = centrality_8['betweenness'].mean()
    
    bars1 = ax1.bar(x - width/2, avg_between_7, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax1.bar(x + width/2, avg_between_8, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax1.set_xticks(x)
    ax1.set_xticklabels([''])
    ax1.set_ylabel('Average Betweenness Centrality', fontsize=10)
    ax1.set_title('Average Betweenness Centrality', fontsize=11, fontweight='bold')
    ax1.legend(fontsize=9, loc='upper left')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8,
                    color='black', fontweight='bold', rotation=90)
    
    # Plot 2: Average Eigenvector Centrality
    ax2 = axes[1]
    avg_eigen_7 = centrality_7['eigenvector'].mean()
    avg_eigen_8 = centrality_8['eigenvector'].mean()
    
    bars1 = ax2.bar(x - width/2, avg_eigen_7, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    bars2 = ax2.bar(x + width/2, avg_eigen_8, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    
    ax2.set_xticks(x)
    ax2.set_xticklabels([''])
    ax2.set_ylabel('Average Eigenvector Centrality', fontsize=10)
    ax2.set_title('Average Eigenvector Centrality', fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.6f}', ha='center', va='bottom', fontsize=8,
                    color='black', fontweight='bold', rotation=90)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '1_centrality_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 1_centrality_comparison.png")

def plot_top_centrality_nodes(top_betweenness_7, top_betweenness_8, top_eigenvector_7, top_eigenvector_8):
    """Plot top nodes by centrality for both versions"""
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    fig.suptitle('Top 10 Critical Files by Centrality', fontsize=14, fontweight='bold')
    
    # Plot 1: Top Betweenness (JDK 1.7)
    ax1 = axes[0, 0]
    top_10_bet_7 = top_betweenness_7.head(10).sort_values('betweenness', ascending=True)
    y_pos = np.arange(len(top_10_bet_7))
    bars = ax1.barh(y_pos, top_10_bet_7['betweenness'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_bet_7['classname']], fontsize=8)
    ax1.set_xlabel('Betweenness Centrality', fontsize=10)
    ax1.set_title('Top 10 by Betweenness (JDK 1.7)', fontsize=11, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Plot 2: Top Betweenness (JDK 1.8)
    ax2 = axes[0, 1]
    top_10_bet_8 = top_betweenness_8.head(10).sort_values('betweenness', ascending=True)
    y_pos = np.arange(len(top_10_bet_8))
    bars = ax2.barh(y_pos, top_10_bet_8['betweenness'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_bet_8['classname']], fontsize=8)
    ax2.set_xlabel('Betweenness Centrality', fontsize=10)
    ax2.set_title('Top 10 by Betweenness (JDK 1.8)', fontsize=11, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # Plot 3: Top Eigenvector (JDK 1.7)
    ax3 = axes[1, 0]
    top_10_eig_7 = top_eigenvector_7.head(10).sort_values('eigenvector', ascending=True)
    y_pos = np.arange(len(top_10_eig_7))
    bars = ax3.barh(y_pos, top_10_eig_7['eigenvector'], color='#3498db', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1] for name in top_10_eig_7['classname']], fontsize=8)
    ax3.set_xlabel('Eigenvector Centrality', fontsize=10)
    ax3.set_title('Top 10 by Eigenvector (JDK 1.7)', fontsize=11, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    
    # Plot 4: Top Eigenvector (JDK 1.8)
    ax4 = axes[1, 1]
    top_10_eig_8 = top_eigenvector_8.head(10).sort_values('eigenvector', ascending=True)
    y_pos = np.arange(len(top_10_eig_8))
    bars = ax4.barh(y_pos, top_10_eig_8['eigenvector'], color='#e74c3c', alpha=0.8)
    ax4.set_yticks(y_pos)
    ax4.set_yticklabels([name.split('.')[-1] for name in top_10_eig_8['classname']], fontsize=8)
    ax4.set_xlabel('Eigenvector Centrality', fontsize=10)
    ax4.set_title('Top 10 by Eigenvector (JDK 1.8)', fontsize=11, fontweight='bold')
    ax4.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '2_top_centrality_nodes.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 2_top_centrality_nodes.png")

def plot_centrality_drift(top_betweenness_increase, top_eigenvector_increase):
    """Plot nodes with largest centrality changes"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle('Centrality Drift: Top 10 Nodes with Largest Increases', fontsize=14, fontweight='bold')
    
    # Plot 1: Top Betweenness Increases
    ax1 = axes[0]
    top_10_bet = top_betweenness_increase.head(10).sort_values('betweenness_change', ascending=True)
    y_pos = np.arange(len(top_10_bet))
    bars = ax1.barh(y_pos, top_10_bet['betweenness_change'], color='#2ecc71', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_bet['classname']], fontsize=9)
    ax1.set_xlabel('Change in Betweenness Centrality', fontsize=11)
    ax1.set_title('Top 10 Betweenness Centrality Increases', fontsize=12, fontweight='bold')
    ax1.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax1.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.6f}', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    # Plot 2: Top Eigenvector Increases
    ax2 = axes[1]
    top_10_eig = top_eigenvector_increase.head(10).sort_values('eigenvector_change', ascending=True)
    y_pos = np.arange(len(top_10_eig))
    bars = ax2.barh(y_pos, top_10_eig['eigenvector_change'], color='#2ecc71', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_eig['classname']], fontsize=9)
    ax2.set_xlabel('Change in Eigenvector Centrality', fontsize=11)
    ax2.set_title('Top 10 Eigenvector Centrality Increases', fontsize=12, fontweight='bold')
    ax2.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars):
        width = bar.get_width()
        ax2.text(width, bar.get_y() + bar.get_height()/2.,
                f'{width:.6f}', ha='left' if width >= 0 else 'right', va='center', fontsize=8)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '3_centrality_drift.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 3_centrality_drift.png")

def plot_centrality_distributions(centrality_7, centrality_8):
    """Plot centrality distributions"""
    from scipy import stats
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.5))
    fig.suptitle('Centrality Distribution Analysis', fontsize=14, fontweight='bold', y=1.05)
    
    # Filter out zeros for better visualization
    between_7 = centrality_7[centrality_7['betweenness'] > 0]['betweenness']
    between_8 = centrality_8[centrality_8['betweenness'] > 0]['betweenness']
    eigen_7 = centrality_7[centrality_7['eigenvector'] > 0]['eigenvector']
    eigen_8 = centrality_8[centrality_8['eigenvector'] > 0]['eigenvector']
    
    # Plot 1: Betweenness Distribution
    ax1 = axes[0]
    if len(between_7) > 1 and len(between_8) > 1:
        kde_7 = stats.gaussian_kde(between_7)
        kde_8 = stats.gaussian_kde(between_8)
        x_range_7 = np.linspace(between_7.min(), between_7.max(), 200)
        x_range_8 = np.linspace(between_8.min(), between_8.max(), 200)
        density_7 = kde_7(x_range_7)
        density_8 = kde_8(x_range_8)
        
        ax1.plot(x_range_7, density_7, color='#3498db', linewidth=2, label='JDK 1.7', alpha=0.8, marker='s', markevery=20, markersize=4)
        ax1.plot(x_range_8, density_8, color='#e74c3c', linewidth=2, label='JDK 1.8', alpha=0.8, marker='x', markevery=20, markersize=4)
        ax1.fill_between(x_range_7, density_7, alpha=0.15, color='#3498db')
        ax1.fill_between(x_range_8, density_8, alpha=0.15, color='#e74c3c')
    
    ax1.set_xlabel('Betweenness Centrality', fontsize=12)
    ax1.set_ylabel('Density', fontsize=12)
    ax1.set_title('Betweenness Centrality Distribution', fontsize=13, fontweight='bold')
    ax1.set_yscale('log')
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)
    
    # Plot 2: Eigenvector Distribution
    ax2 = axes[1]
    if len(eigen_7) > 1 and len(eigen_8) > 1:
        kde_7 = stats.gaussian_kde(eigen_7)
        kde_8 = stats.gaussian_kde(eigen_8)
        x_range_7 = np.linspace(eigen_7.min(), eigen_7.max(), 200)
        x_range_8 = np.linspace(eigen_8.min(), eigen_8.max(), 200)
        density_7 = kde_7(x_range_7)
        density_8 = kde_8(x_range_8)
        
        ax2.plot(x_range_7, density_7, color='#3498db', linewidth=2, label='JDK 1.7', alpha=0.8, marker='s', markevery=20, markersize=4)
        ax2.plot(x_range_8, density_8, color='#e74c3c', linewidth=2, label='JDK 1.8', alpha=0.8, marker='x', markevery=20, markersize=4)
        ax2.fill_between(x_range_7, density_7, alpha=0.15, color='#3498db')
        ax2.fill_between(x_range_8, density_8, alpha=0.15, color='#e74c3c')
    
    ax2.set_xlabel('Eigenvector Centrality', fontsize=12)
    ax2.set_ylabel('Density', fontsize=12)
    ax2.set_title('Eigenvector Centrality Distribution', fontsize=13, fontweight='bold')
    ax2.set_yscale('log')
    ax2.legend(fontsize=10)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '4_centrality_distributions.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 4_centrality_distributions.png")

def plot_centrality_correlation(centrality_7, centrality_8):
    """Plot correlation between betweenness and eigenvector centrality"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Correlation: Betweenness vs Eigenvector Centrality', fontsize=14, fontweight='bold')
    
    # Filter out zeros for better visualization
    bet_7 = centrality_7[centrality_7['betweenness'] > 0]['betweenness']
    eig_7 = centrality_7[centrality_7['eigenvector'] > 0]['eigenvector']
    bet_8 = centrality_8[centrality_8['betweenness'] > 0]['betweenness']
    eig_8 = centrality_8[centrality_8['eigenvector'] > 0]['eigenvector']
    
    # Align indices
    common_idx_7 = bet_7.index.intersection(eig_7.index)
    common_idx_8 = bet_8.index.intersection(eig_8.index)
    
    # Plot JDK 1.7
    ax1 = axes[0]
    if len(common_idx_7) > 0:
        scatter = ax1.scatter(bet_7.loc[common_idx_7], eig_7.loc[common_idx_7], 
                             alpha=0.5, s=20, color='#3498db', edgecolors='none')
        # Calculate correlation
        corr_7 = np.corrcoef(bet_7.loc[common_idx_7], eig_7.loc[common_idx_7])[0, 1]
        ax1.text(0.05, 0.95, f'Correlation: {corr_7:.3f}', transform=ax1.transAxes,
                fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax1.set_xlabel('Betweenness Centrality', fontsize=11)
    ax1.set_ylabel('Eigenvector Centrality', fontsize=11)
    ax1.set_title('JDK 1.7', fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.grid(alpha=0.3)
    
    # Plot JDK 1.8
    ax2 = axes[1]
    if len(common_idx_8) > 0:
        scatter = ax2.scatter(bet_8.loc[common_idx_8], eig_8.loc[common_idx_8], 
                             alpha=0.5, s=20, color='#e74c3c', edgecolors='none')
        # Calculate correlation
        corr_8 = np.corrcoef(bet_8.loc[common_idx_8], eig_8.loc[common_idx_8])[0, 1]
        ax2.text(0.05, 0.95, f'Correlation: {corr_8:.3f}', transform=ax2.transAxes,
                fontsize=11, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    ax2.set_xlabel('Betweenness Centrality', fontsize=11)
    ax2.set_ylabel('Eigenvector Centrality', fontsize=11)
    ax2.set_title('JDK 1.8', fontsize=12, fontweight='bold')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '5_centrality_correlation.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 5_centrality_correlation.png")

def plot_version_comparison_scatter(comparison):
    """Plot scatter comparison of JDK 7 vs JDK 8 values"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Centrality Comparison: JDK 1.7 vs JDK 1.8', fontsize=14, fontweight='bold')
    
    # Filter out zeros
    comparison_filtered = comparison[(comparison['betweenness_7'] > 0) & (comparison['betweenness_8'] > 0) &
                                     (comparison['eigenvector_7'] > 0) & (comparison['eigenvector_8'] > 0)]
    
    # Plot Betweenness
    ax1 = axes[0]
    max_val = max(comparison_filtered['betweenness_7'].max(), comparison_filtered['betweenness_8'].max())
    ax1.scatter(comparison_filtered['betweenness_7'], comparison_filtered['betweenness_8'],
               alpha=0.4, s=15, color='#3498db', edgecolors='none')
    ax1.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x', alpha=0.7)
    ax1.set_xlabel('Betweenness Centrality (JDK 1.7)', fontsize=11)
    ax1.set_ylabel('Betweenness Centrality (JDK 1.8)', fontsize=11)
    ax1.set_title('Betweenness Centrality Comparison', fontsize=12, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    
    # Plot Eigenvector
    ax2 = axes[1]
    max_val = max(comparison_filtered['eigenvector_7'].max(), comparison_filtered['eigenvector_8'].max())
    ax2.scatter(comparison_filtered['eigenvector_7'], comparison_filtered['eigenvector_8'],
               alpha=0.4, s=15, color='#e74c3c', edgecolors='none')
    ax2.plot([0, max_val], [0, max_val], 'r--', linewidth=2, label='y=x', alpha=0.7)
    ax2.set_xlabel('Eigenvector Centrality (JDK 1.7)', fontsize=11)
    ax2.set_ylabel('Eigenvector Centrality (JDK 1.8)', fontsize=11)
    ax2.set_title('Eigenvector Centrality Comparison', fontsize=12, fontweight='bold')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '6_version_comparison_scatter.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 6_version_comparison_scatter.png")

def plot_centrality_boxplots(centrality_7, centrality_8):
    """Plot box plots comparing distributions"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Centrality Distribution Comparison (Box Plots)', fontsize=14, fontweight='bold')
    
    # Filter out zeros
    bet_7 = centrality_7[centrality_7['betweenness'] > 0]['betweenness']
    bet_8 = centrality_8[centrality_8['betweenness'] > 0]['betweenness']
    eig_7 = centrality_7[centrality_7['eigenvector'] > 0]['eigenvector']
    eig_8 = centrality_8[centrality_8['eigenvector'] > 0]['eigenvector']
    
    # Plot Betweenness
    ax1 = axes[0]
    data_bet = [bet_7.values, bet_8.values]
    bp1 = ax1.boxplot(data_bet, labels=['JDK 1.7', 'JDK 1.8'], patch_artist=True,
                      showfliers=False, widths=0.6)
    bp1['boxes'][0].set_facecolor('#3498db')
    bp1['boxes'][0].set_alpha(0.7)
    bp1['boxes'][1].set_facecolor('#e74c3c')
    bp1['boxes'][1].set_alpha(0.7)
    ax1.set_ylabel('Betweenness Centrality', fontsize=11)
    ax1.set_title('Betweenness Centrality Distribution', fontsize=12, fontweight='bold')
    ax1.set_yscale('log')
    ax1.grid(axis='y', alpha=0.3)
    
    # Plot Eigenvector
    ax2 = axes[1]
    data_eig = [eig_7.values, eig_8.values]
    bp2 = ax2.boxplot(data_eig, labels=['JDK 1.7', 'JDK 1.8'], patch_artist=True,
                      showfliers=False, widths=0.6)
    bp2['boxes'][0].set_facecolor('#3498db')
    bp2['boxes'][0].set_alpha(0.7)
    bp2['boxes'][1].set_facecolor('#e74c3c')
    bp2['boxes'][1].set_alpha(0.7)
    ax2.set_ylabel('Eigenvector Centrality', fontsize=11)
    ax2.set_title('Eigenvector Centrality Distribution', fontsize=12, fontweight='bold')
    ax2.set_yscale('log')
    ax2.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '7_centrality_boxplots.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 7_centrality_boxplots.png")

def plot_change_distribution(comparison):
    """Plot distribution of centrality changes"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Distribution of Centrality Changes', fontsize=14, fontweight='bold')
    
    # Filter out zeros and very small changes
    bet_changes = comparison[comparison['betweenness_change'] != 0]['betweenness_change']
    eig_changes = comparison[comparison['eigenvector_change'] != 0]['eigenvector_change']
    
    # Plot Betweenness Changes
    ax1 = axes[0]
    ax1.hist(bet_changes, bins=50, color='#3498db', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Change')
    ax1.set_xlabel('Change in Betweenness Centrality', fontsize=11)
    ax1.set_ylabel('Frequency', fontsize=11)
    ax1.set_title('Betweenness Centrality Changes', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    
    # Plot Eigenvector Changes
    ax2 = axes[1]
    ax2.hist(eig_changes, bins=50, color='#e74c3c', alpha=0.7, edgecolor='black', linewidth=0.5)
    ax2.axvline(x=0, color='red', linestyle='--', linewidth=2, label='No Change')
    ax2.set_xlabel('Change in Eigenvector Centrality', fontsize=11)
    ax2.set_ylabel('Frequency', fontsize=11)
    ax2.set_title('Eigenvector Centrality Changes', fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '8_change_distribution.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 8_change_distribution.png")

def plot_combined_betweenness_analysis(top_betweenness_7, top_betweenness_8, top_betweenness_increase):
    """Combine top betweenness plots from figure 2 (upper two) and figure 3 (first one)"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
    fig.suptitle('Betweenness Centrality Analysis: Top Files and Changes', fontsize=14, fontweight='bold', y=1.05)
    
    # Plot 1: Top Betweenness (JDK 1.7) - from figure 2, upper left
    ax1 = axes[0]
    top_10_bet_7 = top_betweenness_7.head(10).sort_values('betweenness', ascending=False)
    y_pos = np.arange(len(top_10_bet_7))
    bars = ax1.barh(y_pos, top_10_bet_7['betweenness'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_bet_7['classname']], fontsize=9)
    ax1.set_xlabel('Betweenness Centrality', fontsize=12)
    ax1.set_title('Top 10 by Betweenness (JDK 1.7)', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='y', labelsize=9)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Plot 2: Top Betweenness (JDK 1.8) - from figure 2, upper right
    ax2 = axes[1]
    top_10_bet_8 = top_betweenness_8.head(10).sort_values('betweenness', ascending=False)
    y_pos = np.arange(len(top_10_bet_8))
    bars = ax2.barh(y_pos, top_10_bet_8['betweenness'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_bet_8['classname']], fontsize=9)
    ax2.set_xlabel('Betweenness Centrality', fontsize=12)
    ax2.set_title('Top 10 by Betweenness (JDK 1.8)', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelsize=9)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Plot 3: Top Betweenness Increases - from figure 3, first plot
    ax3 = axes[2]
    top_10_bet = top_betweenness_increase.head(10).sort_values('betweenness_change', ascending=False)
    y_pos = np.arange(len(top_10_bet))
    bars = ax3.barh(y_pos, top_10_bet['betweenness_change'], color='#2ecc71', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1] for name in top_10_bet['classname']], fontsize=9)
    ax3.set_xlabel('Change in Betweenness Centrality', fontsize=12)
    ax3.set_title('Top 10 Betweenness Centrality Increases', fontsize=13, fontweight='bold')
    ax3.tick_params(axis='y', labelsize=9)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '10_combined_betweenness_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 10_combined_betweenness_analysis.png")

def plot_combined_katz_analysis(top_katz_7, top_katz_8, top_katz_increase):
    """Combine top Katz Status Index plots similar to betweenness analysis"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
    fig.suptitle('Katz Status Index Analysis: Top Files and Changes', fontsize=14, fontweight='bold', y=1.05)
    
    # Plot 1: Top Katz (JDK 1.7)
    ax1 = axes[0]
    top_10_katz_7 = top_katz_7.head(10).sort_values('katz', ascending=False)
    y_pos = np.arange(len(top_10_katz_7))
    bars = ax1.barh(y_pos, top_10_katz_7['katz'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_katz_7['classname']], fontsize=9)
    ax1.set_xlabel('Katz Status Index', fontsize=12)
    ax1.set_title('Top 10 by Katz Status Index (JDK 1.7)', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='y', labelsize=9)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Plot 2: Top Katz (JDK 1.8)
    ax2 = axes[1]
    top_10_katz_8 = top_katz_8.head(10).sort_values('katz', ascending=False)
    y_pos = np.arange(len(top_10_katz_8))
    bars = ax2.barh(y_pos, top_10_katz_8['katz'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_katz_8['classname']], fontsize=9)
    ax2.set_xlabel('Katz Status Index', fontsize=12)
    ax2.set_title('Top 10 by Katz Status Index (JDK 1.8)', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelsize=9)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Plot 3: Top Katz Increases
    ax3 = axes[2]
    top_10_katz = top_katz_increase.head(10).sort_values('katz_change', ascending=False)
    y_pos = np.arange(len(top_10_katz))
    bars = ax3.barh(y_pos, top_10_katz['katz_change'], color='#2ecc71', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1] for name in top_10_katz['classname']], fontsize=9)
    ax3.set_xlabel('Change in Katz Status Index', fontsize=12)
    ax3.set_title('Top 10 Katz Status Index Increases', fontsize=13, fontweight='bold')
    ax3.tick_params(axis='y', labelsize=9)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '11_combined_katz_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 11_combined_katz_analysis.png")

def plot_combined_clustering_analysis(top_clustering_7, top_clustering_8, top_clustering_increase):
    """Combine top Clustering Coefficient plots similar to betweenness analysis"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
    fig.suptitle('Clustering Coefficient Analysis: Top Files and Changes', fontsize=14, fontweight='bold', y=1.05)
    
    # Plot 1: Top Clustering (JDK 1.7)
    ax1 = axes[0]
    top_10_clust_7 = top_clustering_7.head(10).sort_values('clustering', ascending=False)
    y_pos = np.arange(len(top_10_clust_7))
    bars = ax1.barh(y_pos, top_10_clust_7['clustering'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_clust_7['classname']], fontsize=9)
    ax1.set_xlabel('Clustering Coefficient', fontsize=12)
    ax1.set_title('Top 10 by Clustering Coefficient (JDK 1.7)', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='y', labelsize=9)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Plot 2: Top Clustering (JDK 1.8)
    ax2 = axes[1]
    top_10_clust_8 = top_clustering_8.head(10).sort_values('clustering', ascending=False)
    y_pos = np.arange(len(top_10_clust_8))
    bars = ax2.barh(y_pos, top_10_clust_8['clustering'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_clust_8['classname']], fontsize=9)
    ax2.set_xlabel('Clustering Coefficient', fontsize=12)
    ax2.set_title('Top 10 by Clustering Coefficient (JDK 1.8)', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelsize=9)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Plot 3: Top Clustering Increases
    ax3 = axes[2]
    top_10_clust = top_clustering_increase.head(10).sort_values('clustering_change', ascending=False)
    y_pos = np.arange(len(top_10_clust))
    bars = ax3.barh(y_pos, top_10_clust['clustering_change'], color='#2ecc71', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1] for name in top_10_clust['classname']], fontsize=9)
    ax3.set_xlabel('Change in Clustering Coefficient', fontsize=12)
    ax3.set_title('Top 10 Clustering Coefficient Increases', fontsize=13, fontweight='bold')
    ax3.tick_params(axis='y', labelsize=9)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '12_combined_clustering_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 12_combined_clustering_analysis.png")

def plot_scatter_comparison_three_measures(comparison):
    """Plot scatter comparison for Betweenness, Katz, Clustering Coefficient, and PageRank side by side"""
    fig, axes = plt.subplots(1, 4, figsize=(19.2, 3.5))
    fig.suptitle('Centrality Comparison: JDK 1.7 vs JDK 1.8', fontsize=14, fontweight='bold', y=1.05)
    
    # Plot 1: Betweenness Centrality
    ax1 = axes[0]
    comparison_filtered = comparison[(comparison['betweenness_7'] > 0) & (comparison['betweenness_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['betweenness_7'].max(), comparison_filtered['betweenness_8'].max())
        ax1.scatter(comparison_filtered['betweenness_7'], comparison_filtered['betweenness_8'],
                   alpha=0.5, s=30, color='#3498db', edgecolors='none')
        ax1.plot([0, max_val], [0, max_val], 'r--', linewidth=0.8, label='y=x', alpha=0.7)
    ax1.set_xlabel('Betweenness Centrality (JDK 1.7)', fontsize=12)
    ax1.set_ylabel('Betweenness Centrality (JDK 1.8)', fontsize=12)
    ax1.set_title('Betweenness Centrality Comparison', fontsize=13, fontweight='bold')
    ax1.set_xscale('log')
    ax1.set_yscale('log')
    ax1.legend(fontsize=9)
    ax1.grid(alpha=0.3)
    ax1.tick_params(axis='both', labelsize=9)
    
    # Plot 2: Katz Status Index
    ax2 = axes[1]
    comparison_filtered = comparison[(comparison['katz_7'] > 0) & (comparison['katz_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['katz_7'].max(), comparison_filtered['katz_8'].max())
        ax2.scatter(comparison_filtered['katz_7'], comparison_filtered['katz_8'],
                   alpha=0.5, s=30, color='#e74c3c', edgecolors='none')
        ax2.plot([0, max_val], [0, max_val], 'r--', linewidth=0.8, label='y=x', alpha=0.7)
    ax2.set_xlabel('Katz Status Index (JDK 1.7)', fontsize=12)
    ax2.set_ylabel('Katz Status Index (JDK 1.8)', fontsize=12)
    ax2.set_title('Katz Status Index Comparison', fontsize=13, fontweight='bold')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.tick_params(axis='both', labelsize=9)
    
    # Plot 3: Clustering Coefficient
    ax3 = axes[2]
    comparison_filtered = comparison[(comparison['clustering_7'] > 0) & (comparison['clustering_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['clustering_7'].max(), comparison_filtered['clustering_8'].max())
        ax3.scatter(comparison_filtered['clustering_7'], comparison_filtered['clustering_8'],
                   alpha=0.5, s=30, color='#2ecc71', edgecolors='none')
        ax3.plot([0, max_val], [0, max_val], 'r--', linewidth=0.8, label='y=x', alpha=0.7)
    ax3.set_xlabel('Clustering Coefficient (JDK 1.7)', fontsize=12)
    ax3.set_ylabel('Clustering Coefficient (JDK 1.8)', fontsize=12)
    ax3.set_title('Clustering Coefficient Comparison', fontsize=13, fontweight='bold')
    ax3.set_xscale('log')
    ax3.set_yscale('log')
    ax3.legend(fontsize=9)
    ax3.grid(alpha=0.3)
    ax3.tick_params(axis='both', labelsize=9)
    
    # Plot 4: PageRank
    ax4 = axes[3]
    comparison_filtered = comparison[(comparison['pagerank_7'] > 0) & (comparison['pagerank_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['pagerank_7'].max(), comparison_filtered['pagerank_8'].max())
        ax4.scatter(comparison_filtered['pagerank_7'], comparison_filtered['pagerank_8'],
                   alpha=0.5, s=30, color='#9b59b6', edgecolors='none')
        ax4.plot([0, max_val], [0, max_val], 'r--', linewidth=0.8, label='y=x', alpha=0.7)
    ax4.set_xlabel('PageRank (JDK 1.7)', fontsize=12)
    ax4.set_ylabel('PageRank (JDK 1.8)', fontsize=12)
    ax4.set_title('PageRank Comparison', fontsize=13, fontweight='bold')
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3)
    ax4.tick_params(axis='both', labelsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '13_scatter_comparison_three_measures.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 13_scatter_comparison_three_measures.png")

def plot_combined_pagerank_analysis(top_pagerank_7, top_pagerank_8, top_pagerank_increase):
    """Combine top PageRank plots similar to betweenness analysis"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 3.5))
    fig.suptitle('PageRank Analysis: Top Files and Changes', fontsize=14, fontweight='bold', y=1.05)
    
    # Plot 1: Top PageRank (JDK 1.7)
    ax1 = axes[0]
    top_10_pr_7 = top_pagerank_7.head(10).sort_values('pagerank', ascending=False)
    y_pos = np.arange(len(top_10_pr_7))
    bars = ax1.barh(y_pos, top_10_pr_7['pagerank'], color='#3498db', alpha=0.8)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([name.split('.')[-1] for name in top_10_pr_7['classname']], fontsize=9)
    ax1.set_xlabel('PageRank', fontsize=12)
    ax1.set_title('Top 10 by PageRank (JDK 1.7)', fontsize=13, fontweight='bold')
    ax1.tick_params(axis='y', labelsize=9)
    ax1.grid(axis='x', alpha=0.3)
    ax1.invert_yaxis()
    
    # Plot 2: Top PageRank (JDK 1.8)
    ax2 = axes[1]
    top_10_pr_8 = top_pagerank_8.head(10).sort_values('pagerank', ascending=False)
    y_pos = np.arange(len(top_10_pr_8))
    bars = ax2.barh(y_pos, top_10_pr_8['pagerank'], color='#e74c3c', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1] for name in top_10_pr_8['classname']], fontsize=9)
    ax2.set_xlabel('PageRank', fontsize=12)
    ax2.set_title('Top 10 by PageRank (JDK 1.8)', fontsize=13, fontweight='bold')
    ax2.tick_params(axis='y', labelsize=9)
    ax2.grid(axis='x', alpha=0.3)
    ax2.invert_yaxis()
    
    # Plot 3: Top PageRank Increases
    ax3 = axes[2]
    top_10_pr = top_pagerank_increase.head(10).sort_values('pagerank_change', ascending=False)
    y_pos = np.arange(len(top_10_pr))
    bars = ax3.barh(y_pos, top_10_pr['pagerank_change'], color='#2ecc71', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1] for name in top_10_pr['classname']], fontsize=9)
    ax3.set_xlabel('Change in PageRank', fontsize=12)
    ax3.set_title('Top 10 PageRank Increases', fontsize=13, fontweight='bold')
    ax3.tick_params(axis='y', labelsize=9)
    ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    ax3.grid(axis='x', alpha=0.3)
    ax3.invert_yaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, '14_combined_pagerank_analysis.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 14_combined_pagerank_analysis.png")

def plot_comprehensive_dashboard(centrality_7, centrality_8, comparison, top_betweenness_increase, top_eigenvector_increase):
    """Create a comprehensive dashboard with multiple views"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    fig.suptitle('Centrality Drift Analysis - Comprehensive Dashboard', fontsize=16, fontweight='bold', y=0.98)
    
    # 1. Average comparison (top left)
    ax1 = fig.add_subplot(gs[0, 0])
    metrics = ['Betweenness', 'Eigenvector']
    jdk7_vals = [centrality_7['betweenness'].mean(), centrality_7['eigenvector'].mean()]
    jdk8_vals = [centrality_8['betweenness'].mean(), centrality_8['eigenvector'].mean()]
    x = np.arange(len(metrics))
    width = 0.35
    ax1.bar(x - width/2, jdk7_vals, width, label='JDK 1.7', color='#3498db', alpha=0.8)
    ax1.bar(x + width/2, jdk8_vals, width, label='JDK 1.8', color='#e74c3c', alpha=0.8)
    ax1.set_ylabel('Average Centrality', fontsize=10)
    ax1.set_title('Average Centrality Comparison', fontsize=11, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9)
    ax1.legend(fontsize=8)
    ax1.grid(axis='y', alpha=0.3)
    
    # 2. Top 5 betweenness increase (top middle)
    ax2 = fig.add_subplot(gs[0, 1])
    top5_bet = top_betweenness_increase.head(5).sort_values('betweenness_change', ascending=True)
    y_pos = np.arange(len(top5_bet))
    ax2.barh(y_pos, top5_bet['betweenness_change'], color='#2ecc71', alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([name.split('.')[-1][:20] for name in top5_bet['classname']], fontsize=7)
    ax2.set_xlabel('Change', fontsize=9)
    ax2.set_title('Top 5 Betweenness Increases', fontsize=10, fontweight='bold')
    ax2.grid(axis='x', alpha=0.3)
    
    # 3. Top 5 eigenvector increase (top right)
    ax3 = fig.add_subplot(gs[0, 2])
    top5_eig = top_eigenvector_increase.head(5).sort_values('eigenvector_change', ascending=True)
    y_pos = np.arange(len(top5_eig))
    ax3.barh(y_pos, top5_eig['eigenvector_change'], color='#2ecc71', alpha=0.8)
    ax3.set_yticks(y_pos)
    ax3.set_yticklabels([name.split('.')[-1][:20] for name in top5_eig['classname']], fontsize=7)
    ax3.set_xlabel('Change', fontsize=9)
    ax3.set_title('Top 5 Eigenvector Increases', fontsize=10, fontweight='bold')
    ax3.grid(axis='x', alpha=0.3)
    
    # 4. Betweenness scatter (middle left)
    ax4 = fig.add_subplot(gs[1, 0])
    comparison_filtered = comparison[(comparison['betweenness_7'] > 0) & (comparison['betweenness_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['betweenness_7'].max(), comparison_filtered['betweenness_8'].max())
        ax4.scatter(comparison_filtered['betweenness_7'], comparison_filtered['betweenness_8'],
                   alpha=0.3, s=5, color='#3498db')
        ax4.plot([0, max_val], [0, max_val], 'r--', linewidth=1, alpha=0.5)
    ax4.set_xlabel('JDK 1.7', fontsize=9)
    ax4.set_ylabel('JDK 1.8', fontsize=9)
    ax4.set_title('Betweenness Comparison', fontsize=10, fontweight='bold')
    ax4.set_xscale('log')
    ax4.set_yscale('log')
    ax4.grid(alpha=0.3)
    
    # 5. Eigenvector scatter (middle center)
    ax5 = fig.add_subplot(gs[1, 1])
    comparison_filtered = comparison[(comparison['eigenvector_7'] > 0) & (comparison['eigenvector_8'] > 0)]
    if len(comparison_filtered) > 0:
        max_val = max(comparison_filtered['eigenvector_7'].max(), comparison_filtered['eigenvector_8'].max())
        ax5.scatter(comparison_filtered['eigenvector_7'], comparison_filtered['eigenvector_8'],
                   alpha=0.3, s=5, color='#e74c3c')
        ax5.plot([0, max_val], [0, max_val], 'r--', linewidth=1, alpha=0.5)
    ax5.set_xlabel('JDK 1.7', fontsize=9)
    ax5.set_ylabel('JDK 1.8', fontsize=9)
    ax5.set_title('Eigenvector Comparison', fontsize=10, fontweight='bold')
    ax5.set_xscale('log')
    ax5.set_yscale('log')
    ax5.grid(alpha=0.3)
    
    # 6. Change histogram (middle right)
    ax6 = fig.add_subplot(gs[1, 2])
    bet_changes = comparison[comparison['betweenness_change'] != 0]['betweenness_change']
    ax6.hist(bet_changes, bins=30, color='#3498db', alpha=0.7, edgecolor='black', linewidth=0.3)
    ax6.axvline(x=0, color='red', linestyle='--', linewidth=1.5)
    ax6.set_xlabel('Change', fontsize=9)
    ax6.set_ylabel('Frequency', fontsize=9)
    ax6.set_title('Betweenness Change Distribution', fontsize=10, fontweight='bold')
    ax6.grid(alpha=0.3)
    
    # 7. Box plot betweenness (bottom left)
    ax7 = fig.add_subplot(gs[2, 0])
    bet_7 = centrality_7[centrality_7['betweenness'] > 0]['betweenness']
    bet_8 = centrality_8[centrality_8['betweenness'] > 0]['betweenness']
    bp1 = ax7.boxplot([bet_7.values, bet_8.values], labels=['JDK 1.7', 'JDK 1.8'],
                     patch_artist=True, showfliers=False, widths=0.6)
    bp1['boxes'][0].set_facecolor('#3498db')
    bp1['boxes'][0].set_alpha(0.7)
    bp1['boxes'][1].set_facecolor('#e74c3c')
    bp1['boxes'][1].set_alpha(0.7)
    ax7.set_ylabel('Betweenness', fontsize=9)
    ax7.set_title('Betweenness Distribution', fontsize=10, fontweight='bold')
    ax7.set_yscale('log')
    ax7.grid(axis='y', alpha=0.3)
    
    # 8. Box plot eigenvector (bottom center)
    ax8 = fig.add_subplot(gs[2, 1])
    eig_7 = centrality_7[centrality_7['eigenvector'] > 0]['eigenvector']
    eig_8 = centrality_8[centrality_8['eigenvector'] > 0]['eigenvector']
    bp2 = ax8.boxplot([eig_7.values, eig_8.values], labels=['JDK 1.7', 'JDK 1.8'],
                     patch_artist=True, showfliers=False, widths=0.6)
    bp2['boxes'][0].set_facecolor('#3498db')
    bp2['boxes'][0].set_alpha(0.7)
    bp2['boxes'][1].set_facecolor('#e74c3c')
    bp2['boxes'][1].set_alpha(0.7)
    ax8.set_ylabel('Eigenvector', fontsize=9)
    ax8.set_title('Eigenvector Distribution', fontsize=10, fontweight='bold')
    ax8.set_yscale('log')
    ax8.grid(axis='y', alpha=0.3)
    
    # 9. Statistics summary (bottom right)
    ax9 = fig.add_subplot(gs[2, 2])
    ax9.axis('off')
    stats_text = f"""
    Statistics Summary:
    
    JDK 1.7:
    • Nodes: {len(centrality_7):,}
    • Avg Betweenness: {centrality_7['betweenness'].mean():.6f}
    • Avg Eigenvector: {centrality_7['eigenvector'].mean():.6f}
    
    JDK 1.8:
    • Nodes: {len(centrality_8):,}
    • Avg Betweenness: {centrality_8['betweenness'].mean():.6f}
    • Avg Eigenvector: {centrality_8['eigenvector'].mean():.6f}
    
    Changes:
    • Betweenness: {centrality_8['betweenness'].mean() - centrality_7['betweenness'].mean():+.6f}
    • Eigenvector: {centrality_8['eigenvector'].mean() - centrality_7['eigenvector'].mean():+.6f}
    """
    ax9.text(0.1, 0.5, stats_text, fontsize=9, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.savefig(os.path.join(FIGURES_DIR, '9_comprehensive_dashboard.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: 9_comprehensive_dashboard.png")

def main():
    """Main function to generate all visualizations"""
    print("="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    # Load data
    print("\nLoading data...")
    try:
        (centrality_7, centrality_8, comparison, top_betweenness_increase, 
         top_eigenvector_increase, top_betweenness_7, top_betweenness_8,
         top_eigenvector_7, top_eigenvector_8, top_katz_7, top_katz_8, top_katz_increase,
         top_clustering_7, top_clustering_8, top_clustering_increase,
         top_pagerank_7, top_pagerank_8, top_pagerank_increase) = load_data()
        
        # Generate all plots
        print("\nGenerating plots...")
        plot_centrality_comparison(centrality_7, centrality_8)
        plot_top_centrality_nodes(top_betweenness_7, top_betweenness_8, top_eigenvector_7, top_eigenvector_8)
        plot_centrality_drift(top_betweenness_increase, top_eigenvector_increase)
        plot_centrality_distributions(centrality_7, centrality_8)
        plot_centrality_correlation(centrality_7, centrality_8)
        plot_version_comparison_scatter(comparison)
        plot_centrality_boxplots(centrality_7, centrality_8)
        plot_change_distribution(comparison)
        plot_comprehensive_dashboard(centrality_7, centrality_8, comparison, 
                                    top_betweenness_increase, top_eigenvector_increase)
        plot_combined_betweenness_analysis(top_betweenness_7, top_betweenness_8, top_betweenness_increase)
        
        # Generate Katz and Clustering visualizations if data is available
        if top_katz_7 is not None and top_katz_8 is not None and top_katz_increase is not None:
            plot_combined_katz_analysis(top_katz_7, top_katz_8, top_katz_increase)
        
        if top_clustering_7 is not None and top_clustering_8 is not None and top_clustering_increase is not None:
            plot_combined_clustering_analysis(top_clustering_7, top_clustering_8, top_clustering_increase)
        
        if top_pagerank_7 is not None and top_pagerank_8 is not None and top_pagerank_increase is not None:
            plot_combined_pagerank_analysis(top_pagerank_7, top_pagerank_8, top_pagerank_increase)
        
        # Generate scatter comparison for four measures (including PageRank)
        plot_scatter_comparison_three_measures(comparison)
        
        print("\n" + "="*60)
        print("All visualizations generated successfully!")
        print("="*60)
        print(f"\nFigures saved in: {FIGURES_DIR}/")
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please run analyze_centrality.py first to generate the CSV files.")

if __name__ == "__main__":
    main()

