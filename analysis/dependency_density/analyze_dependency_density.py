"""
Analysis: Evolution of Dependency Density
Measures:
1. Average out-degree (imports per file)
2. Average in-degree (files depending on a file)
3. Growth of "hub" files
"""

import pandas as pd
import numpy as np
from collections import Counter
import os

# Paths
DATA_DIR = "../../dataset"
RESULTS_DIR = "."

def load_network(version):
    """Load classes and edges for a given JDK version"""
    classes_file = os.path.join(DATA_DIR, f"classes_1_{version}.csv")
    edges_file = os.path.join(DATA_DIR, f"edges_1_{version}.csv")
    
    classes = pd.read_csv(classes_file)
    edges = pd.read_csv(edges_file)
    
    return classes, edges

def calculate_degrees(edges, num_nodes):
    """Calculate in-degree and out-degree for each node"""
    # Initialize degree arrays
    out_degree = np.zeros(num_nodes, dtype=int)
    in_degree = np.zeros(num_nodes, dtype=int)
    
    # Count degrees
    from_counts = Counter(edges['from'])
    to_counts = Counter(edges['to'])
    
    for node_id, count in from_counts.items():
        if node_id < num_nodes:
            out_degree[node_id] = count
    
    for node_id, count in to_counts.items():
        if node_id < num_nodes:
            in_degree[node_id] = count
    
    return in_degree, out_degree

def analyze_version(version):
    """Analyze a single JDK version"""
    print(f"\n{'='*60}")
    print(f"Analyzing JDK 1.{version}")
    print(f"{'='*60}")
    
    classes, edges = load_network(version)
    num_nodes = len(classes)
    num_edges = len(edges)
    
    print(f"Nodes: {num_nodes:,}")
    print(f"Edges: {num_edges:,}")
    
    # Calculate degrees
    in_degree, out_degree = calculate_degrees(edges, num_nodes)
    
    # Calculate statistics
    avg_out_degree = np.mean(out_degree)
    avg_in_degree = np.mean(in_degree)
    
    # Find hub files (top 20 by in-degree and out-degree)
    top_in_degree_idx = np.argsort(in_degree)[-20:][::-1]
    top_out_degree_idx = np.argsort(out_degree)[-20:][::-1]
    
    # Create hub files dataframe
    hub_in_degree = pd.DataFrame({
        'idx': top_in_degree_idx,
        'classname': classes.loc[top_in_degree_idx, 'classname'].values,
        'in_degree': in_degree[top_in_degree_idx]
    })
    
    hub_out_degree = pd.DataFrame({
        'idx': top_out_degree_idx,
        'classname': classes.loc[top_out_degree_idx, 'classname'].values,
        'out_degree': out_degree[top_out_degree_idx]
    })
    
    # Add degrees to classes dataframe for full analysis
    classes_with_degrees = classes.copy()
    classes_with_degrees['in_degree'] = in_degree
    classes_with_degrees['out_degree'] = out_degree
    
    results = {
        'version': version,
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'avg_out_degree': avg_out_degree,
        'avg_in_degree': avg_in_degree,
        'median_out_degree': np.median(out_degree),
        'median_in_degree': np.median(in_degree),
        'max_out_degree': np.max(out_degree),
        'max_in_degree': np.max(in_degree),
        'hub_in_degree': hub_in_degree,
        'hub_out_degree': hub_out_degree,
        'classes_with_degrees': classes_with_degrees
    }
    
    print(f"\nAverage Out-Degree (imports per file): {avg_out_degree:.2f}")
    print(f"Average In-Degree (files depending on a file): {avg_in_degree:.2f}")
    print(f"Median Out-Degree: {np.median(out_degree):.2f}")
    print(f"Median In-Degree: {np.median(in_degree):.2f}")
    print(f"Max Out-Degree: {np.max(out_degree)}")
    print(f"Max In-Degree: {np.max(in_degree)}")
    
    return results

def compare_versions(results_7, results_8):
    """Compare JDK 1.7 and 1.8"""
    print(f"\n{'='*60}")
    print("EVOLUTION ANALYSIS: JDK 1.7 → JDK 1.8")
    print(f"{'='*60}")
    
    # Calculate growth
    node_growth = results_8['num_nodes'] - results_7['num_nodes']
    edge_growth = results_8['num_edges'] - results_7['num_edges']
    avg_out_degree_change = results_8['avg_out_degree'] - results_7['avg_out_degree']
    avg_in_degree_change = results_8['avg_in_degree'] - results_7['avg_in_degree']
    
    print(f"\nNetwork Growth:")
    print(f"  Nodes: {results_7['num_nodes']:,} → {results_8['num_nodes']:,} (+{node_growth:,}, {node_growth/results_7['num_nodes']*100:.2f}%)")
    print(f"  Edges: {results_7['num_edges']:,} → {results_8['num_edges']:,} (+{edge_growth:,}, {edge_growth/results_7['num_edges']*100:.2f}%)")
    
    print(f"\nDependency Density Evolution:")
    print(f"  Average Out-Degree: {results_7['avg_out_degree']:.2f} → {results_8['avg_out_degree']:.2f} ({avg_out_degree_change:+.2f}, {avg_out_degree_change/results_7['avg_out_degree']*100:+.2f}%)")
    print(f"  Average In-Degree: {results_7['avg_in_degree']:.2f} → {results_8['avg_in_degree']:.2f} ({avg_in_degree_change:+.2f}, {avg_in_degree_change/results_7['avg_in_degree']*100:+.2f}%)")
    
    # Hub file growth analysis
    print(f"\nHub Files Growth:")
    print(f"  Max Out-Degree: {results_7['max_out_degree']} → {results_8['max_out_degree']} ({results_8['max_out_degree'] - results_7['max_out_degree']:+d})")
    print(f"  Max In-Degree: {results_7['max_in_degree']} → {results_8['max_in_degree']} ({results_8['max_in_degree'] - results_7['max_in_degree']:+d})")
    
    # Compare top hub files
    print(f"\nTop 10 Hub Files by In-Degree (JDK 1.8):")
    print(results_8['hub_in_degree'].head(10).to_string(index=False))
    
    print(f"\nTop 10 Hub Files by Out-Degree (JDK 1.8):")
    print(results_8['hub_out_degree'].head(10).to_string(index=False))
    
    # Create comparison summary
    comparison = pd.DataFrame({
        'Metric': [
            'Total Nodes',
            'Total Edges',
            'Average Out-Degree',
            'Average In-Degree',
            'Median Out-Degree',
            'Median In-Degree',
            'Max Out-Degree',
            'Max In-Degree'
        ],
        'JDK 1.7': [
            results_7['num_nodes'],
            results_7['num_edges'],
            results_7['avg_out_degree'],
            results_7['avg_in_degree'],
            results_7['median_out_degree'],
            results_7['median_in_degree'],
            results_7['max_out_degree'],
            results_7['max_in_degree']
        ],
        'JDK 1.8': [
            results_8['num_nodes'],
            results_8['num_edges'],
            results_8['avg_out_degree'],
            results_8['avg_in_degree'],
            results_8['median_out_degree'],
            results_8['median_in_degree'],
            results_8['max_out_degree'],
            results_8['max_in_degree']
        ],
        'Change': [
            node_growth,
            edge_growth,
            avg_out_degree_change,
            avg_in_degree_change,
            results_8['median_out_degree'] - results_7['median_out_degree'],
            results_8['median_in_degree'] - results_7['median_in_degree'],
            results_8['max_out_degree'] - results_7['max_out_degree'],
            results_8['max_in_degree'] - results_7['max_in_degree']
        ],
        'Change (%)': [
            node_growth/results_7['num_nodes']*100,
            edge_growth/results_7['num_edges']*100,
            avg_out_degree_change/results_7['avg_out_degree']*100,
            avg_in_degree_change/results_7['avg_in_degree']*100,
            (results_8['median_out_degree'] - results_7['median_out_degree'])/results_7['median_out_degree']*100,
            (results_8['median_in_degree'] - results_7['median_in_degree'])/results_7['median_in_degree']*100,
            (results_8['max_out_degree'] - results_7['max_out_degree'])/results_7['max_out_degree']*100 if results_7['max_out_degree'] > 0 else 0,
            (results_8['max_in_degree'] - results_7['max_in_degree'])/results_7['max_in_degree']*100 if results_7['max_in_degree'] > 0 else 0
        ]
    })
    
    return comparison

def save_results(results_7, results_8, comparison):
    """Save all results to files"""
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    # Save summary statistics
    comparison.to_csv(os.path.join(RESULTS_DIR, "dependency_density_comparison.csv"), index=False)
    print("✓ Saved: dependency_density_comparison.csv")
    
    # Save hub files for each version
    results_7['hub_in_degree'].to_csv(os.path.join(RESULTS_DIR, "hub_files_in_degree_jdk17.csv"), index=False)
    results_7['hub_out_degree'].to_csv(os.path.join(RESULTS_DIR, "hub_files_out_degree_jdk17.csv"), index=False)
    print("✓ Saved: hub_files_in_degree_jdk17.csv")
    print("✓ Saved: hub_files_out_degree_jdk17.csv")
    
    results_8['hub_in_degree'].to_csv(os.path.join(RESULTS_DIR, "hub_files_in_degree_jdk18.csv"), index=False)
    results_8['hub_out_degree'].to_csv(os.path.join(RESULTS_DIR, "hub_files_out_degree_jdk18.csv"), index=False)
    print("✓ Saved: hub_files_in_degree_jdk18.csv")
    print("✓ Saved: hub_files_out_degree_jdk18.csv")
    
    # Save full degree distributions
    results_7['classes_with_degrees'].to_csv(os.path.join(RESULTS_DIR, "all_classes_with_degrees_jdk17.csv"), index=False)
    results_8['classes_with_degrees'].to_csv(os.path.join(RESULTS_DIR, "all_classes_with_degrees_jdk18.csv"), index=False)
    print("✓ Saved: all_classes_with_degrees_jdk17.csv")
    print("✓ Saved: all_classes_with_degrees_jdk18.csv")
    
    # Create a summary text report
    with open(os.path.join(RESULTS_DIR, "summary_report.txt"), "w") as f:
        f.write("DEPENDENCY DENSITY EVOLUTION ANALYSIS\n")
        f.write("="*60 + "\n\n")
        
        f.write("JDK 1.7 Statistics:\n")
        f.write(f"  Nodes: {results_7['num_nodes']:,}\n")
        f.write(f"  Edges: {results_7['num_edges']:,}\n")
        f.write(f"  Average Out-Degree: {results_7['avg_out_degree']:.2f}\n")
        f.write(f"  Average In-Degree: {results_7['avg_in_degree']:.2f}\n")
        f.write(f"  Max Out-Degree: {results_7['max_out_degree']}\n")
        f.write(f"  Max In-Degree: {results_7['max_in_degree']}\n\n")
        
        f.write("JDK 1.8 Statistics:\n")
        f.write(f"  Nodes: {results_8['num_nodes']:,}\n")
        f.write(f"  Edges: {results_8['num_edges']:,}\n")
        f.write(f"  Average Out-Degree: {results_8['avg_out_degree']:.2f}\n")
        f.write(f"  Average In-Degree: {results_8['avg_in_degree']:.2f}\n")
        f.write(f"  Max Out-Degree: {results_8['max_out_degree']}\n")
        f.write(f"  Max In-Degree: {results_8['max_in_degree']}\n\n")
        
        f.write("Evolution (JDK 1.7 → JDK 1.8):\n")
        node_growth = results_8['num_nodes'] - results_7['num_nodes']
        edge_growth = results_8['num_edges'] - results_7['num_edges']
        avg_out_change = results_8['avg_out_degree'] - results_7['avg_out_degree']
        avg_in_change = results_8['avg_in_degree'] - results_7['avg_in_degree']
        
        f.write(f"  Node Growth: +{node_growth:,} ({node_growth/results_7['num_nodes']*100:.2f}%)\n")
        f.write(f"  Edge Growth: +{edge_growth:,} ({edge_growth/results_7['num_edges']*100:.2f}%)\n")
        f.write(f"  Avg Out-Degree Change: {avg_out_change:+.2f} ({avg_out_change/results_7['avg_out_degree']*100:+.2f}%)\n")
        f.write(f"  Avg In-Degree Change: {avg_in_change:+.2f} ({avg_in_change/results_7['avg_in_degree']*100:+.2f}%)\n\n")
        
        f.write("Top 10 Hub Files by In-Degree (JDK 1.8):\n")
        f.write(results_8['hub_in_degree'].head(10).to_string(index=False))
        f.write("\n\n")
        
        f.write("Top 10 Hub Files by Out-Degree (JDK 1.8):\n")
        f.write(results_8['hub_out_degree'].head(10).to_string(index=False))
        f.write("\n")
    
    print("✓ Saved: summary_report.txt")
    print("\nAll results saved successfully!")

def main():
    """Main analysis function"""
    print("DEPENDENCY DENSITY EVOLUTION ANALYSIS")
    print("="*60)
    
    # Analyze both versions
    results_7 = analyze_version(7)
    results_8 = analyze_version(8)
    
    # Compare versions
    comparison = compare_versions(results_7, results_8)
    
    # Save results
    save_results(results_7, results_8, comparison)
    
    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

