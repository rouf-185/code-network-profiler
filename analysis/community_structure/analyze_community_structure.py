"""
Analysis: Cluster / Community Structure Changes
Measures:
1. Number of clusters
2. Size of clusters
3. Modularity score
"""

import pandas as pd
import numpy as np
from collections import defaultdict, Counter, deque
import os

# Try to import NetworkX and community detection libraries
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
    try:
        import community.community_louvain as community_louvain
        LOUVAIN_AVAILABLE = True
    except ImportError:
        try:
            import networkx.algorithms.community as nx_comm
            LOUVAIN_AVAILABLE = False
            print("Warning: python-louvain not available, using NetworkX community detection")
        except ImportError:
            LOUVAIN_AVAILABLE = False
            print("Warning: Using basic community detection")
except ImportError:
    NETWORKX_AVAILABLE = False
    LOUVAIN_AVAILABLE = False
    print("Warning: NetworkX not available, using basic graph implementation")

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

def build_graph(classes, edges):
    """Build a graph from edges - returns adjacency list"""
    if NETWORKX_AVAILABLE:
        G = nx.DiGraph()
        # Add all nodes
        for idx, row in classes.iterrows():
            G.add_node(row['idx'], classname=row['classname'])
        # Add edges
        for idx, row in edges.iterrows():
            from_node = row['from']
            to_node = row['to']
            if from_node in G and to_node in G:
                G.add_edge(from_node, to_node)
        return G
    else:
        # Build simple adjacency list representation
        graph = defaultdict(set)
        nodes = set(classes['idx'].values)
        
        for idx, row in edges.iterrows():
            from_node = row['from']
            to_node = row['to']
            if from_node in nodes and to_node in nodes:
                graph[from_node].add(to_node)
                graph[to_node].add(from_node)  # Make undirected for community detection
        
        return {'graph': graph, 'nodes': nodes, 'classes': classes}

def detect_communities_connected_components(graph_dict):
    """Detect communities using connected components (fallback method)"""
    graph = graph_dict['graph']
    nodes = graph_dict['nodes']
    
    visited = set()
    communities_list = []
    partition = {}
    
    def bfs(start):
        """BFS to find connected component"""
        component = []
        queue = deque([start])
        visited.add(start)
        
        while queue:
            node = queue.popleft()
            component.append(node)
            for neighbor in graph.get(node, set()):
                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(neighbor)
        
        return component
    
    # Find all connected components
    for node in nodes:
        if node not in visited:
            component = bfs(node)
            communities_list.append(component)
            comm_id = len(communities_list) - 1
            for n in component:
                partition[n] = comm_id
    
    # Calculate simple modularity approximation (based on internal vs external edges)
    # This is a simplified version
    total_edges = sum(len(neighbors) for neighbors in graph.values()) // 2
    if total_edges == 0:
        modularity = 0.0
    else:
        internal_edges = 0
        for comm in communities_list:
            comm_set = set(comm)
            for node in comm:
                internal_edges += len([n for n in graph.get(node, set()) if n in comm_set])
        internal_edges = internal_edges // 2
        modularity = (internal_edges / total_edges) if total_edges > 0 else 0.0
    
    return communities_list, modularity, partition

def detect_communities(G):
    """Detect communities using available algorithm"""
    if NETWORKX_AVAILABLE:
        # Convert to undirected graph for community detection
        G_undirected = G.to_undirected()
        
        if LOUVAIN_AVAILABLE:
            # Use python-louvain
            partition = community_louvain.best_partition(G_undirected)
            communities = {}
            for node, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = []
                communities[comm_id].append(node)
            communities_list = list(communities.values())
            
            # Calculate modularity
            modularity = community_louvain.modularity(partition, G_undirected)
        else:
            # Use NetworkX community detection
            communities_list = list(nx_comm.greedy_modularity_communities(G_undirected))
            # Convert to partition format for modularity calculation
            partition = {}
            for i, comm in enumerate(communities_list):
                for node in comm:
                    partition[node] = i
            
            # Calculate modularity
            modularity = nx_comm.modularity(G_undirected, communities_list)
    else:
        # Use connected components as communities
        communities_list, modularity, partition = detect_communities_connected_components(G)
    
    return communities_list, modularity, partition

def analyze_communities(communities_list, classes):
    """Analyze community structure"""
    num_communities = len(communities_list)
    
    # Calculate cluster sizes
    cluster_sizes = [len(comm) for comm in communities_list]
    
    # Create cluster information dataframe
    cluster_info = []
    for i, comm in enumerate(communities_list):
        cluster_info.append({
            'cluster_id': i,
            'size': len(comm),
            'nodes': comm
        })
    
    cluster_df = pd.DataFrame(cluster_info)
    cluster_df = cluster_df.sort_values('size', ascending=False)
    
    # Get classnames for each cluster
    cluster_details = []
    for idx, row in cluster_df.iterrows():
        node_indices = row['nodes']
        classnames = [classes[classes['idx'] == node]['classname'].values[0] 
                     for node in node_indices if len(classes[classes['idx'] == node]) > 0]
        cluster_details.append({
            'cluster_id': row['cluster_id'],
            'size': row['size'],
            'classnames': classnames[:10]  # First 10 classnames as sample
        })
    
    return {
        'num_communities': num_communities,
        'cluster_sizes': cluster_sizes,
        'cluster_df': cluster_df,
        'cluster_details': cluster_details
    }

def analyze_version(version):
    """Analyze community structure for a single JDK version"""
    print(f"\n{'='*60}")
    print(f"Analyzing JDK 1.{version} - Community Structure")
    print(f"{'='*60}")
    
    classes, edges = load_network(version)
    num_nodes = len(classes)
    num_edges = len(edges)
    
    print(f"Nodes: {num_nodes:,}")
    print(f"Edges: {num_edges:,}")
    
    # Build graph
    print("\nBuilding graph...")
    G = build_graph(classes, edges)
    if NETWORKX_AVAILABLE:
        print(f"Graph nodes: {G.number_of_nodes():,}")
        print(f"Graph edges: {G.number_of_edges():,}")
    else:
        print(f"Graph nodes: {len(G['nodes']):,}")
        print(f"Graph edges: {sum(len(neighbors) for neighbors in G['graph'].values()) // 2:,}")
    
    # Detect communities
    print("\nDetecting communities...")
    communities_list, modularity, partition = detect_communities(G)
    
    # Analyze communities
    community_analysis = analyze_communities(communities_list, classes)
    
    results = {
        'version': version,
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'num_communities': community_analysis['num_communities'],
        'modularity': modularity,
        'cluster_sizes': community_analysis['cluster_sizes'],
        'cluster_df': community_analysis['cluster_df'],
        'cluster_details': community_analysis['cluster_details'],
        'graph': G,
        'partition': partition
    }
    
    print(f"\nCommunity Structure Results:")
    print(f"  Number of Clusters: {community_analysis['num_communities']:,}")
    print(f"  Modularity Score: {modularity:.4f}")
    print(f"  Average Cluster Size: {np.mean(community_analysis['cluster_sizes']):.2f}")
    print(f"  Median Cluster Size: {np.median(community_analysis['cluster_sizes']):.2f}")
    print(f"  Largest Cluster Size: {np.max(community_analysis['cluster_sizes']):,}")
    print(f"  Smallest Cluster Size: {np.min(community_analysis['cluster_sizes']):,}")
    
    print(f"\nTop 10 Largest Clusters:")
    top_clusters = community_analysis['cluster_df'].head(10)
    for idx, row in top_clusters.iterrows():
        print(f"  Cluster {row['cluster_id']}: {row['size']:,} nodes")
    
    return results

def compare_versions(results_7, results_8):
    """Compare community structure between JDK 1.7 and 1.8"""
    print(f"\n{'='*60}")
    print("COMMUNITY STRUCTURE EVOLUTION: JDK 1.7 → JDK 1.8")
    print(f"{'='*60}")
    
    # Compare metrics
    num_clusters_change = results_8['num_communities'] - results_7['num_communities']
    modularity_change = results_8['modularity'] - results_7['modularity']
    
    print(f"\nCluster Metrics:")
    print(f"  Number of Clusters: {results_7['num_communities']:,} → {results_8['num_communities']:,} ({num_clusters_change:+,}, {num_clusters_change/results_7['num_communities']*100:+.2f}%)")
    print(f"  Modularity Score: {results_7['modularity']:.4f} → {results_8['modularity']:.4f} ({modularity_change:+.4f}, {modularity_change/results_7['modularity']*100:+.2f}%)")
    
    # Compare cluster sizes
    sizes_7 = results_7['cluster_sizes']
    sizes_8 = results_8['cluster_sizes']
    
    print(f"\nCluster Size Statistics:")
    print(f"  Average Size (JDK 1.7): {np.mean(sizes_7):.2f}")
    print(f"  Average Size (JDK 1.8): {np.mean(sizes_8):.2f}")
    print(f"  Median Size (JDK 1.7): {np.median(sizes_7):.2f}")
    print(f"  Median Size (JDK 1.8): {np.median(sizes_8):.2f}")
    print(f"  Largest Cluster (JDK 1.7): {np.max(sizes_7):,}")
    print(f"  Largest Cluster (JDK 1.8): {np.max(sizes_8):,}")
    
    # Create comparison summary
    comparison = pd.DataFrame({
        'Metric': [
            'Number of Clusters',
            'Modularity Score',
            'Average Cluster Size',
            'Median Cluster Size',
            'Largest Cluster Size',
            'Smallest Cluster Size'
        ],
        'JDK 1.7': [
            results_7['num_communities'],
            results_7['modularity'],
            np.mean(sizes_7),
            np.median(sizes_7),
            np.max(sizes_7),
            np.min(sizes_7)
        ],
        'JDK 1.8': [
            results_8['num_communities'],
            results_8['modularity'],
            np.mean(sizes_8),
            np.median(sizes_8),
            np.max(sizes_8),
            np.min(sizes_8)
        ],
        'Change': [
            num_clusters_change,
            modularity_change,
            np.mean(sizes_8) - np.mean(sizes_7),
            np.median(sizes_8) - np.median(sizes_7),
            np.max(sizes_8) - np.max(sizes_7),
            np.min(sizes_8) - np.min(sizes_7)
        ],
        'Change (%)': [
            num_clusters_change/results_7['num_communities']*100 if results_7['num_communities'] > 0 else 0,
            modularity_change/results_7['modularity']*100 if results_7['modularity'] != 0 else 0,
            (np.mean(sizes_8) - np.mean(sizes_7))/np.mean(sizes_7)*100 if np.mean(sizes_7) > 0 else 0,
            (np.median(sizes_8) - np.median(sizes_7))/np.median(sizes_7)*100 if np.median(sizes_7) > 0 else 0,
            (np.max(sizes_8) - np.max(sizes_7))/np.max(sizes_7)*100 if np.max(sizes_7) > 0 else 0,
            (np.min(sizes_8) - np.min(sizes_7))/np.min(sizes_7)*100 if np.min(sizes_7) > 0 else 0
        ]
    })
    
    return comparison

def save_results(results_7, results_8, comparison):
    """Save all results to files"""
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    # Save comparison statistics
    comparison.to_csv(os.path.join(RESULTS_DIR, "community_structure_comparison.csv"), index=False)
    print("✓ Saved: community_structure_comparison.csv")
    
    # Save cluster information for each version
    results_7['cluster_df'].to_csv(os.path.join(RESULTS_DIR, "cluster_info_jdk17.csv"), index=False)
    results_8['cluster_df'].to_csv(os.path.join(RESULTS_DIR, "cluster_info_jdk18.csv"), index=False)
    print("✓ Saved: cluster_info_jdk17.csv")
    print("✓ Saved: cluster_info_jdk18.csv")
    
    # Save cluster size distributions
    cluster_sizes_7 = pd.DataFrame({'cluster_size': results_7['cluster_sizes']})
    cluster_sizes_8 = pd.DataFrame({'cluster_size': results_8['cluster_sizes']})
    cluster_sizes_7.to_csv(os.path.join(RESULTS_DIR, "cluster_sizes_jdk17.csv"), index=False)
    cluster_sizes_8.to_csv(os.path.join(RESULTS_DIR, "cluster_sizes_jdk18.csv"), index=False)
    print("✓ Saved: cluster_sizes_jdk17.csv")
    print("✓ Saved: cluster_sizes_jdk18.csv")
    
    # Create summary text report
    with open(os.path.join(RESULTS_DIR, "summary_report.txt"), "w") as f:
        f.write("COMMUNITY STRUCTURE EVOLUTION ANALYSIS\n")
        f.write("="*60 + "\n\n")
        
        f.write("JDK 1.7 Statistics:\n")
        f.write(f"  Nodes: {results_7['num_nodes']:,}\n")
        f.write(f"  Edges: {results_7['num_edges']:,}\n")
        f.write(f"  Number of Clusters: {results_7['num_communities']:,}\n")
        f.write(f"  Modularity Score: {results_7['modularity']:.4f}\n")
        f.write(f"  Average Cluster Size: {np.mean(results_7['cluster_sizes']):.2f}\n")
        f.write(f"  Largest Cluster Size: {np.max(results_7['cluster_sizes']):,}\n\n")
        
        f.write("JDK 1.8 Statistics:\n")
        f.write(f"  Nodes: {results_8['num_nodes']:,}\n")
        f.write(f"  Edges: {results_8['num_edges']:,}\n")
        f.write(f"  Number of Clusters: {results_8['num_communities']:,}\n")
        f.write(f"  Modularity Score: {results_8['modularity']:.4f}\n")
        f.write(f"  Average Cluster Size: {np.mean(results_8['cluster_sizes']):.2f}\n")
        f.write(f"  Largest Cluster Size: {np.max(results_8['cluster_sizes']):,}\n\n")
        
        f.write("Evolution (JDK 1.7 → JDK 1.8):\n")
        num_clusters_change = results_8['num_communities'] - results_7['num_communities']
        modularity_change = results_8['modularity'] - results_7['modularity']
        
        f.write(f"  Number of Clusters: {num_clusters_change:+,} ({num_clusters_change/results_7['num_communities']*100:+.2f}%)\n")
        f.write(f"  Modularity Score: {modularity_change:+.4f} ({modularity_change/results_7['modularity']*100:+.2f}%)\n")
        f.write(f"  Average Cluster Size: {(np.mean(results_8['cluster_sizes']) - np.mean(results_7['cluster_sizes'])):+.2f}\n")
        f.write(f"  Largest Cluster Size: {(np.max(results_8['cluster_sizes']) - np.max(results_7['cluster_sizes'])):+,}\n\n")
        
        f.write("Top 10 Largest Clusters (JDK 1.8):\n")
        top_clusters = results_8['cluster_df'].head(10)
        for idx, row in top_clusters.iterrows():
            f.write(f"  Cluster {row['cluster_id']}: {row['size']:,} nodes\n")
    
    print("✓ Saved: summary_report.txt")
    print("\nAll results saved successfully!")

def main():
    """Main analysis function"""
    print("COMMUNITY STRUCTURE EVOLUTION ANALYSIS")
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

