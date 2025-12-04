"""
Analysis: Identification of Critical Files (Centrality Drift)
Measures:
1. Betweenness centrality
2. Eigenvector centrality
3. Changes in centrality from JDK 7 → JDK 8
"""

import pandas as pd
import numpy as np
from collections import defaultdict, deque
import os

# Try to import NetworkX for centrality calculations
try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    print("Warning: NetworkX not available, using basic centrality implementations")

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
    """Build a graph from edges"""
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
                graph[to_node].add(from_node)  # Make undirected for centrality
        
        return {'graph': graph, 'nodes': nodes, 'classes': classes}

def calculate_betweenness_centrality_basic(graph_dict, k=1000):
    """Calculate betweenness centrality using sampling for large graphs"""
    graph = graph_dict['graph']
    nodes = list(graph_dict['nodes'])
    n = len(nodes)
    
    betweenness = {node: 0.0 for node in nodes}
    
    # Use sampling for large graphs
    if n > k:
        import random
        sample_nodes = random.sample(nodes, k)
        print(f"  Using sampling: {k} nodes out of {n} for betweenness calculation")
    else:
        sample_nodes = nodes
    
    # For each sampled source, calculate shortest paths
    for idx, source in enumerate(sample_nodes):
        if (idx + 1) % 100 == 0:
            print(f"  Processing source {idx + 1}/{len(sample_nodes)}")
        
        # BFS to find shortest paths
        dist = {node: -1 for node in nodes}
        paths_count = {node: 0 for node in nodes}
        paths_count[source] = 1
        dist[source] = 0
        queue = deque([source])
        
        while queue:
            v = queue.popleft()
            for neighbor in graph.get(v, set()):
                if dist[neighbor] == -1:
                    dist[neighbor] = dist[v] + 1
                    paths_count[neighbor] = paths_count[v]
                    queue.append(neighbor)
                elif dist[neighbor] == dist[v] + 1:
                    paths_count[neighbor] += paths_count[v]
        
        # Backward pass to accumulate betweenness
        # Order nodes by distance (descending)
        nodes_by_dist = sorted([(dist[node], node) for node in nodes if dist[node] >= 0], reverse=True)
        delta = {node: 0.0 for node in nodes}
        
        for dist_val, target in nodes_by_dist:
            if target == source:
                continue
            # Find predecessors
            for neighbor in graph.get(target, set()):
                if dist[neighbor] == dist[target] - 1:
                    weight = paths_count[neighbor] / paths_count[target]
                    delta[neighbor] += weight * (1 + delta[target])
            if target != source:
                betweenness[target] += delta[target]
    
    # Normalize by number of samples
    if n > 2:
        scale = n / len(sample_nodes) if len(sample_nodes) < n else 1.0
        for node in nodes:
            betweenness[node] *= scale / ((n - 1) * (n - 2))
    
    return betweenness

def calculate_eigenvector_centrality_basic(graph_dict, max_iter=100, tol=1e-6):
    """Calculate eigenvector centrality using power iteration"""
    graph = graph_dict['graph']
    nodes = list(graph_dict['nodes'])
    n = len(nodes)
    
    if n == 0:
        return {node: 0.0 for node in nodes}
    
    # Create adjacency matrix index
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Initialize eigenvector
    x = np.ones(n) / np.sqrt(n)
    
    # Power iteration
    for _ in range(max_iter):
        x_new = np.zeros(n)
        for i, node in enumerate(nodes):
            for neighbor in graph.get(node, set()):
                if neighbor in node_to_idx:
                    j = node_to_idx[neighbor]
                    x_new[i] += x[j]
        
        # Normalize
        norm = np.linalg.norm(x_new)
        if norm == 0:
            break
        x_new = x_new / norm
        
        # Check convergence
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    
    # Return as dictionary
    eigenvector = {}
    for i, node in enumerate(nodes):
        eigenvector[node] = float(x[i])
    
    return eigenvector

def calculate_katz_centrality_basic(graph_dict, alpha=0.001, beta=1.0, max_iter=100, tol=1e-6):
    """Calculate Katz centrality (Status Index) using power iteration"""
    graph = graph_dict['graph']
    nodes = list(graph_dict['nodes'])
    n = len(nodes)
    
    if n == 0:
        return {node: 0.0 for node in nodes}
    
    # Use a smaller alpha to prevent overflow
    # Alpha should be less than 1/lambda_max for convergence
    # For large graphs, use a very small alpha
    if n > 1000:
        alpha = 0.0001
    else:
        alpha = 0.001
    
    # Create adjacency matrix index
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    
    # Initialize Katz centrality vector
    x = np.ones(n) * beta
    
    # Power iteration: x = alpha * A^T * x + beta
    for iteration in range(max_iter):
        x_new = np.ones(n) * beta
        for i, node in enumerate(nodes):
            for neighbor in graph.get(node, set()):
                if neighbor in node_to_idx:
                    j = node_to_idx[neighbor]
                    x_new[i] += alpha * x[j]
        
        # Normalize to prevent overflow
        max_val = np.max(x_new)
        if max_val > 1e10:
            x_new = x_new / max_val * 1e10
        
        # Check convergence
        if np.linalg.norm(x_new - x) < tol:
            break
        x = x_new
    
    # Normalize final result
    max_val = np.max(x)
    if max_val > 0:
        x = x / max_val
    
    # Return as dictionary
    katz = {}
    for i, node in enumerate(nodes):
        katz[node] = float(x[i])
    
    return katz

def calculate_clustering_coefficient_basic(graph_dict):
    """Calculate clustering coefficient for each node"""
    graph = graph_dict['graph']
    nodes = list(graph_dict['nodes'])
    
    clustering = {}
    
    for node in nodes:
        neighbors = list(graph.get(node, set()))
        k = len(neighbors)
        
        if k < 2:
            clustering[node] = 0.0
            continue
        
        # Count triangles (edges between neighbors)
        triangles = 0
        for i, neighbor1 in enumerate(neighbors):
            for neighbor2 in neighbors[i+1:]:
                if neighbor2 in graph.get(neighbor1, set()):
                    triangles += 1
        
        # Clustering coefficient: 2 * triangles / (k * (k - 1))
        max_possible = k * (k - 1) / 2.0
        if max_possible > 0:
            clustering[node] = triangles / max_possible
        else:
            clustering[node] = 0.0
    
    return clustering

def calculate_pagerank_basic(G, damping=0.85, max_iter=100, tol=1e-6):
    """Calculate PageRank using power iteration"""
    # If G is a dict (basic implementation), we need to rebuild directed graph from edges
    if isinstance(G, dict):
        # Need to rebuild from original edges - this is a limitation
        # For now, use a simplified approach with the graph structure
        graph = G['graph']
        nodes = list(G['nodes'])
    else:
        # NetworkX graph - convert to simple structure
        nodes = list(G.nodes())
        graph = defaultdict(set)
        for u, v in G.edges():
            graph[u].add(v)
    
    n = len(nodes)
    
    if n == 0:
        return {node: 0.0 for node in nodes}
    
    # Create adjacency matrix index and calculate out-degrees
    node_to_idx = {node: i for i, node in enumerate(nodes)}
    out_degree = {}
    in_links = defaultdict(list)  # Store which nodes point to each node
    
    for node in nodes:
        out_degree[node] = len(graph.get(node, set()))
        for neighbor in graph.get(node, set()):
            in_links[neighbor].append(node)
    
    # Initialize PageRank vector (uniform distribution)
    pr = np.ones(n) / n
    
    # Power iteration: PR = (1-d)/n + d * sum(PR(j)/out_degree(j))
    for iteration in range(max_iter):
        pr_new = np.ones(n) * (1 - damping) / n
        
        for i, node in enumerate(nodes):
            # Sum contributions from nodes pointing to this node
            for source_node in in_links.get(node, []):
                if out_degree[source_node] > 0:
                    j = node_to_idx[source_node]
                    pr_new[i] += damping * pr[j] / out_degree[source_node]
        
        # Check convergence
        if np.linalg.norm(pr_new - pr) < tol:
            break
        pr = pr_new
    
    # Return as dictionary
    pagerank = {}
    for i, node in enumerate(nodes):
        pagerank[node] = float(pr[i])
    
    return pagerank

def calculate_centrality(G):
    """Calculate centrality measures"""
    if NETWORKX_AVAILABLE:
        # Convert to undirected for centrality
        G_undirected = G.to_undirected()
        
        # Calculate betweenness centrality (sample for large graphs)
        if G.number_of_nodes() > 1000:
            # Use k=1000 random nodes for betweenness (faster)
            betweenness = nx.betweenness_centrality(G_undirected, k=1000)
        else:
            betweenness = nx.betweenness_centrality(G_undirected)
        
        # Calculate eigenvector centrality
        try:
            eigenvector = nx.eigenvector_centrality(G_undirected, max_iter=1000)
        except:
            # Fallback to power iteration
            eigenvector = nx.eigenvector_centrality_numpy(G_undirected)
        
        # Calculate Katz centrality (Status Index)
        try:
            # Use alpha < 1/lambda_max for convergence
            # For large graphs, use a very small alpha to prevent overflow
            if G.number_of_nodes() < 1000:
                try:
                    eigenvals = nx.adjacency_spectrum(G_undirected).real
                    max_eigenval = max(eigenvals) if len(eigenvals) > 0 else 1.0
                    alpha = min(0.1 / max_eigenval, 0.001) if max_eigenval > 0 else 0.001
                except:
                    alpha = 0.001
            else:
                alpha = 0.0001  # Very small alpha for large graphs
            katz = nx.katz_centrality(G_undirected, alpha=alpha, beta=1.0, max_iter=1000, normalized=True)
        except:
            # Fallback: use a very small safe alpha value
            alpha = 0.0001
            katz = nx.katz_centrality(G_undirected, alpha=alpha, beta=1.0, max_iter=1000, normalized=True)
        
        # Calculate clustering coefficient
        clustering = nx.clustering(G_undirected)
        
        # Calculate PageRank (works on directed graph)
        pagerank = nx.pagerank(G, alpha=0.85, max_iter=1000)
        
        return betweenness, eigenvector, katz, clustering, pagerank
    else:
        # Use basic implementations
        # For PageRank, use directed graph if available
        if isinstance(G, dict) and 'directed_graph' in G:
            directed_graph = {'graph': G['directed_graph'], 'nodes': G['nodes'], 'classes': G.get('classes', None)}
        elif isinstance(G, dict):
            # Fallback: use graph structure (may have both directions)
            directed_graph = G
        else:
            directed_graph = G
        
        betweenness = calculate_betweenness_centrality_basic(G)
        eigenvector = calculate_eigenvector_centrality_basic(G)
        katz = calculate_katz_centrality_basic(G)
        clustering = calculate_clustering_coefficient_basic(G)
        pagerank = calculate_pagerank_basic(directed_graph)
        return betweenness, eigenvector, katz, clustering, pagerank

def analyze_version(version):
    """Analyze centrality for a single JDK version"""
    print(f"\n{'='*60}")
    print(f"Analyzing JDK 1.{version} - Centrality Measures")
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
        # Build directed graph for PageRank
        G_directed = defaultdict(set)
        for idx, row in edges.iterrows():
            from_node = row['from']
            to_node = row['to']
            if from_node in G['nodes'] and to_node in G['nodes']:
                G_directed[from_node].add(to_node)
        G['directed_graph'] = G_directed
    
    # Calculate centrality
    print("\nCalculating centrality measures...")
    betweenness, eigenvector, katz, clustering, pagerank = calculate_centrality(G)
    
    # Create dataframe with centrality measures
    centrality_data = []
    for idx, row in classes.iterrows():
        node_id = row['idx']
        centrality_data.append({
            'idx': node_id,
            'classname': row['classname'],
            'betweenness': betweenness.get(node_id, 0.0),
            'eigenvector': eigenvector.get(node_id, 0.0),
            'katz': katz.get(node_id, 0.0),
            'clustering': clustering.get(node_id, 0.0),
            'pagerank': pagerank.get(node_id, 0.0)
        })
    
    centrality_df = pd.DataFrame(centrality_data)
    
    # Find top nodes by centrality
    top_betweenness = centrality_df.nlargest(20, 'betweenness')
    top_eigenvector = centrality_df.nlargest(20, 'eigenvector')
    top_katz = centrality_df.nlargest(20, 'katz')
    top_clustering = centrality_df.nlargest(20, 'clustering')
    top_pagerank = centrality_df.nlargest(20, 'pagerank')
    
    results = {
        'version': version,
        'num_nodes': num_nodes,
        'num_edges': num_edges,
        'centrality_df': centrality_df,
        'top_betweenness': top_betweenness,
        'top_eigenvector': top_eigenvector,
        'top_katz': top_katz,
        'top_clustering': top_clustering,
        'top_pagerank': top_pagerank,
        'avg_betweenness': centrality_df['betweenness'].mean(),
        'avg_eigenvector': centrality_df['eigenvector'].mean(),
        'avg_katz': centrality_df['katz'].mean(),
        'avg_clustering': centrality_df['clustering'].mean(),
        'avg_pagerank': centrality_df['pagerank'].mean(),
        'max_betweenness': centrality_df['betweenness'].max(),
        'max_eigenvector': centrality_df['eigenvector'].max(),
        'max_katz': centrality_df['katz'].max(),
        'max_clustering': centrality_df['clustering'].max(),
        'max_pagerank': centrality_df['pagerank'].max()
    }
    
    print(f"\nCentrality Statistics:")
    print(f"  Average Betweenness Centrality: {results['avg_betweenness']:.6f}")
    print(f"  Average Eigenvector Centrality: {results['avg_eigenvector']:.6f}")
    print(f"  Average Katz Status Index: {results['avg_katz']:.6f}")
    print(f"  Average Clustering Coefficient: {results['avg_clustering']:.6f}")
    print(f"  Average PageRank: {results['avg_pagerank']:.6f}")
    print(f"  Max Betweenness Centrality: {results['max_betweenness']:.6f}")
    print(f"  Max Eigenvector Centrality: {results['max_eigenvector']:.6f}")
    print(f"  Max Katz Status Index: {results['max_katz']:.6f}")
    print(f"  Max Clustering Coefficient: {results['max_clustering']:.6f}")
    print(f"  Max PageRank: {results['max_pagerank']:.6f}")
    
    print(f"\nTop 10 Nodes by Betweenness Centrality:")
    print(top_betweenness.head(10)[['classname', 'betweenness']].to_string(index=False))
    
    print(f"\nTop 10 Nodes by Eigenvector Centrality:")
    print(top_eigenvector.head(10)[['classname', 'eigenvector']].to_string(index=False))
    
    print(f"\nTop 10 Nodes by Katz Status Index:")
    print(top_katz.head(10)[['classname', 'katz']].to_string(index=False))
    
    print(f"\nTop 10 Nodes by Clustering Coefficient:")
    print(top_clustering.head(10)[['classname', 'clustering']].to_string(index=False))
    
    print(f"\nTop 10 Nodes by PageRank:")
    print(top_pagerank.head(10)[['classname', 'pagerank']].to_string(index=False))
    
    return results

def compare_versions(results_7, results_8):
    """Compare centrality between JDK 1.7 and 1.8"""
    print(f"\n{'='*60}")
    print("CENTRALITY DRIFT ANALYSIS: JDK 1.7 → JDK 1.8")
    print(f"{'='*60}")
    
    # Merge centrality dataframes
    merge_cols = ['idx', 'classname']
    comparison = results_7['centrality_df'][merge_cols + ['betweenness', 'eigenvector', 'katz', 'clustering', 'pagerank']].merge(
        results_8['centrality_df'][merge_cols + ['betweenness', 'eigenvector', 'katz', 'clustering', 'pagerank']],
        on=merge_cols,
        suffixes=('_7', '_8'),
        how='outer'
    ).fillna(0)
    
    # Calculate changes
    comparison['betweenness_change'] = comparison['betweenness_8'] - comparison['betweenness_7']
    comparison['eigenvector_change'] = comparison['eigenvector_8'] - comparison['eigenvector_7']
    comparison['katz_change'] = comparison['katz_8'] - comparison['katz_7']
    comparison['clustering_change'] = comparison['clustering_8'] - comparison['clustering_7']
    comparison['pagerank_change'] = comparison['pagerank_8'] - comparison['pagerank_7']
    comparison['betweenness_change_pct'] = np.where(
        comparison['betweenness_7'] > 0,
        (comparison['betweenness_change'] / comparison['betweenness_7']) * 100,
        0
    )
    comparison['eigenvector_change_pct'] = np.where(
        comparison['eigenvector_7'] > 0,
        (comparison['eigenvector_change'] / comparison['eigenvector_7']) * 100,
        0
    )
    comparison['katz_change_pct'] = np.where(
        comparison['katz_7'] > 0,
        (comparison['katz_change'] / comparison['katz_7']) * 100,
        0
    )
    comparison['clustering_change_pct'] = np.where(
        comparison['clustering_7'] > 0,
        (comparison['clustering_change'] / comparison['clustering_7']) * 100,
        0
    )
    comparison['pagerank_change_pct'] = np.where(
        comparison['pagerank_7'] > 0,
        (comparison['pagerank_change'] / comparison['pagerank_7']) * 100,
        0
    )
    
    # Find nodes with largest changes
    top_betweenness_increase = comparison.nlargest(20, 'betweenness_change')
    top_betweenness_decrease = comparison.nsmallest(20, 'betweenness_change')
    top_eigenvector_increase = comparison.nlargest(20, 'eigenvector_change')
    top_eigenvector_decrease = comparison.nsmallest(20, 'eigenvector_change')
    top_katz_increase = comparison.nlargest(20, 'katz_change')
    top_katz_decrease = comparison.nsmallest(20, 'katz_change')
    top_clustering_increase = comparison.nlargest(20, 'clustering_change')
    top_clustering_decrease = comparison.nsmallest(20, 'clustering_change')
    top_pagerank_increase = comparison.nlargest(20, 'pagerank_change')
    top_pagerank_decrease = comparison.nsmallest(20, 'pagerank_change')
    
    # Summary statistics
    avg_betweenness_change = results_8['avg_betweenness'] - results_7['avg_betweenness']
    avg_eigenvector_change = results_8['avg_eigenvector'] - results_7['avg_eigenvector']
    avg_katz_change = results_8['avg_katz'] - results_7['avg_katz']
    avg_clustering_change = results_8['avg_clustering'] - results_7['avg_clustering']
    avg_pagerank_change = results_8['avg_pagerank'] - results_7['avg_pagerank']
    
    print(f"\nAverage Centrality Changes:")
    print(f"  Betweenness: {results_7['avg_betweenness']:.6f} → {results_8['avg_betweenness']:.6f} ({avg_betweenness_change:+.6f})")
    print(f"  Eigenvector: {results_7['avg_eigenvector']:.6f} → {results_8['avg_eigenvector']:.6f} ({avg_eigenvector_change:+.6f})")
    print(f"  Katz Status Index: {results_7['avg_katz']:.6f} → {results_8['avg_katz']:.6f} ({avg_katz_change:+.6f})")
    print(f"  Clustering Coefficient: {results_7['avg_clustering']:.6f} → {results_8['avg_clustering']:.6f} ({avg_clustering_change:+.6f})")
    print(f"  PageRank: {results_7['avg_pagerank']:.6f} → {results_8['avg_pagerank']:.6f} ({avg_pagerank_change:+.6f})")
    
    print(f"\nTop 10 Nodes with Largest Betweenness Increase:")
    print(top_betweenness_increase.head(10)[['classname', 'betweenness_7', 'betweenness_8', 'betweenness_change']].to_string(index=False))
    
    print(f"\nTop 10 Nodes with Largest Eigenvector Increase:")
    print(top_eigenvector_increase.head(10)[['classname', 'eigenvector_7', 'eigenvector_8', 'eigenvector_change']].to_string(index=False))
    
    print(f"\nTop 10 Nodes with Largest Katz Status Index Increase:")
    print(top_katz_increase.head(10)[['classname', 'katz_7', 'katz_8', 'katz_change']].to_string(index=False))
    
    print(f"\nTop 10 Nodes with Largest Clustering Coefficient Increase:")
    print(top_clustering_increase.head(10)[['classname', 'clustering_7', 'clustering_8', 'clustering_change']].to_string(index=False))
    
    print(f"\nTop 10 Nodes with Largest PageRank Increase:")
    print(top_pagerank_increase.head(10)[['classname', 'pagerank_7', 'pagerank_8', 'pagerank_change']].to_string(index=False))
    
    return comparison, {
        'top_betweenness_increase': top_betweenness_increase,
        'top_betweenness_decrease': top_betweenness_decrease,
        'top_eigenvector_increase': top_eigenvector_increase,
        'top_eigenvector_decrease': top_eigenvector_decrease,
        'top_katz_increase': top_katz_increase,
        'top_katz_decrease': top_katz_decrease,
        'top_clustering_increase': top_clustering_increase,
        'top_clustering_decrease': top_clustering_decrease,
        'top_pagerank_increase': top_pagerank_increase,
        'top_pagerank_decrease': top_pagerank_decrease,
        'avg_betweenness_change': avg_betweenness_change,
        'avg_eigenvector_change': avg_eigenvector_change,
        'avg_katz_change': avg_katz_change,
        'avg_clustering_change': avg_clustering_change,
        'avg_pagerank_change': avg_pagerank_change
    }

def save_results(results_7, results_8, comparison, drift_summary):
    """Save all results to files"""
    print(f"\n{'='*60}")
    print("Saving results...")
    print(f"{'='*60}")
    
    # Save centrality data for each version
    results_7['centrality_df'].to_csv(os.path.join(RESULTS_DIR, "centrality_jdk17.csv"), index=False)
    results_8['centrality_df'].to_csv(os.path.join(RESULTS_DIR, "centrality_jdk18.csv"), index=False)
    print("✓ Saved: centrality_jdk17.csv")
    print("✓ Saved: centrality_jdk18.csv")
    
    # Save comparison
    comparison.to_csv(os.path.join(RESULTS_DIR, "centrality_comparison.csv"), index=False)
    print("✓ Saved: centrality_comparison.csv")
    
    # Save top nodes
    results_7['top_betweenness'].to_csv(os.path.join(RESULTS_DIR, "top_betweenness_jdk17.csv"), index=False)
    results_7['top_eigenvector'].to_csv(os.path.join(RESULTS_DIR, "top_eigenvector_jdk17.csv"), index=False)
    results_7['top_katz'].to_csv(os.path.join(RESULTS_DIR, "top_katz_jdk17.csv"), index=False)
    results_7['top_clustering'].to_csv(os.path.join(RESULTS_DIR, "top_clustering_jdk17.csv"), index=False)
    results_7['top_pagerank'].to_csv(os.path.join(RESULTS_DIR, "top_pagerank_jdk17.csv"), index=False)
    results_8['top_betweenness'].to_csv(os.path.join(RESULTS_DIR, "top_betweenness_jdk18.csv"), index=False)
    results_8['top_eigenvector'].to_csv(os.path.join(RESULTS_DIR, "top_eigenvector_jdk18.csv"), index=False)
    results_8['top_katz'].to_csv(os.path.join(RESULTS_DIR, "top_katz_jdk18.csv"), index=False)
    results_8['top_clustering'].to_csv(os.path.join(RESULTS_DIR, "top_clustering_jdk18.csv"), index=False)
    results_8['top_pagerank'].to_csv(os.path.join(RESULTS_DIR, "top_pagerank_jdk18.csv"), index=False)
    print("✓ Saved: top_betweenness_jdk17.csv, top_eigenvector_jdk17.csv, top_katz_jdk17.csv, top_clustering_jdk17.csv, top_pagerank_jdk17.csv")
    print("✓ Saved: top_betweenness_jdk18.csv, top_eigenvector_jdk18.csv, top_katz_jdk18.csv, top_clustering_jdk18.csv, top_pagerank_jdk18.csv")
    
    # Save drift analysis
    drift_summary['top_betweenness_increase'].to_csv(os.path.join(RESULTS_DIR, "top_betweenness_increase.csv"), index=False)
    drift_summary['top_betweenness_decrease'].to_csv(os.path.join(RESULTS_DIR, "top_betweenness_decrease.csv"), index=False)
    drift_summary['top_eigenvector_increase'].to_csv(os.path.join(RESULTS_DIR, "top_eigenvector_increase.csv"), index=False)
    drift_summary['top_eigenvector_decrease'].to_csv(os.path.join(RESULTS_DIR, "top_eigenvector_decrease.csv"), index=False)
    drift_summary['top_katz_increase'].to_csv(os.path.join(RESULTS_DIR, "top_katz_increase.csv"), index=False)
    drift_summary['top_katz_decrease'].to_csv(os.path.join(RESULTS_DIR, "top_katz_decrease.csv"), index=False)
    drift_summary['top_clustering_increase'].to_csv(os.path.join(RESULTS_DIR, "top_clustering_increase.csv"), index=False)
    drift_summary['top_clustering_decrease'].to_csv(os.path.join(RESULTS_DIR, "top_clustering_decrease.csv"), index=False)
    drift_summary['top_pagerank_increase'].to_csv(os.path.join(RESULTS_DIR, "top_pagerank_increase.csv"), index=False)
    drift_summary['top_pagerank_decrease'].to_csv(os.path.join(RESULTS_DIR, "top_pagerank_decrease.csv"), index=False)
    print("✓ Saved: top_betweenness_increase.csv, top_betweenness_decrease.csv")
    print("✓ Saved: top_eigenvector_increase.csv, top_eigenvector_decrease.csv")
    print("✓ Saved: top_katz_increase.csv, top_katz_decrease.csv")
    print("✓ Saved: top_clustering_increase.csv, top_clustering_decrease.csv")
    print("✓ Saved: top_pagerank_increase.csv, top_pagerank_decrease.csv")
    
    # Create summary report
    with open(os.path.join(RESULTS_DIR, "summary_report.txt"), "w") as f:
        f.write("CENTRALITY DRIFT ANALYSIS\n")
        f.write("="*60 + "\n\n")
        
        f.write("JDK 1.7 Statistics:\n")
        f.write(f"  Average Betweenness: {results_7['avg_betweenness']:.6f}\n")
        f.write(f"  Average Eigenvector: {results_7['avg_eigenvector']:.6f}\n")
        f.write(f"  Average Katz Status Index: {results_7['avg_katz']:.6f}\n")
        f.write(f"  Average Clustering Coefficient: {results_7['avg_clustering']:.6f}\n")
        f.write(f"  Average PageRank: {results_7['avg_pagerank']:.6f}\n")
        f.write(f"  Max Betweenness: {results_7['max_betweenness']:.6f}\n")
        f.write(f"  Max Eigenvector: {results_7['max_eigenvector']:.6f}\n")
        f.write(f"  Max Katz Status Index: {results_7['max_katz']:.6f}\n")
        f.write(f"  Max Clustering Coefficient: {results_7['max_clustering']:.6f}\n")
        f.write(f"  Max PageRank: {results_7['max_pagerank']:.6f}\n\n")
        
        f.write("JDK 1.8 Statistics:\n")
        f.write(f"  Average Betweenness: {results_8['avg_betweenness']:.6f}\n")
        f.write(f"  Average Eigenvector: {results_8['avg_eigenvector']:.6f}\n")
        f.write(f"  Average Katz Status Index: {results_8['avg_katz']:.6f}\n")
        f.write(f"  Average Clustering Coefficient: {results_8['avg_clustering']:.6f}\n")
        f.write(f"  Average PageRank: {results_8['avg_pagerank']:.6f}\n")
        f.write(f"  Max Betweenness: {results_8['max_betweenness']:.6f}\n")
        f.write(f"  Max Eigenvector: {results_8['max_eigenvector']:.6f}\n")
        f.write(f"  Max Katz Status Index: {results_8['max_katz']:.6f}\n")
        f.write(f"  Max Clustering Coefficient: {results_8['max_clustering']:.6f}\n")
        f.write(f"  Max PageRank: {results_8['max_pagerank']:.6f}\n\n")
        
        f.write("Centrality Drift (JDK 1.7 → JDK 1.8):\n")
        f.write(f"  Average Betweenness Change: {drift_summary['avg_betweenness_change']:+.6f}\n")
        f.write(f"  Average Eigenvector Change: {drift_summary['avg_eigenvector_change']:+.6f}\n")
        f.write(f"  Average Katz Status Index Change: {drift_summary['avg_katz_change']:+.6f}\n")
        f.write(f"  Average Clustering Coefficient Change: {drift_summary['avg_clustering_change']:+.6f}\n")
        f.write(f"  Average PageRank Change: {drift_summary['avg_pagerank_change']:+.6f}\n\n")
        
        f.write("Top 10 Nodes with Largest Betweenness Increase:\n")
        f.write(drift_summary['top_betweenness_increase'].head(10)[['classname', 'betweenness_change']].to_string(index=False))
        f.write("\n\n")
        
        f.write("Top 10 Nodes with Largest Eigenvector Increase:\n")
        f.write(drift_summary['top_eigenvector_increase'].head(10)[['classname', 'eigenvector_change']].to_string(index=False))
        f.write("\n\n")
        
        f.write("Top 10 Nodes with Largest Katz Status Index Increase:\n")
        f.write(drift_summary['top_katz_increase'].head(10)[['classname', 'katz_change']].to_string(index=False))
        f.write("\n\n")
        
        f.write("Top 10 Nodes with Largest Clustering Coefficient Increase:\n")
        f.write(drift_summary['top_clustering_increase'].head(10)[['classname', 'clustering_change']].to_string(index=False))
        f.write("\n\n")
        
        f.write("Top 10 Nodes with Largest PageRank Increase:\n")
        f.write(drift_summary['top_pagerank_increase'].head(10)[['classname', 'pagerank_change']].to_string(index=False))
        f.write("\n")
    
    print("✓ Saved: summary_report.txt")
    print("\nAll results saved successfully!")

def main():
    """Main analysis function"""
    print("CENTRALITY DRIFT ANALYSIS")
    print("="*60)
    
    # Analyze both versions
    results_7 = analyze_version(7)
    results_8 = analyze_version(8)
    
    # Compare versions
    comparison, drift_summary = compare_versions(results_7, results_8)
    
    # Save results
    save_results(results_7, results_8, comparison, drift_summary)
    
    print(f"\n{'='*60}")
    print("Analysis complete!")
    print(f"{'='*60}")

if __name__ == "__main__":
    main()

