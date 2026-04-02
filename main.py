import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from itertools import combinations
from collections import defaultdict

# ══════════════════════════════════════════════
# PART 1A: CREATE 15-NODE GRAPH
# ══════════════════════════════════════════════

def create_15_node_graph():
    G = nx.Graph()
    
    # Community 1: nodes 0-4 (tightly connected)
    c1 = list(range(0, 5))
    # Community 2: nodes 5-9
    c2 = list(range(5, 10))
    # Community 3: nodes 10-14
    c3 = list(range(10, 15))
    
    # Dense edges within communities
    for community in [c1, c2, c3]:
        for u, v in combinations(community, 2):
            G.add_edge(u, v)
    
    # Bridge edges between communities (makes it non-planar)
    G.add_edge(4, 5)   # bridge C1-C2
    G.add_edge(9, 10)  # bridge C2-C3
    G.add_edge(2, 11)  # extra bridge C1-C3 (makes it interesting)
    
    return G

G15 = create_15_node_graph()

# ══════════════════════════════════════════════
# SNN SIMILARITY MATRIX
# ══════════════════════════════════════════════

def compute_snn_matrix(G, k=None):
    """
    Compute SNN similarity matrix.
    SNN(i,j) = number of shared neighbors between node i and node j.
    k: if set, only use top-k neighbors per node (sparsification)
    """
    nodes = list(G.nodes())
    n = len(nodes)
    node_idx = {node: i for i, node in enumerate(nodes)}
    
    # Get neighbors for each node
    neighbors = {}
    for node in nodes:
        nbrs = set(G.neighbors(node))
        if k is not None:
            # Keep only k nearest (by degree, as proxy — or just first k)
            nbrs = set(list(nbrs)[:k])
        neighbors[node] = nbrs
    
    # Build SNN matrix
    snn = np.zeros((n, n))
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i != j:
                shared = len(neighbors[u] & neighbors[v])
                snn[i][j] = shared
    
    return snn, nodes

# ══════════════════════════════════════════════
# SNN-BASED DBSCAN CLUSTERING
# ══════════════════════════════════════════════

def snn_dbscan(G, eps, min_pts, k=None):
    """
    Run DBSCAN using SNN similarity instead of raw distance.
    eps: minimum SNN score to be considered 'neighbors'
    min_pts: minimum neighbors to be a core point
    """
    snn_matrix, nodes = compute_snn_matrix(G, k)
    n = len(nodes)
    
    # Build adjacency based on SNN threshold
    # Two nodes are "close" if SNN score >= eps
    snn_neighbors = defaultdict(set)
    for i in range(n):
        for j in range(n):
            if i != j and snn_matrix[i][j] >= eps:
                snn_neighbors[i].add(j)
    
    # DBSCAN
    labels = [-1] * n  # -1 = outlier
    cluster_id = 0
    visited = set()
    
    def expand_cluster(seed, cid):
        queue = [seed]
        labels[seed] = cid
        while queue:
            node = queue.pop(0)
            if node not in visited:
                visited.add(node)
                nbrs = snn_neighbors[node]
                if len(nbrs) >= min_pts:  # core point
                    for nbr in nbrs:
                        if labels[nbr] == -1:
                            labels[nbr] = cid
                            queue.append(nbr)
    
    for i in range(n):
        if i not in visited:
            if len(snn_neighbors[i]) >= min_pts:
                expand_cluster(i, cluster_id)
                cluster_id += 1
    
    return labels, snn_matrix, nodes

# ══════════════════════════════════════════════
# VISUALIZE GRAPH WITH CLUSTER COLORS
# ══════════════════════════════════════════════

def visualize_graph(G, labels, nodes, title="SNN Clustering"):
    colors = ['red','blue','green','orange','purple','brown','pink','gray']
    color_map = []
    for node in G.nodes():
        idx = nodes.index(node)
        lbl = labels[idx]
        if lbl == -1:
            color_map.append('black')
        else:
            color_map.append(colors[lbl % len(colors)])
    
    pos = nx.spring_layout(G, seed=42)
    plt.figure(figsize=(10, 7))
    nx.draw(G, pos, node_color=color_map, with_labels=True, 
            node_size=800, font_color='white', font_weight='bold')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ','_')}.png", dpi=150)
    plt.show()
    print(f"Saved: {title}")

# ══════════════════════════════════════════════
# RUN ON 15-NODE GRAPH — 2 PARAMETER SETTINGS
# ══════════════════════════════════════════════

print("=" * 60)
print("15-NODE GRAPH — SETTING 1: eps=2, min_pts=2")
print("=" * 60)
labels1, snn1, nodes1 = snn_dbscan(G15, eps=2, min_pts=2)
for i, node in enumerate(nodes1):
    print(f"  Node {node}: cluster {labels1[i] if labels1[i] >= 0 else 'OUTLIER'}")

visualize_graph(G15, labels1, nodes1, "15-Node SNN eps=2 min_pts=2")

print("\n" + "=" * 60)
print("15-NODE GRAPH — SETTING 2: eps=3, min_pts=3")
print("=" * 60)
labels2, snn2, nodes2 = snn_dbscan(G15, eps=3, min_pts=3)
for i, node in enumerate(nodes2):
    print(f"  Node {node}: cluster {labels2[i] if labels2[i] >= 0 else 'OUTLIER'}")

visualize_graph(G15, labels2, nodes2, "15-Node SNN eps=3 min_pts=3")

print("\nSNN Similarity Matrix (Setting 1):")
print(np.array2string(snn1, precision=0, suppress_small=True))

# ══════════════════════════════════════════════
# PART 1B: LOAD REAL-WORLD GRAPH
# ══════════════════════════════════════════════

print("\n" + "=" * 60)
print("REAL-WORLD GRAPH: Karate Club (34 nodes)")
print("(Replace with larger graph from SNAP for 500+ nodes)")
print("=" * 60)

G_real = nx.karate_club_graph()
print(f"Nodes: {G_real.number_of_nodes()}")
print(f"Edges: {G_real.number_of_edges()}")

# ══════════════════════════════════════════════
# PART 3: RUN ON REAL GRAPH — 2 SETTINGS
# ══════════════════════════════════════════════

print("\nReal Graph — Setting 1: eps=2, min_pts=2")
r_labels1, r_snn1, r_nodes1 = snn_dbscan(G_real, eps=2, min_pts=2)
clusters1 = defaultdict(list)
for i, node in enumerate(r_nodes1):
    clusters1[r_labels1[i]].append(node)
for cid, members in sorted(clusters1.items()):
    label = "OUTLIER" if cid == -1 else f"Cluster {cid}"
    print(f"  {label}: {members}")

visualize_graph(G_real, r_labels1, r_nodes1, "Real Graph SNN eps=2 min_pts=2")

print("\nReal Graph — Setting 2: eps=4, min_pts=3")
r_labels2, r_snn2, r_nodes2 = snn_dbscan(G_real, eps=4, min_pts=3)
clusters2 = defaultdict(list)
for i, node in enumerate(r_nodes2):
    clusters2[r_labels2[i]].append(node)
for cid, members in sorted(clusters2.items()):
    label = "OUTLIER" if cid == -1 else f"Cluster {cid}"
    print(f"  {label}: {members}")

visualize_graph(G_real, r_labels2, r_nodes2, "Real Graph SNN eps=4 min_pts=3")

# ══════════════════════════════════════════════
# PART 4: VERIFY ONE CLUSTER
# ══════════════════════════════════════════════

# Pick cluster 0 from setting 1
cluster_to_verify = clusters1.get(0, [])
print("\n" + "=" * 60)
print(f"VERIFYING CLUSTER 0: {cluster_to_verify}")
print("=" * 60)

subgraph = G_real.subgraph(cluster_to_verify)
print(f"Internal edges: {subgraph.number_of_edges()}")
print(f"Possible internal edges: {len(cluster_to_verify)*(len(cluster_to_verify)-1)//2}")
density = nx.density(subgraph)
print(f"Internal density: {density:.3f}")

# Count external edges
external = sum(1 for u in cluster_to_verify 
               for v in G_real.neighbors(u) 
               if v not in cluster_to_verify)
print(f"External edges (to other clusters): {external}")
print(f"Ratio internal/external: {subgraph.number_of_edges()}/{external}")