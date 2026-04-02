import networkx as nx
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from itertools import combinations
from collections import defaultdict
import os

OUT = "/home/claude/output"
os.makedirs(OUT, exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# PART 1A — CREATE 15-NODE NON-PLANAR GRAPH
# ══════════════════════════════════════════════════════════════════
# We build 3 tightly-knit communities + bridge edges.
# The K5 sub-cliques make it non-planar (Kuratowski's theorem).

def create_15_node_graph():
    G = nx.Graph()
    c1 = list(range(0, 5))   # Community 1
    c2 = list(range(5, 10))  # Community 2
    c3 = list(range(10, 15)) # Community 3

    # Dense (complete) within each community — each is K5, which is non-planar
    for community in [c1, c2, c3]:
        for u, v in combinations(community, 2):
            G.add_edge(u, v)

    # Bridge edges between communities
    G.add_edge(4, 5)   # C1 <-> C2
    G.add_edge(9, 10)  # C2 <-> C3
    G.add_edge(2, 11)  # C1 <-> C3 (makes it truly non-planar at graph level)

    return G, [c1, c2, c3]

G15, true_communities = create_15_node_graph()
print(f"15-node graph: {G15.number_of_nodes()} nodes, {G15.number_of_edges()} edges")

# ══════════════════════════════════════════════════════════════════
# SNN SIMILARITY MATRIX
# ══════════════════════════════════════════════════════════════════

def compute_snn_matrix(G, k=None):
    """
    SNN(i,j) = number of shared neighbors between node i and node j.
    k: if provided, restrict each node to its top-k neighbors (sparsification).
    For small graphs (15-node) we use k=None (no sparsification).
    """
    nodes = sorted(list(G.nodes()))
    n = len(nodes)
    node_to_idx = {node: i for i, node in enumerate(nodes)}

    # Build neighbor sets
    neighbors = {}
    for node in nodes:
        nbrs = set(G.neighbors(node))
        if k is not None:
            nbrs = set(sorted(nbrs)[:k])
        neighbors[node] = nbrs

    # Compute SNN matrix
    snn = np.zeros((n, n), dtype=float)
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i != j:
                snn[i][j] = float(len(neighbors[u] & neighbors[v]))

    return snn, nodes

# ══════════════════════════════════════════════════════════════════
# SNN-DBSCAN CLUSTERING
# ══════════════════════════════════════════════════════════════════

def snn_dbscan(G, eps, min_pts, k=None):
    """
    DBSCAN using SNN similarity instead of Euclidean distance.
    Two nodes are 'close' if SNN(i,j) >= eps.
    min_pts: minimum SNN-neighbors to qualify as a core node.
    Returns: labels list, snn_matrix, nodes list
    """
    snn_matrix, nodes = compute_snn_matrix(G, k)
    n = len(nodes)

    # SNN neighbor lists (indices)
    snn_neighbors = defaultdict(set)
    for i in range(n):
        for j in range(n):
            if i != j and snn_matrix[i][j] >= eps:
                snn_neighbors[i].add(j)

    labels = [-1] * n
    visited = [False] * n
    cluster_id = 0

    def expand_cluster(seed_idx, cid):
        queue = [seed_idx]
        labels[seed_idx] = cid
        while queue:
            cur = queue.pop(0)
            if visited[cur]:
                continue
            visited[cur] = True
            nbrs = snn_neighbors[cur]
            if len(nbrs) >= min_pts:          # cur is a core node
                for nbr in nbrs:
                    if labels[nbr] == -1:     # unassigned
                        labels[nbr] = cid
                        queue.append(nbr)

    for i in range(n):
        if not visited[i] and len(snn_neighbors[i]) >= min_pts:
            expand_cluster(i, cluster_id)
            cluster_id += 1

    return labels, snn_matrix, nodes

# ══════════════════════════════════════════════════════════════════
# VISUALISE GRAPH
# ══════════════════════════════════════════════════════════════════

PALETTE = ['#E74C3C','#2E86C1','#27AE60','#F39C12','#8E44AD',
           '#16A085','#D35400','#2C3E50','#C0392B','#1ABC9C']

def visualize_graph(G, labels, nodes, title, filename, layout_seed=42, node_size=600):
    color_map = []
    for node in G.nodes():
        idx = nodes.index(node)
        lbl = labels[idx]
        color_map.append('#555555' if lbl == -1 else PALETTE[lbl % len(PALETTE)])

    fig, ax = plt.subplots(figsize=(11, 8))
    pos = nx.spring_layout(G, seed=layout_seed)
    nx.draw_networkx_edges(G, pos, alpha=0.3, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=color_map, node_size=node_size, ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=8, font_color='white', font_weight='bold', ax=ax)

    # Legend
    unique = sorted(set(labels))
    patches = []
    for lbl in unique:
        col = '#555555' if lbl == -1 else PALETTE[lbl % len(PALETTE)]
        name = 'Outlier' if lbl == -1 else f'Cluster {lbl}'
        count = labels.count(lbl)
        patches.append(mpatches.Patch(color=col, label=f'{name} (n={count})'))
    ax.legend(handles=patches, loc='upper left', fontsize=8)

    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    path = f"{OUT}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path

def plot_snn_heatmap(snn_matrix, nodes, title, filename):
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(snn_matrix, cmap='Blues', aspect='auto')
    plt.colorbar(im, ax=ax, label='Shared Neighbors')
    n = len(nodes)
    if n <= 20:
        ax.set_xticks(range(n)); ax.set_xticklabels(nodes, fontsize=7)
        ax.set_yticks(range(n)); ax.set_yticklabels(nodes, fontsize=7)
    ax.set_title(title, fontsize=11, fontweight='bold')
    plt.tight_layout()
    path = f"{OUT}/{filename}"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {path}")
    return path

# ══════════════════════════════════════════════════════════════════
# PART 2 — 15-NODE GRAPH, TWO SETTINGS
# ══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("PART 2 — 15-NODE GRAPH: SNN Clustering (NO sparsification)")
print("="*65)

settings_15 = [
    dict(eps=2, min_pts=2, label="Setting1_eps2_min2"),
    dict(eps=3, min_pts=3, label="Setting2_eps3_min3"),
]

snn_matrix_15, nodes_15 = compute_snn_matrix(G15, k=None)

print("\nSNN Similarity Matrix (15-node, no sparsification):")
print("Rows/cols = nodes 0-14")
print(snn_matrix_15.astype(int))

plot_snn_heatmap(snn_matrix_15, nodes_15,
                 "SNN Similarity Matrix — 15-Node Graph (no sparsification)",
                 "15node_snn_heatmap.png")

for s in settings_15:
    print(f"\n--- {s['label']} ---")
    labels, snn_m, nodes = snn_dbscan(G15, eps=s['eps'], min_pts=s['min_pts'], k=None)

    cluster_dict = defaultdict(list)
    for i, node in enumerate(nodes):
        cluster_dict[labels[i]].append(node)

    for cid in sorted(cluster_dict):
        tag = "OUTLIER" if cid == -1 else f"Cluster {cid}"
        print(f"  {tag}: nodes {sorted(cluster_dict[cid])}")

    n_clusters = len([c for c in cluster_dict if c >= 0])
    n_outliers = len(cluster_dict.get(-1, []))
    print(f"  -> {n_clusters} cluster(s), {n_outliers} outlier(s)")

    title = f"15-Node Graph — SNN eps={s['eps']}, min_pts={s['min_pts']}"
    visualize_graph(G15, labels, nodes, title,
                    f"15node_{s['label']}.png", node_size=900)

# ══════════════════════════════════════════════════════════════════
# PART 1B + 3 — REAL-WORLD GRAPH: email-Eu-core
# ══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("PART 3 — REAL-WORLD GRAPH: email-Eu-core")
print("="*65)

G_real = nx.read_edgelist("/home/claude/email-eu-core.txt",
                          nodetype=int, create_using=nx.Graph())
G_real.remove_edges_from(nx.selfloop_edges(G_real))

# Load department labels
dept_labels = {}
with open("/home/claude/email-eu-labels.txt") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) == 2:
            dept_labels[int(parts[0])] = int(parts[1])

print(f"Nodes: {G_real.number_of_nodes()}")
print(f"Edges: {G_real.number_of_edges()}")
print(f"Departments (ground truth): {len(set(dept_labels.values()))}")
print(f"Average degree: {2*G_real.number_of_edges()/G_real.number_of_nodes():.1f}")

# For large graph: use sparsification k=10 to keep computation feasible
# SNN matrix would be 1005×1005 = ~1M entries — manageable with numpy
print("\nComputing SNN matrix (k=10 sparsification for 1005-node graph)...")
snn_real, nodes_real = compute_snn_matrix(G_real, k=10)
print(f"SNN matrix shape: {snn_real.shape}")
print(f"Max SNN score: {snn_real.max():.0f}")
print(f"Mean nonzero SNN: {snn_real[snn_real>0].mean():.2f}")

settings_real = [
    dict(eps=3, min_pts=3, label="Setting1_eps3_min3"),
    dict(eps=5, min_pts=4, label="Setting2_eps5_min4"),
]

all_real_results = {}

for s in settings_real:
    print(f"\n--- Real Graph {s['label']} ---")
    labels_r, _, nodes_r = snn_dbscan(G_real, eps=s['eps'], min_pts=s['min_pts'], k=10)

    cluster_dict_r = defaultdict(list)
    for i, node in enumerate(nodes_r):
        cluster_dict_r[labels_r[i]].append(node)

    n_clusters = len([c for c in cluster_dict_r if c >= 0])
    n_outliers = len(cluster_dict_r.get(-1, []))
    sizes = sorted([len(v) for k,v in cluster_dict_r.items() if k >= 0], reverse=True)

    print(f"  Clusters found: {n_clusters}")
    print(f"  Outliers: {n_outliers}")
    print(f"  Cluster sizes (top 10): {sizes[:10]}")

    all_real_results[s['label']] = {
        'labels': labels_r, 'nodes': nodes_r,
        'cluster_dict': cluster_dict_r,
        'n_clusters': n_clusters, 'n_outliers': n_outliers
    }

    title = f"email-Eu-core — SNN eps={s['eps']}, min_pts={s['min_pts']} (k=10)"
    visualize_graph(G_real, labels_r, nodes_r, title,
                    f"real_{s['label']}.png", layout_seed=7, node_size=25)

# ══════════════════════════════════════════════════════════════════
# PART 4 — VERIFY ONE CLUSTER
# ══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("PART 4 — CLUSTER VERIFICATION")
print("="*65)

# Use Setting 1 results
res = all_real_results["Setting1_eps3_min3"]
cluster_dict_r = res['cluster_dict']
labels_r = res['labels']
nodes_r = res['nodes']

# Pick the largest cluster for verification
valid = {cid: members for cid, members in cluster_dict_r.items() if cid >= 0}
target_cid = max(valid, key=lambda c: len(valid[c]))
cluster_members = valid[target_cid]

print(f"\nVerifying Cluster {target_cid} (largest, n={len(cluster_members)} nodes)")

# 1. Internal density
subG = G_real.subgraph(cluster_members)
internal_edges = subG.number_of_edges()
possible_edges = len(cluster_members) * (len(cluster_members) - 1) // 2
density_val = nx.density(subG) if possible_edges > 0 else 0
print(f"  Internal edges:       {internal_edges}")
print(f"  Possible edges:       {possible_edges}")
print(f"  Internal density:     {density_val:.4f}")

# 2. External edges
external_edges = sum(
    1 for u in cluster_members
    for v in G_real.neighbors(u)
    if v not in set(cluster_members)
)
print(f"  External edges:       {external_edges}")
ratio = internal_edges / external_edges if external_edges > 0 else float('inf')
print(f"  Internal/External ratio: {ratio:.3f}  (>1 = more inside than outside = good cluster!)")

# 3. Department homogeneity (ground truth check)
dept_counts = defaultdict(int)
for node in cluster_members:
    dept = dept_labels.get(node, -1)
    dept_counts[dept] += 1

top_dept = max(dept_counts, key=dept_counts.get)
top_count = dept_counts[top_dept]
homogeneity = top_count / len(cluster_members)
print(f"\n  Department distribution (top 5):")
for dept, cnt in sorted(dept_counts.items(), key=lambda x: -x[1])[:5]:
    print(f"    Dept {dept:3d}: {cnt} nodes ({100*cnt/len(cluster_members):.1f}%)")
print(f"  Dominant dept {top_dept}: {top_count}/{len(cluster_members)} nodes = {homogeneity:.1%} homogeneity")
if homogeneity >= 0.6:
    print(f"  ✅ High homogeneity — cluster aligns well with real org. structure!")
else:
    print(f"  ⚠️  Mixed departments — cluster may span org. boundaries")

# 4. Avg degree inside vs outside
avg_internal_deg = np.mean([subG.degree(n) for n in cluster_members]) if cluster_members else 0
avg_total_deg = np.mean([G_real.degree(n) for n in cluster_members]) if cluster_members else 0
print(f"\n  Avg degree within cluster: {avg_internal_deg:.2f}")
print(f"  Avg total degree:          {avg_total_deg:.2f}")
print(f"  Fraction of edges inside:  {avg_internal_deg/avg_total_deg:.1%}" if avg_total_deg > 0 else "")

# 5. Visualise the verified cluster in context
fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Left: full graph, highlight the cluster
color_map_full = []
for node in G_real.nodes():
    if node in set(cluster_members):
        color_map_full.append('#E74C3C')
    else:
        color_map_full.append('#AAAAAA')
pos_full = nx.spring_layout(G_real, seed=7)
nx.draw_networkx_edges(G_real, pos_full, alpha=0.05, ax=axes[0])
nx.draw_networkx_nodes(G_real, pos_full, node_color=color_map_full,
                       node_size=15, ax=axes[0])
axes[0].set_title(f"Full Graph — Cluster {target_cid} highlighted (red)", fontweight='bold')
axes[0].axis('off')

# Right: subgraph only, coloured by department
dept_palette = PALETTE
dept_list = sorted(dept_counts.keys())
dept_color_map = {d: dept_palette[i % len(dept_palette)] for i, d in enumerate(dept_list)}
sub_colors = [dept_color_map[dept_labels.get(n, -1)] for n in subG.nodes()]
pos_sub = nx.spring_layout(subG, seed=42)
nx.draw_networkx_edges(subG, pos_sub, alpha=0.4, ax=axes[1])
nx.draw_networkx_nodes(subG, pos_sub, node_color=sub_colors, node_size=120, ax=axes[1])
nx.draw_networkx_labels(subG, pos_sub, font_size=6, ax=axes[1])
patches = [mpatches.Patch(color=dept_color_map[d], label=f'Dept {d} (n={dept_counts[d]})')
           for d in sorted(dept_counts, key=lambda x: -dept_counts[x])[:6]]
axes[1].legend(handles=patches, fontsize=7, loc='upper left')
axes[1].set_title(f"Cluster {target_cid} — coloured by department (ground truth)", fontweight='bold')
axes[1].axis('off')

plt.suptitle(f"Cluster Verification — Cluster {target_cid}  |  density={density_val:.3f}  |  homogeneity={homogeneity:.1%}",
             fontsize=11, fontweight='bold')
plt.tight_layout()
verify_path = f"{OUT}/cluster_verification.png"
plt.savefig(verify_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n  Saved verification plot: {verify_path}")

# ══════════════════════════════════════════════════════════════════
# PART 5 — PRINT CHALLENGES SUMMARY
# ══════════════════════════════════════════════════════════════════

print("\n" + "="*65)
print("PART 5 — CHALLENGES OF SNN ON LARGE GRAPHS")
print("="*65)
challenges = [
    "1. QUADRATIC MEMORY: SNN matrix is O(n²). For 1005 nodes = ~1M entries. For 100k nodes = 10 billion entries — infeasible.",
    "2. QUADRATIC TIME: Computing all pairwise shared neighbors is O(n²·k). Sparsification (k-NN) helps but introduces approximation error.",
    "3. PARAMETER SENSITIVITY: eps and min_pts must be tuned carefully. Wrong values produce one giant cluster or all outliers.",
    "4. UNEVEN DENSITY: Real graphs have hubs (very high degree) and periphery (low degree). A single eps/min_pts won't suit all regions.",
    "5. SPARSIFICATION TRADE-OFF: Limiting k-nearest neighbors speeds things up but may cut real edges, breaking valid clusters.",
    "6. NO GROUND TRUTH: We used dept labels as proxy, but SNN clusters can be meaningful in other ways (e.g. communication patterns).",
    "7. SCALABILITY: For 500k+ node graphs (e.g. Twitter), SNN in this form is completely infeasible without approximate kNN indices (LSH, FAISS).",
]
for c in challenges:
    print(f"  {c}")

print("\n✅ All outputs saved to:", OUT)
print("Files:", os.listdir(OUT))
