import os
import json
import random
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt


# ============================================================
# CONFIG (GitHub / Cross-platform friendly)
# ============================================================


# Base directory (project root)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Data & output folders (relative paths)
DATA_DIR = os.path.join(BASE_DIR, "..", "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "..", "output", "analysis_output")

# File names
EDGES_FILE = "lastfm_asia_edges.csv"
TARGET_FILE = "lastfm_asia_target.csv"
FEATURES_FILE = "lastfm_asia_features.json"

# Reproducibility
RANDOM_SEED = 42
MODEL_RUNS = 5

# Graph parameters
BETWEENNESS_K = 200        # Approximate betweenness sample size
HOMOPHILY_SAMPLE_SIZE = 5000

# Set seeds
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================
def ensure_output_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int = 1000, alpha: float = 0.05) -> Tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    boot_means = []
    for _ in range(n_boot):
        sample = np.random.choice(values, size=len(values), replace=True)
        boot_means.append(sample.mean())
    lower = np.percentile(boot_means, 100 * (alpha / 2))
    upper = np.percentile(boot_means, 100 * (1 - alpha / 2))
    return float(lower), float(upper)


def jaccard_similarity(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    union = a | b
    if len(union) == 0:
        return 0.0
    return len(a & b) / len(union)


def sample_non_edges(G: nx.Graph, sample_size: int, seed: int = 42) -> List[Tuple[int, int]]:
    rng = random.Random(seed)
    nodes = list(G.nodes())
    sampled = set()
    attempts = 0
    max_attempts = sample_size * 50

    while len(sampled) < sample_size and attempts < max_attempts:
        u, v = rng.sample(nodes, 2)
        if u == v:
            attempts += 1
            continue
        pair = (u, v) if u < v else (v, u)
        if G.has_edge(*pair) or pair in sampled:
            attempts += 1
            continue
        sampled.add(pair)
        attempts += 1

    return list(sampled)


def nearest_even(x: float) -> int:
    k = int(round(x))
    if k < 2:
        k = 2
    if k % 2 == 1:
        k += 1
    return k


def largest_even_leq(x: float) -> int:
    k = int(np.floor(x))
    if k < 2:
        return 2
    if k % 2 == 1:
        k -= 1
    return max(2, k)


def ba_edge_count(n: int, m_ba: int) -> int:
    # BA starts with a complete graph on m_ba nodes, then each new node adds m_ba edges
    return (m_ba * (m_ba - 1)) // 2 + m_ba * (n - m_ba)


def choose_ba_m_for_target(n: int, target_edges: int) -> int:
    m_ba = 1
    while ba_edge_count(n, m_ba + 1) <= target_edges:
        m_ba += 1
    return m_ba


def add_preferential_edges_until_target(G: nx.Graph, target_edges: int, seed: int = 42) -> nx.Graph:
    rng = random.Random(seed)
    H = G.copy()
    nodes = list(H.nodes())

    # degree-proportional sampling list
    stub_list = []
    for node, deg in H.degree():
        repeat = max(1, deg)
        stub_list.extend([node] * repeat)

    attempts = 0
    max_attempts = max(100000, 50 * (target_edges - H.number_of_edges() + 1))

    while H.number_of_edges() < target_edges and attempts < max_attempts:
        u = rng.choice(stub_list) if stub_list else rng.choice(nodes)
        v = rng.choice(stub_list) if stub_list else rng.choice(nodes)

        if u == v or H.has_edge(u, v):
            attempts += 1
            continue

        H.add_edge(u, v)
        stub_list.append(u)
        stub_list.append(v)
        attempts = 0

    if H.number_of_edges() != target_edges:
        # final fallback: add uniformly random non-edges until exact match
        sampled_non_edges = sample_non_edges(
            H,
            sample_size=target_edges - H.number_of_edges(),
            seed=seed + 999
        )
        H.add_edges_from(sampled_non_edges)

    return H


def add_ring_lattice_edges_until_target(
    G: nx.Graph,
    target_edges: int,
    base_k: int,
    seed: int = 42
) -> nx.Graph:
    rng = random.Random(seed)
    H = G.copy()
    nodes = sorted(H.nodes())
    n = len(nodes)

    if H.number_of_edges() >= target_edges:
        return H

    start_offset = (base_k // 2) + 1

    # Add extra local ring-lattice edges first to preserve WS-like locality/clustering
    for offset in range(start_offset, (n // 2) + 1):
        if H.number_of_edges() >= target_edges:
            break

        candidates = []
        for i, u in enumerate(nodes):
            v = nodes[(i + offset) % n]
            edge = (u, v) if u < v else (v, u)
            if not H.has_edge(*edge):
                candidates.append(edge)

        rng.shuffle(candidates)
        needed = target_edges - H.number_of_edges()
        if needed <= 0:
            break

        H.add_edges_from(candidates[:needed])

    # Final fallback: add uniformly random non-edges if still short
    if H.number_of_edges() < target_edges:
        sampled_non_edges = sample_non_edges(
            H,
            sample_size=target_edges - H.number_of_edges(),
            seed=seed + 1234
        )
        H.add_edges_from(sampled_non_edges)

    return H


# ============================================================
# DATA LOADING
# ============================================================
def load_lastfm_data(data_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, List[int]]]:
    edges_path = os.path.join(data_dir, EDGES_FILE)
    target_path = os.path.join(data_dir, TARGET_FILE)
    features_path = os.path.join(data_dir, FEATURES_FILE)

    edges_df = pd.read_csv(edges_path)
    target_df = pd.read_csv(target_path)

    with open(features_path, "r", encoding="utf-8") as f:
        features = json.load(f)

    return edges_df, target_df, features


def build_graph(edges_df: pd.DataFrame, target_df: pd.DataFrame, features: Dict[str, List[int]]) -> nx.Graph:
    G = nx.Graph()
    G.add_nodes_from(target_df["id"].astype(int).tolist())

    edge_list = list(
        zip(
            edges_df["node_1"].astype(int).tolist(),
            edges_df["node_2"].astype(int).tolist()
        )
    )
    G.add_edges_from(edge_list)

    target_attr = target_df.set_index("id")["target"].to_dict()
    nx.set_node_attributes(G, target_attr, "target")

    feature_count_attr = {int(node): len(items) for node, items in features.items()}
    nx.set_node_attributes(G, feature_count_attr, "feature_count")

    return G


# ============================================================
# CORE NETWORK ANALYSIS
# ============================================================
def get_largest_component(G: nx.Graph) -> nx.Graph:
    largest_nodes = max(nx.connected_components(G), key=len)
    return G.subgraph(largest_nodes).copy()


def compute_graph_stats(G: nx.Graph, graph_name: str) -> Dict[str, float]:
    n = G.number_of_nodes()
    m = G.number_of_edges()
    density = nx.density(G)
    transitivity = nx.transitivity(G)
    avg_clustering = nx.average_clustering(G)
    num_components = nx.number_connected_components(G)

    giant = get_largest_component(G)
    giant_n = giant.number_of_nodes()
    giant_m = giant.number_of_edges()
    giant_ratio = giant_n / n if n else np.nan

    if giant_n > 1:
        avg_shortest_path = nx.average_shortest_path_length(giant)
        try:
            approx_diameter = nx.approximation.diameter(giant)
        except Exception:
            approx_diameter = np.nan
    else:
        avg_shortest_path = np.nan
        approx_diameter = np.nan

    degrees = np.array([d for _, d in G.degree()])
    avg_degree = float(degrees.mean()) if len(degrees) else np.nan
    max_degree = float(degrees.max()) if len(degrees) else np.nan

    return {
        "graph": graph_name,
        "nodes": n,
        "edges": m,
        "avg_degree": avg_degree,
        "max_degree": max_degree,
        "density": density,
        "transitivity": transitivity,
        "avg_clustering": avg_clustering,
        "connected_components": num_components,
        "giant_component_nodes": giant_n,
        "giant_component_edges": giant_m,
        "giant_component_ratio": giant_ratio,
        "avg_shortest_path_giant": avg_shortest_path,
        "approx_diameter_giant": approx_diameter,
    }


def centrality_analysis(G: nx.Graph, k_betweenness: int = 200) -> pd.DataFrame:
    giant = get_largest_component(G)

    degree_dict = dict(G.degree())
    pagerank_dict = nx.pagerank(G, alpha=0.85)

    k = min(k_betweenness, giant.number_of_nodes())
    betweenness_dict = nx.betweenness_centrality(giant, k=k, seed=RANDOM_SEED)
    closeness_dict = nx.closeness_centrality(giant)

    try:
        eigenvector_dict = nx.eigenvector_centrality(giant, max_iter=1000)
    except nx.PowerIterationFailedConvergence:
        eigenvector_dict = nx.eigenvector_centrality_numpy(giant)

    rows = []
    for node in G.nodes():
        rows.append({
            "node": node,
            "target": G.nodes[node].get("target"),
            "feature_count": G.nodes[node].get("feature_count"),
            "degree": degree_dict.get(node, np.nan),
            "pagerank": pagerank_dict.get(node, np.nan),
            "betweenness_giant_approx": betweenness_dict.get(node, np.nan),
            "closeness_giant": closeness_dict.get(node, np.nan),
            "eigenvector_giant": eigenvector_dict.get(node, np.nan),
        })

    centrality_df = pd.DataFrame(rows).sort_values("degree", ascending=False)
    return centrality_df


def degree_distribution_df(G: nx.Graph) -> pd.DataFrame:
    degrees = [d for _, d in G.degree()]
    degree_counts = pd.Series(degrees).value_counts().sort_index()
    return pd.DataFrame({
        "degree": degree_counts.index,
        "frequency": degree_counts.values
    })


def connected_components_df(G: nx.Graph) -> pd.DataFrame:
    component_sizes = sorted([len(c) for c in nx.connected_components(G)], reverse=True)
    return pd.DataFrame({
        "component_rank": range(1, len(component_sizes) + 1),
        "component_size": component_sizes
    })


# ============================================================
# RANDOM GRAPH COMPARISON: ER, BA, WS
# ============================================================
def generate_er_graph(n: int, m: int, seed: int) -> nx.Graph:
    return nx.gnm_random_graph(n=n, m=m, seed=seed)


def generate_ba_graph(n: int, real_edges: int, seed: int) -> nx.Graph:
    base_m = choose_ba_m_for_target(n, real_edges)
    G_ba = nx.barabasi_albert_graph(n=n, m=base_m, seed=seed)
    G_ba = add_preferential_edges_until_target(G_ba, target_edges=real_edges, seed=seed + 1000)
    return G_ba


def generate_ws_graph(n: int, real_edges: int, seed: int, p: float = 0.1) -> nx.Graph:
    avg_degree = (2 * real_edges) / n
    k_ws = largest_even_leq(avg_degree)

    G_ws = nx.connected_watts_strogatz_graph(n=n, k=k_ws, p=p, tries=200, seed=seed)
    G_ws = add_ring_lattice_edges_until_target(G_ws, target_edges=real_edges, base_k=k_ws, seed=seed + 2000)
    return G_ws


def summarize_model_family(model_name: str, generator_fn, n: int, m: int, runs: int = 5) -> Tuple[pd.DataFrame, pd.DataFrame]:
    run_rows = []
    for i in range(runs):
        seed = RANDOM_SEED + i
        G_model = generator_fn(n, m, seed)
        run_rows.append(compute_graph_stats(G_model, f"{model_name}_run_{i+1}"))

    runs_df = pd.DataFrame(run_rows)

    numeric_cols = [c for c in runs_df.columns if c != "graph"]
    summary = runs_df[numeric_cols].agg(["mean", "std"]).T.reset_index()
    summary.columns = ["metric", f"{model_name}_mean", f"{model_name}_std"]
    return runs_df, summary


# ============================================================
# OPEN QUESTION:
# Do follower relationships reflect music-taste homophily?
# ============================================================
def community_detection(G: nx.Graph) -> Tuple[List[set], pd.DataFrame, Dict[int, int], float]:
    giant = get_largest_component(G)
    communities = list(nx.algorithms.community.greedy_modularity_communities(giant))
    modularity = nx.algorithms.community.modularity(giant, communities)

    node_to_community = {}
    community_rows = []
    for idx, comm in enumerate(communities):
        nodes = list(comm)
        labels = [G.nodes[n].get("target") for n in nodes]
        label_counts = pd.Series(labels).value_counts(dropna=False)
        dominant_label = label_counts.index[0]
        dominant_share = label_counts.iloc[0] / len(nodes)

        for node in nodes:
            node_to_community[node] = idx

        community_rows.append({
            "community_id": idx,
            "size": len(nodes),
            "dominant_target_label": dominant_label,
            "dominant_label_share": dominant_share,
        })

    community_df = pd.DataFrame(community_rows).sort_values("size", ascending=False)
    return communities, community_df, node_to_community, modularity


def target_homophily_by_community(community_df: pd.DataFrame) -> float:
    if community_df.empty:
        return np.nan
    weighted_purity = np.average(
        community_df["dominant_label_share"],
        weights=community_df["size"]
    )
    return float(weighted_purity)


def music_taste_homophily(
    G: nx.Graph,
    features: Dict[str, List[int]],
    node_to_community: Dict[int, int],
    sample_size: int = 5000
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    feature_sets = {int(node): set(items) for node, items in features.items()}

    all_edges = list(G.edges())
    if len(all_edges) > sample_size:
        sampled_edges = random.sample(all_edges, sample_size)
    else:
        sampled_edges = all_edges.copy()

    sampled_non_edges = sample_non_edges(G, sample_size=sample_size, seed=RANDOM_SEED)

    edge_rows = []
    for u, v in sampled_edges:
        sim = jaccard_similarity(feature_sets.get(u, set()), feature_sets.get(v, set()))
        same_community = int(node_to_community.get(u, -1) == node_to_community.get(v, -1))
        same_target = int(G.nodes[u].get("target") == G.nodes[v].get("target"))
        edge_rows.append({
            "pair_type": "edge",
            "u": u,
            "v": v,
            "jaccard_similarity": sim,
            "same_community": same_community,
            "same_target": same_target
        })

    non_edge_rows = []
    for u, v in sampled_non_edges:
        sim = jaccard_similarity(feature_sets.get(u, set()), feature_sets.get(v, set()))
        same_community = int(node_to_community.get(u, -1) == node_to_community.get(v, -1))
        same_target = int(G.nodes[u].get("target") == G.nodes[v].get("target"))
        non_edge_rows.append({
            "pair_type": "non_edge",
            "u": u,
            "v": v,
            "jaccard_similarity": sim,
            "same_community": same_community,
            "same_target": same_target
        })

    homophily_df = pd.DataFrame(edge_rows + non_edge_rows)

    summary_rows = []
    for pair_type, subset in homophily_df.groupby("pair_type"):
        values = subset["jaccard_similarity"].to_numpy()
        ci_low, ci_high = bootstrap_mean_ci(values, n_boot=500)
        summary_rows.append({
            "pair_type": pair_type,
            "n_pairs": len(subset),
            "mean_jaccard": float(np.mean(values)),
            "median_jaccard": float(np.median(values)),
            "std_jaccard": float(np.std(values)),
            "ci95_low_mean": ci_low,
            "ci95_high_mean": ci_high,
            "share_same_community": float(subset["same_community"].mean()),
            "share_same_target": float(subset["same_target"].mean()),
        })

    homophily_summary_df = pd.DataFrame(summary_rows)
    return homophily_df, homophily_summary_df


# ============================================================
# PLOTTING
# ============================================================
def plot_degree_distribution(G: nx.Graph, output_path: str) -> None:
    degree_df = degree_distribution_df(G)

    plt.figure(figsize=(10, 6))
    plt.loglog(degree_df["degree"], degree_df["frequency"], marker="o", linestyle="None")
    plt.title("Degree Distribution (log-log)")
    plt.xlabel("Degree")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_component_sizes(G: nx.Graph, output_path: str) -> None:
    comp_df = connected_components_df(G)

    plt.figure(figsize=(10, 6))
    plt.plot(comp_df["component_rank"], comp_df["component_size"], marker="o")
    plt.title("Connected Component Size Distribution")
    plt.xlabel("Component Rank")
    plt.ylabel("Component Size")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_top_central_nodes(centrality_df: pd.DataFrame, metric: str, output_path: str, top_n: int = 15) -> None:
    plot_df = centrality_df.sort_values(metric, ascending=False).head(top_n)

    plt.figure(figsize=(12, 6))
    plt.bar(plot_df["node"].astype(str), plot_df[metric])
    plt.title(f"Top {top_n} Nodes by {metric}")
    plt.xlabel("Node ID")
    plt.ylabel(metric)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_model_comparison(comparison_df: pd.DataFrame, metric: str, output_path: str) -> None:
    plot_df = comparison_df[comparison_df["metric"] == metric].copy()

    labels = ["Real", "ER", "BA", "WS"]
    values = [
        plot_df["real_network"].iloc[0],
        plot_df["ER_mean"].iloc[0],
        plot_df["BA_mean"].iloc[0],
        plot_df["WS_mean"].iloc[0],
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.title(f"Comparison of {metric}")
    plt.ylabel(metric)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_taste_homophily_boxplot(homophily_df: pd.DataFrame, output_path: str) -> None:
    edge_vals = homophily_df.loc[homophily_df["pair_type"] == "edge", "jaccard_similarity"].to_numpy()
    non_edge_vals = homophily_df.loc[homophily_df["pair_type"] == "non_edge", "jaccard_similarity"].to_numpy()

    plt.figure(figsize=(8, 6))
    plt.boxplot([edge_vals, non_edge_vals], tick_labels=["Edges", "Non-edges"], showfliers=False)
    plt.title("Music-Taste Similarity: Connected vs Random Unconnected Pairs")
    plt.ylabel("Jaccard similarity of liked-artist sets")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_sample_network(G: nx.Graph, output_path: str, sample_nodes: int = 200) -> None:
    giant = get_largest_component(G)
    top_nodes = [n for n, _ in sorted(giant.degree(), key=lambda x: x[1], reverse=True)[:sample_nodes]]
    subG = giant.subgraph(top_nodes).copy()

    targets = nx.get_node_attributes(subG, "target")
    target_values = [targets.get(n, -1) for n in subG.nodes()]

    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(subG, seed=RANDOM_SEED, k=0.35)
    nx.draw_networkx_nodes(subG, pos, node_size=80, node_color=target_values, cmap=plt.cm.tab20)
    nx.draw_networkx_edges(subG, pos, alpha=0.3)
    plt.title("Sampled Network Visualization (Top-degree nodes in giant component)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ============================================================
# SAVE TABLES
# ============================================================
def save_text_summary(path: str, sections: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for section in sections:
            f.write(section + "\n\n")


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    ensure_output_dir(OUTPUT_DIR)

    # 1) Load and build graph
    edges_df, target_df, features = load_lastfm_data(DATA_DIR)
    G = build_graph(edges_df, target_df, features)

    # 2) Core graph statistics
    real_stats = compute_graph_stats(G, "real_network")
    real_stats_df = pd.DataFrame([real_stats])

    degree_df = degree_distribution_df(G)
    components_df = connected_components_df(G)
    centrality_df = centrality_analysis(G, k_betweenness=BETWEENNESS_K)

    # 3) ER / BA / WS comparison
    n = G.number_of_nodes()
    m = G.number_of_edges()

    er_runs_df, er_summary = summarize_model_family("ER", generate_er_graph, n, m, runs=MODEL_RUNS)
    ba_runs_df, ba_summary = summarize_model_family("BA", generate_ba_graph, n, m, runs=MODEL_RUNS)
    ws_runs_df, ws_summary = summarize_model_family("WS", generate_ws_graph, n, m, runs=MODEL_RUNS)

    real_metrics_for_compare = pd.DataFrame({
        "metric": [k for k in real_stats.keys() if k != "graph"],
        "real_network": [v for k, v in real_stats.items() if k != "graph"]
    })

    comparison_df = real_metrics_for_compare.merge(er_summary, on="metric", how="left")
    comparison_df = comparison_df.merge(ba_summary, on="metric", how="left")
    comparison_df = comparison_df.merge(ws_summary, on="metric", how="left")

    # 4) Open question: communities + taste homophily
    communities, community_df, node_to_community, modularity = community_detection(G)
    community_purity = target_homophily_by_community(community_df)

    homophily_df, homophily_summary_df = music_taste_homophily(
        G=G,
        features=features,
        node_to_community=node_to_community,
        sample_size=HOMOPHILY_SAMPLE_SIZE
    )

    open_question_summary_df = pd.DataFrame([{
        "question": "Do follower relationships on LastFM exhibit music-taste homophily?",
        "num_communities_giant_component": len(communities),
        "modularity_giant_component": modularity,
        "weighted_community_target_purity": community_purity,
        "mean_edge_jaccard": homophily_summary_df.loc[homophily_summary_df["pair_type"] == "edge", "mean_jaccard"].iloc[0],
        "mean_non_edge_jaccard": homophily_summary_df.loc[homophily_summary_df["pair_type"] == "non_edge", "mean_jaccard"].iloc[0],
        "difference_mean_jaccard": (
            homophily_summary_df.loc[homophily_summary_df["pair_type"] == "edge", "mean_jaccard"].iloc[0]
            - homophily_summary_df.loc[homophily_summary_df["pair_type"] == "non_edge", "mean_jaccard"].iloc[0]
        )
    }])

    # 5) Save CSV outputs
    real_stats_df.to_csv(os.path.join(OUTPUT_DIR, "01_real_network_stats.csv"), index=False)
    degree_df.to_csv(os.path.join(OUTPUT_DIR, "02_degree_distribution.csv"), index=False)
    components_df.to_csv(os.path.join(OUTPUT_DIR, "03_component_sizes.csv"), index=False)
    centrality_df.to_csv(os.path.join(OUTPUT_DIR, "04_centrality_scores.csv"), index=False)

    er_runs_df.to_csv(os.path.join(OUTPUT_DIR, "05_er_runs_stats.csv"), index=False)
    ba_runs_df.to_csv(os.path.join(OUTPUT_DIR, "06_ba_runs_stats.csv"), index=False)
    ws_runs_df.to_csv(os.path.join(OUTPUT_DIR, "07_ws_runs_stats.csv"), index=False)
    comparison_df.to_csv(os.path.join(OUTPUT_DIR, "08_model_comparison.csv"), index=False)

    community_df.to_csv(os.path.join(OUTPUT_DIR, "09_community_summary.csv"), index=False)
    homophily_df.to_csv(os.path.join(OUTPUT_DIR, "10_music_taste_homophily_pairs.csv"), index=False)
    homophily_summary_df.to_csv(os.path.join(OUTPUT_DIR, "11_music_taste_homophily_summary.csv"), index=False)
    open_question_summary_df.to_csv(os.path.join(OUTPUT_DIR, "12_open_question_summary.csv"), index=False)

    # 6) Save plots
    plot_degree_distribution(G, os.path.join(OUTPUT_DIR, "plot_degree_distribution.png"))
    plot_component_sizes(G, os.path.join(OUTPUT_DIR, "plot_component_sizes.png"))
    plot_top_central_nodes(centrality_df, "degree", os.path.join(OUTPUT_DIR, "plot_top_degree_nodes.png"))
    plot_top_central_nodes(centrality_df, "pagerank", os.path.join(OUTPUT_DIR, "plot_top_pagerank_nodes.png"))
    plot_top_central_nodes(centrality_df, "betweenness_giant_approx", os.path.join(OUTPUT_DIR, "plot_top_betweenness_nodes.png"))
    plot_taste_homophily_boxplot(homophily_df, os.path.join(OUTPUT_DIR, "plot_music_taste_homophily.png"))
    plot_sample_network(G, os.path.join(OUTPUT_DIR, "plot_sample_network.png"))

    for metric in ["density", "transitivity", "avg_clustering", "avg_shortest_path_giant", "connected_components"]:
        if metric in comparison_df["metric"].values:
            plot_model_comparison(
                comparison_df,
                metric,
                os.path.join(OUTPUT_DIR, f"plot_compare_{metric}.png")
            )

    # 7) Save text summary for report writing
    top_degree_nodes = centrality_df.sort_values("degree", ascending=False).head(10)[["node", "degree", "target"]]
    top_pagerank_nodes = centrality_df.sort_values("pagerank", ascending=False).head(10)[["node", "pagerank", "target"]]
    top_betweenness_nodes = centrality_df.sort_values("betweenness_giant_approx", ascending=False).head(10)[["node", "betweenness_giant_approx", "target"]]

    summary_sections = [
        "LASTFM ASIA NETWORK ANALYSIS SUMMARY",
        f"Real network statistics:\\n{real_stats_df.to_string(index=False)}",
        f"Model comparison summary:\\n{comparison_df.to_string(index=False)}",
        f"Community summary (top rows):\\n{community_df.head(10).to_string(index=False)}",
        f"Open question summary:\\n{open_question_summary_df.to_string(index=False)}",
        f"Music-taste homophily summary:\\n{homophily_summary_df.to_string(index=False)}",
        f"Top 10 nodes by degree:\\n{top_degree_nodes.to_string(index=False)}",
        f"Top 10 nodes by PageRank:\\n{top_pagerank_nodes.to_string(index=False)}",
        f"Top 10 nodes by approximate betweenness:\\n{top_betweenness_nodes.to_string(index=False)}",
    ]
    save_text_summary(os.path.join(OUTPUT_DIR, "13_report_ready_summary.txt"), summary_sections)

    print("=" * 70)
    print("Analysis completed successfully.")
    print(f"Output folder: {OUTPUT_DIR}")
    print("=" * 70)
    print("\nReal network summary:")
    print(real_stats_df.to_string(index=False))
    print("\nOpen question summary:")
    print(open_question_summary_df.to_string(index=False))
    print("\nMusic-taste homophily summary:")
    print(homophily_summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
