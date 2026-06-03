from __future__ import annotations

import argparse
import math
import urllib.request
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import networkx as nx
import numpy as np
import pandas as pd


AIRPORTS_URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat"
ROUTES_URL = "https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat"

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
AIRPORTS_PATH = DATA_DIR / "airports.dat"
ROUTES_PATH = DATA_DIR / "routes.dat"

RANDOM_SEED = 168
TOP_N = 20
ROBUSTNESS_FRACTIONS = np.array(
    [
        0.0,
        0.005,
        0.01,
        0.015,
        0.02,
        0.025,
        0.03,
        0.035,
        0.04,
        0.045,
        0.05,
        0.075,
        0.10,
        0.20,
        0.30,
        0.40,
        0.50,
    ]
)


AIRPORT_COLUMNS = [
    "airport_id",
    "name",
    "city",
    "country",
    "iata",
    "icao",
    "latitude",
    "longitude",
    "altitude",
    "timezone",
    "dst",
    "tz_database_timezone",
    "type",
    "source",
]

ROUTE_COLUMNS = [
    "airline",
    "airline_id",
    "source_airport",
    "source_airport_id",
    "destination_airport",
    "destination_airport_id",
    "codeshare",
    "stops",
    "equipment",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the OpenFlights airport route network.")
    parser.add_argument(
        "--refresh-data",
        action="store_true",
        help="Download fresh copies of airports.dat and routes.dat before running.",
    )
    return parser.parse_args()


def ensure_directories() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)


def download_if_needed(url: str, path: Path, refresh: bool) -> None:
    if path.exists() and not refresh:
        return
    print(f"Downloading {url} -> {path}", flush=True)
    urllib.request.urlretrieve(url, path)


def load_airports(path: Path) -> pd.DataFrame:
    airports = pd.read_csv(
        path,
        names=AIRPORT_COLUMNS,
        header=None,
        na_values=[r"\N"],
        keep_default_na=False,
        encoding="utf-8",
    )
    airports["airport_id"] = pd.to_numeric(airports["airport_id"], errors="coerce").astype("Int64")
    airports["latitude"] = pd.to_numeric(airports["latitude"], errors="coerce")
    airports["longitude"] = pd.to_numeric(airports["longitude"], errors="coerce")
    return airports.dropna(subset=["airport_id"]).copy()


def load_routes(path: Path) -> pd.DataFrame:
    routes = pd.read_csv(
        path,
        names=ROUTE_COLUMNS,
        header=None,
        na_values=[r"\N"],
        keep_default_na=False,
        encoding="utf-8",
    )
    routes["source_airport_id"] = pd.to_numeric(routes["source_airport_id"], errors="coerce").astype("Int64")
    routes["destination_airport_id"] = pd.to_numeric(routes["destination_airport_id"], errors="coerce").astype("Int64")
    routes["stops"] = pd.to_numeric(routes["stops"], errors="coerce").fillna(-1).astype(int)
    return routes


def build_graph(airports: pd.DataFrame, routes: pd.DataFrame) -> tuple[nx.Graph, pd.DataFrame]:
    airport_lookup = airports.set_index("airport_id")
    valid_airport_ids = set(int(airport_id) for airport_id in airport_lookup.index)

    valid_routes = routes[
        (routes["stops"] == 0)
        & routes["source_airport_id"].notna()
        & routes["destination_airport_id"].notna()
    ].copy()
    valid_routes["source_airport_id"] = valid_routes["source_airport_id"].astype(int)
    valid_routes["destination_airport_id"] = valid_routes["destination_airport_id"].astype(int)
    valid_routes = valid_routes[
        valid_routes["source_airport_id"].isin(valid_airport_ids)
        & valid_routes["destination_airport_id"].isin(valid_airport_ids)
        & (valid_routes["source_airport_id"] != valid_routes["destination_airport_id"])
    ]

    edge_rows = valid_routes[["source_airport_id", "destination_airport_id"]].drop_duplicates()
    edges = {
        tuple(sorted((int(row.source_airport_id), int(row.destination_airport_id))))
        for row in edge_rows.itertuples(index=False)
    }

    graph = nx.Graph()
    for source, target in sorted(edges):
        graph.add_edge(source, target)

    for airport_id in graph.nodes:
        record = airport_lookup.loc[airport_id]
        graph.nodes[airport_id].update(
            {
                "name": record["name"],
                "city": record["city"],
                "country": record["country"],
                "iata": record["iata"],
                "icao": record["icao"],
                "latitude": record["latitude"],
                "longitude": record["longitude"],
            }
        )

    return graph, valid_routes


def largest_component_subgraph(graph: nx.Graph) -> nx.Graph:
    if graph.number_of_nodes() == 0:
        return graph.copy()
    largest_nodes = max(nx.connected_components(graph), key=len)
    return graph.subgraph(largest_nodes).copy()


def centrality_table(graph: nx.Graph) -> tuple[pd.DataFrame, dict[str, dict[int, float]]]:
    print("Computing centrality measures", flush=True)
    centralities = {
        "degree": nx.degree_centrality(graph),
        "betweenness": nx.betweenness_centrality(graph, normalized=True),
        "eigenvector": nx.eigenvector_centrality(graph, max_iter=1000, tol=1e-06),
        "pagerank": pagerank_centrality(graph, alpha=0.85),
    }

    rows = []
    for metric, values in centralities.items():
        for rank, (airport_id, value) in enumerate(
            sorted(values.items(), key=lambda item: item[1], reverse=True)[:TOP_N],
            start=1,
        ):
            node = graph.nodes[airport_id]
            rows.append(
                {
                    "metric": metric,
                    "rank": rank,
                    "airport_id": airport_id,
                    "iata": node.get("iata", ""),
                    "name": node.get("name", ""),
                    "city": node.get("city", ""),
                    "country": node.get("country", ""),
                    "value": value,
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "top_airports_by_centrality.csv", index=False, encoding="utf-8-sig")
    return table, centralities


def pagerank_centrality(
    graph: nx.Graph,
    alpha: float = 0.85,
    tolerance: float = 1e-12,
    max_iterations: int = 200,
) -> dict[int, float]:
    nodes = list(graph.nodes)
    n = len(nodes)
    if n == 0:
        return {}

    index = {node: position for position, node in enumerate(nodes)}
    ranks = np.full(n, 1.0 / n)
    base = np.full(n, (1.0 - alpha) / n)
    degree = np.array([graph.degree(node) for node in nodes], dtype=float)

    for _iteration in range(max_iterations):
        next_ranks = base.copy()
        dangling_mass = ranks[degree == 0].sum()
        if dangling_mass:
            next_ranks += alpha * dangling_mass / n

        for node in nodes:
            node_index = index[node]
            if degree[node_index] == 0:
                continue
            contribution = alpha * ranks[node_index] / degree[node_index]
            for neighbor in graph.neighbors(node):
                next_ranks[index[neighbor]] += contribution

        if np.abs(next_ranks - ranks).sum() < tolerance:
            ranks = next_ranks
            break
        ranks = next_ranks

    return {node: float(ranks[index[node]]) for node in nodes}


def summarize_network(graph: nx.Graph, valid_routes: pd.DataFrame, airports: pd.DataFrame) -> pd.DataFrame:
    print("Writing network summary", flush=True)
    largest = largest_component_subgraph(graph)

    rows = [
        ("airports_in_metadata", len(airports), ""),
        ("routes_after_filtering", len(valid_routes), "direct routes with valid airport IDs"),
        ("airline_nodes", graph.number_of_nodes(), ""),
        ("airline_edges", graph.number_of_edges(), ""),
        ("airline_largest_component_nodes", largest.number_of_nodes(), ""),
        (
            "airline_largest_component_fraction",
            largest.number_of_nodes() / graph.number_of_nodes() if graph.number_of_nodes() else 0.0,
            "",
        ),
    ]
    summary = pd.DataFrame(rows, columns=["metric", "value", "notes"])
    summary.to_csv(RESULTS_DIR / "network_summary.csv", index=False, encoding="utf-8-sig")
    return summary

def small_world_check(graph: nx.Graph) -> None:
    print("Computing small-world check", flush=True)
    lcc = largest_component_subgraph(graph)
    n = lcc.number_of_nodes()
    m = lcc.number_of_edges()

    c_obs = nx.average_clustering(lcc)

    rng = np.random.default_rng(RANDOM_SEED)
    nodes = list(lcc.nodes)
    pairs: list[tuple[int, int]] = []
    while len(pairs) < 500:
        u, v = rng.choice(nodes, size=2, replace=False)
        pairs.append((int(u), int(v)))
    l_obs = float(np.mean([nx.shortest_path_length(lcc, u, v) for u, v in pairs]))

    p = 2 * m / (n * (n - 1))
    c_rand = p
    l_rand = math.log(n) / math.log(n * p)
    sigma = (c_obs / c_rand) / (l_obs / l_rand)

    print(f"  n={n}, m={m}", flush=True)
    print(f"  C_obs  = {c_obs:.6f}", flush=True)
    print(f"  L_obs  = {l_obs:.4f}  (500 sampled pairs, seed={RANDOM_SEED})", flush=True)
    print(f"  C_rand = {c_rand:.6f}  (ER p = 2m / n(n-1))", flush=True)
    print(f"  L_rand = {l_rand:.4f}  (ER analytical: log(n) / log(np))", flush=True)
    print(f"  sigma  = {sigma:.4f}", flush=True)

    rows = [
        ("n_lcc", n),
        ("m_lcc", m),
        ("C_obs", round(c_obs, 8)),
        ("L_obs", round(l_obs, 6)),
        ("C_rand", round(c_rand, 8)),
        ("L_rand", round(l_rand, 6)),
        ("sigma", round(sigma, 6)),
    ]
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        RESULTS_DIR / "small_world.csv", index=False, encoding="utf-8-sig"
    )

def robustness_metrics(graph: nx.Graph) -> tuple[int, float, float, float]:
    n = graph.number_of_nodes()
    if n == 0:
        return 0, math.nan, 0.0, 0.0

    largest_nodes = max(nx.connected_components(graph), key=len)
    largest_size = len(largest_nodes)
    inverse_distance_sum = 0.0
    three_hop_pairs = 0
    largest_distance_sum = 0
    largest_pair_count = largest_size * (largest_size - 1)

    for source, lengths in nx.all_pairs_shortest_path_length(graph):
        source_in_largest = source in largest_nodes
        for target, distance in lengths.items():
            if distance == 0:
                continue
            inverse_distance_sum += 1.0 / distance
            if distance <= 3:
                three_hop_pairs += 1
            if source_in_largest and target in largest_nodes:
                largest_distance_sum += distance

    denominator = n * (n - 1)
    average_path = largest_distance_sum / largest_pair_count if largest_pair_count else 0.0
    efficiency = inverse_distance_sum / denominator if denominator else 0.0
    reachability = three_hop_pairs / denominator if denominator else 0.0
    return largest_size, average_path, efficiency, reachability


def robustness_table(graph: nx.Graph, betweenness: dict[int, float]) -> pd.DataFrame:
    print("Computing robustness simulations", flush=True)
    nodes = list(graph.nodes)
    n = len(nodes)
    rng = np.random.default_rng(RANDOM_SEED)

    removal_orders = {
        "random": list(rng.permutation(nodes)),
        "targeted_degree": [node for node, _degree in sorted(graph.degree, key=lambda item: item[1], reverse=True)],
        "targeted_betweenness": [
            node for node, _value in sorted(betweenness.items(), key=lambda item: item[1], reverse=True)
        ],
    }

    rows = []
    for strategy, order in removal_orders.items():
        print(f"  {strategy}", flush=True)
        for fraction in ROBUSTNESS_FRACTIONS:
            removed_count = int(round(fraction * n))
            removed = set(order[:removed_count])
            remaining_nodes = [node for node in nodes if node not in removed]
            remaining = graph.subgraph(remaining_nodes).copy()
            largest_size, avg_path, efficiency, reachability = robustness_metrics(remaining)

            rows.append(
                {
                    "strategy": strategy,
                    "removed_fraction": round(float(fraction), 3),
                    "removed_count": removed_count,
                    "remaining_nodes": remaining.number_of_nodes(),
                    "giant_component_size": largest_size,
                    "giant_component_original_fraction": largest_size / n if n else 0.0,
                    "average_shortest_path_lcc": avg_path,
                    "global_efficiency": efficiency,
                    "three_hop_reachability": reachability,
                }
            )

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "robustness.csv", index=False, encoding="utf-8-sig")
    return table


def plot_degree_distribution(graph: nx.Graph) -> None:
    degrees = np.array([degree for _node, degree in graph.degree])
    values, counts = np.unique(degrees, return_counts=True)
    probabilities = counts / counts.sum()

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(values, probabilities, s=28, color="#1f77b4")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Degree")
    ax.set_ylabel("Fraction of airports")
    ax.set_title("Airport Degree Distribution")
    ax.grid(True, which="both", linewidth=0.4, alpha=0.35)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "degree_distribution.png", dpi=200)
    plt.close(fig)


def plot_centrality(table: pd.DataFrame) -> None:
    metrics = ["degree", "betweenness", "eigenvector", "pagerank"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    for ax, metric in zip(axes.ravel(), metrics):
        subset = table[table["metric"] == metric].head(10).iloc[::-1]
        labels = subset["iata"].where(subset["iata"].astype(str).str.len() > 0, subset["airport_id"].astype(str))
        ax.barh(labels, subset["value"], color="#4c78a8")
        ax.set_title(metric.title())
        ax.set_xlabel("Centrality")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "centrality_top_airports.png", dpi=200)
    plt.close(fig)

def plot_geographic_network(graph: nx.Graph, centralities: dict[str, dict[int, float]]) -> None:
    deg = centralities["degree"]

    nodes_with_pos = [
        n for n in graph.nodes
        if not math.isnan(graph.nodes[n].get("longitude", math.nan))
        and not math.isnan(graph.nodes[n].get("latitude", math.nan))
    ]
    node_idx = {n: i for i, n in enumerate(nodes_with_pos)}

    lon = np.array([graph.nodes[n]["longitude"] for n in nodes_with_pos])
    lat = np.array([graph.nodes[n]["latitude"] for n in nodes_with_pos])
    deg_vals = np.array([deg.get(n, 0.0) for n in nodes_with_pos])
    iata_codes = [graph.nodes[n].get("iata", "") for n in nodes_with_pos]

    # Edges where at least one endpoint is in the top 500 by degree
    top500 = {n for n, _ in sorted(deg.items(), key=lambda kv: kv[1], reverse=True)[:500]}
    edge_segs = [
        [(lon[node_idx[u]], lat[node_idx[u]]), (lon[node_idx[v]], lat[node_idx[v]])]
        for u, v in graph.edges()
        if u in node_idx and v in node_idx and (u in top500 or v in top500)
    ]

    fig, ax = plt.subplots(figsize=(18, 9))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    lc = LineCollection(edge_segs, linewidths=0.4, alpha=0.04, colors="#8bb8f8", zorder=1)
    ax.add_collection(lc)

    deg_max = deg_vals.max() if deg_vals.max() > 0 else 1.0
    s = np.clip(deg_vals / deg_max * 120 + 4, 4, 120)
    sc = ax.scatter(lon, lat, c=deg_vals, s=s, cmap="plasma", alpha=0.85,
                    linewidths=0, zorder=2, vmin=0)

    cbar = fig.colorbar(sc, ax=ax, fraction=0.015, pad=0.01)
    cbar.set_label("Degree Centrality", color="white", fontsize=9)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")
    cbar.outline.set_edgecolor("white")

    label_offsets = [
        ( 90,  70), (-90,  70), ( 90, -70), (-90, -70),
        (100,  50), (-100, 50), (100, -50), (-100, -50),
        ( 80,  90), (-80,  90), ( 80, -90), (-80, -90),
        (110,  30), (-110, 30), (110, -30),
    ]
    top15 = [n for n, _ in sorted(deg.items(), key=lambda kv: kv[1], reverse=True)[:15]
             if n in node_idx]
    for k, n in enumerate(top15):
        i = node_idx[n]
        code = iata_codes[i]
        if not isinstance(code, str) or len(code) < 2:
            continue
        ox, oy = label_offsets[k]
        ax.annotate(code, xy=(lon[i], lat[i]), xytext=(ox, oy),
                    textcoords="offset points", fontsize=8, color="white",
                    arrowprops=dict(arrowstyle="-", color="gray", lw=0.8),
                    zorder=4)

    ax.set_xlim(-180, 180)
    ax.set_ylim(-90, 90)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    fig.subplots_adjust(left=0.02, right=0.92, top=0.95, bottom=0.05)
    fig.savefig(RESULTS_DIR / "geographic_network.png", dpi=200, facecolor="#0d1117")
    plt.close(fig)

def plot_robustness(table: pd.DataFrame) -> None:
    metrics = [
        ("giant_component_original_fraction", "Giant component fraction"),
        ("average_shortest_path_lcc", "Average shortest path"),
        ("global_efficiency", "Global efficiency"),
        ("three_hop_reachability", "3-hop reachability"),
    ]
    colors = {
        "random": "#4c78a8",
        "targeted_degree": "#e45756",
        "targeted_betweenness": "#72b7b2",
    }

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, (metric, label) in zip(axes.ravel(), metrics):
        for strategy, subset in table.groupby("strategy"):
            ax.plot(
                subset["removed_fraction"],
                subset[metric],
                marker="o",
                linewidth=1.8,
                label=strategy.replace("_", " "),
                color=colors[strategy],
            )
        ax.set_xlabel("Removed fraction")
        ax.set_ylabel(label)
        ax.set_title(label)
        ax.grid(True, linewidth=0.4, alpha=0.35)

    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "robustness.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    ensure_directories()
    download_if_needed(AIRPORTS_URL, AIRPORTS_PATH, args.refresh_data)
    download_if_needed(ROUTES_URL, ROUTES_PATH, args.refresh_data)

    airports = load_airports(AIRPORTS_PATH)
    routes = load_routes(ROUTES_PATH)
    graph, valid_routes = build_graph(airports, routes)

    centralities_table, centralities = centrality_table(graph)
    summarize_network(graph, valid_routes, airports)
    small_world_check(graph)
    robustness = robustness_table(graph, centralities["betweenness"])

    plot_degree_distribution(graph)
    plot_centrality(centralities_table)
    plot_geographic_network(graph, centralities)
    plot_robustness(robustness)

    print(f"Done. Wrote results to {RESULTS_DIR.resolve()}", flush=True)


if __name__ == "__main__":
    main()
