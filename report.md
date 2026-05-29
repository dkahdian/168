# Airport Importance and Robustness in the OpenFlights Route Network

## Draft Abstract

We study the global airport route network using OpenFlights airport and route data. Airports are modeled as nodes, and two airports are connected by an undirected edge if OpenFlights lists at least one direct route between them. The resulting graph has 3,214 airport nodes and 18,858 route edges, with 99.2% of airports in the largest connected component. We compute degree, betweenness, eigenvector centrality, and PageRank to identify important airports, then simulate random airport failures and targeted removals of high-centrality airports. The network is much more sensitive to targeted removals than to random removals: after removing only 5% of airports, random removals leave 92.9% of the original airport set in the giant connected component, while targeted removal by degree leaves 76.1% and targeted removal by betweenness leaves 57.3%.

## Data and Network Construction

The data come from OpenFlights:

- Airports: `data/airports.dat`
- Routes: `data/routes.dat`

OpenFlights route data is historical; their documentation states that route updates stopped in June 2014. Therefore, results should be interpreted as properties of the historical OpenFlights route network, not as a current airline schedule.

We construct an undirected simple graph `G = (V, E)`. Each node is an airport with a valid OpenFlights airport ID. An edge `{i, j}` is included if there is at least one listed direct route from airport `i` to airport `j` or from `j` to `i`. Routes with invalid airport IDs, self-loops, and nonzero stops are removed. Duplicate airline routes between the same airport pair are collapsed into a single edge.

## Methods

Airport importance is measured with four centrality scores:

- Degree centrality: airports with many direct connections.
- Betweenness centrality: airports that lie on many shortest paths.
- Eigenvector centrality: airports connected to other well-connected airports.
- PageRank: a related influence score based on walks through the network.

Robustness is measured by removing airports and recomputing:

- Giant connected component size.
- Average shortest path length inside the largest connected component.
- Global efficiency, defined as the average of `1 / d(i, j)` over ordered airport pairs.
- 3-hop reachability, defined as the fraction of ordered airport pairs connected by a path of length at most 3.

Three removal strategies are compared:

- Random removal.
- Targeted removal from highest degree to lowest degree.
- Targeted removal from highest betweenness to lowest betweenness.

The robustness grid focuses on low removal fractions: 0%, 0.5%, 1%, 1.5%, 2%, 2.5%, 3%, 3.5%, 4%, 4.5%, and 5%, with a few larger fractions included for context.

## Preliminary Results

The highest degree airports are Amsterdam Schiphol (AMS), Frankfurt (FRA), Paris Charles de Gaulle (CDG), Istanbul Ataturk (ISL), and Atlanta (ATL). The highest betweenness airports are Paris Charles de Gaulle (CDG), Los Angeles (LAX), Anchorage (ANC), Dubai (DXB), and Frankfurt (FRA). This distinction is useful: degree centrality identifies airports with many direct neighbors, while betweenness centrality identifies airports that bridge regions of the network.

The robustness results show a sharp difference between random failures and targeted attacks. At 1% removal, random failures leave 98.1% of the original airport set in the giant connected component, targeted degree removal leaves 94.6%, and targeted betweenness removal leaves 89.4%. At 5% removal, these values become 92.9%, 76.1%, and 57.3%, respectively.

The same pattern appears in short-hop connectivity. At 5% removal, 3-hop reachability is 0.340 under random removal, 0.033 under targeted degree removal, and 0.043 under targeted betweenness removal. Thus, removing a small number of central airports dramatically reduces the probability that two airports remain close in the network.

## Figures and Tables

- `results/network_summary.csv`: graph size and largest-component summary.
- `results/top_airports_by_centrality.csv`: top airports by centrality metric.
- `results/robustness.csv`: robustness metrics by removal strategy and fraction.
- `results/degree_distribution.png`: degree distribution on log-log axes.
- `results/centrality_top_airports.png`: centrality leaders.
- `results/robustness.png`: robustness curves.

## Limitations

The analysis treats the route network as undirected and unweighted. This is appropriate for studying broad connectivity, but it does not distinguish route direction, flight frequency, airline capacity, passenger volume, or seasonal service. The OpenFlights route data is also historical, so the conclusions should not be interpreted as a current operational assessment of the airline system.
