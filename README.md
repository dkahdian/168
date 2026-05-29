# Math 168 Airline Network Analysis

This repository analyzes the global airport route network from OpenFlights. It builds one undirected simple graph:

- nodes are airports that appear in at least one valid direct route
- edges are direct airport-to-airport route connections
- repeated airline routes between the same two airports are collapsed to one edge
- invalid airport IDs, self-loops, and routes with stops are removed

OpenFlights route data is historical. Their documentation states that route data stopped being updated in June 2014, so the results should be interpreted as an analysis of that historical route network, not current airline service.

## Data Sources

- OpenFlights documentation: https://openflights.org/data
- Airports: https://raw.githubusercontent.com/jpatokal/openflights/master/data/airports.dat
- Routes: https://raw.githubusercontent.com/jpatokal/openflights/master/data/routes.dat

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python analysis.py
```

The script downloads `data/airports.dat` and `data/routes.dat` if they are missing, then regenerates all output files in `results/`.

Use `--refresh-data` to force fresh downloads:

```powershell
python analysis.py --refresh-data
```

## Outputs

- `results/network_summary.csv`: graph size and largest-component summary values
- `results/top_airports_by_centrality.csv`: top airports by degree, betweenness, eigenvector centrality, and PageRank
- `results/robustness.csv`: random failure and targeted-removal results
- `results/degree_distribution.png`: log-log degree distribution
- `results/centrality_top_airports.png`: top-airport centrality bar plots
- `results/robustness.png`: robustness curves

The random airport failure simulation uses a fixed seed for reproducibility.
Robustness is sampled most densely at low removal levels: 0.5% increments from 0% through 5%, plus a few larger removal fractions for context.
