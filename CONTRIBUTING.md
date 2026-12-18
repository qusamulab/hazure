# Contributing

## Package layout

The public imports are defined in each package's `__init__.py`. Start there to
find a component, then follow its import to the implementation. Files prefixed
with `_` are implementation details.

```text
src/hazure/
├── _core/
│   ├── series/
│   │   ├── _model.py       # TimeSeries, validation, selection and joins
│   │   └── _native.py      # Origin and native dataframe input/output
│   ├── time.py            # Shared timestamp conversion and frequency inference
│   ├── window/
│   │   ├── _bounds.py      # Duration parsing and window boundaries
│   │   ├── _aggregate.py   # Chunked numerical reductions
│   │   └── _rolling.py     # Rolling and adjacent-window operations
│   ├── component.py       # Scorer, Threshold, Transformer and Aggregator
│   ├── detector.py        # Scorer and threshold pairing
│   ├── fanout.py          # Fitted column selection and output naming
│   ├── params.py          # Configuration and cloning
│   └── persist.py         # JSON model storage
├── compose/
│   ├── _base.py           # Shared composite dispatch and validation
│   ├── _pipeline.py       # Linear chains
│   └── _graph.py          # Nodes, graph validation and execution
├── calibration/
│   ├── _result.py         # Calibration result and threshold conversion
│   ├── _common.py         # Candidate grids and per-column inputs
│   ├── _supervised.py     # Search against labelled history
│   └── _budget.py         # Search within an alert-rate budget
├── detectors/             # Ready-made scorer/threshold combinations
├── scorers/               # Continuous anomaly scores
│   ├── _decomposition.py  # Shared STL and MSTL adapter
│   ├── _profile.py        # Shared matrix profile computation
│   └── breakpoint.py      # Segmentation penalties and change magnitudes
├── thresholds/            # Scores to labels
│   ├── fence.py           # Fitted cut-offs and factor validation
│   └── _gpd.py            # Generalised Pareto fitting for PotThreshold
├── transformers/          # Feature transformations
├── ensemble/              # Combining scores or labels
├── events/                # Intervals and per-sample label conversion
├── evaluation/            # Metrics, time-ordered splits and detector backtests
│   └── _common.py         # Metric input validation and event matching
├── streaming/
│   ├── _input.py          # Single observations and fitted column names
│   ├── _history.py        # Retention rules and checks against batch results
│   └── _stream.py         # Stream state, priming and updates
├── alerts/                # Stateful notification decisions from labels
├── datasets/              # Synthetic data and benchmark loaders
├── explanation.py         # Trace fitted components and PCA error contributions
└── plotting.py            # Optional visualisation
```

## Dependency boundaries

- Algorithms operate on `TimeSeries` and numpy arrays. Native dataframe
  conversion belongs to `_core/series/_native.py`.
- Both scalar timestamps and time axes are converted in `_core/time.py`.
- Window operations use bounds and aggregation; neither lower layer imports the
  operations that combine them.
- `Pipeline` and `Graph` share composite behaviour. A pipeline uses the graph
  representation for Mermaid output; graph execution does not depend on pipelines.
- `Detector`, `Pipeline` and `Graph` each define their execution order in
  `_execute`. The step callback runs a child or records its explanation. Use
  `_core/fanout.py` for per-column routing in both paths.
- Evaluation metrics share time-axis and column checks in `evaluation/_common.py`.
  Metric functions receive either two aligned columns or two event sets.
- Calibration policies share input handling and candidate generation, while each
  policy owns its objective and search.
- Notification policies consume labels independently of detection and streaming
  buffers. Backtests fit fresh clones and score raw labels before notification
  suppression. Explanations trace fitted components without refitting them.
- Internal modules import their owning subpackage or `_core`, never the `hazure`
  package root. Optional libraries are imported only when needed by an operation.

Keep existing public import paths when moving implementations. In particular,
component payloads and pickle reference class paths. The affected package
initialisers retain those paths through `__module__`; the compatibility fixture
in `tests/fixtures/` checks that a previously saved pipeline still runs.

## Tests and local checks

`tests/core/` covers the array model, window engine, component lifecycle and
package contracts. The `tests/evaluation/`, `tests/thresholds/` and
`tests/transformers/` directories group tests by feature. Run a single group
with `uv run --locked pytest tests/evaluation/`. Other features have individual
test modules under `tests/`. Shared dataframe factories live in
`tests/helpers.py` and `tests/conftest.py` registers pytest fixtures.

Install the same extras used by the main CI test jobs, plus the documentation
tools:

```bash
uv sync --locked --dev --group docs \
  --extra pandas --extra polars --extra pyarrow \
  --extra stats --extra sklearn --extra viz
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked mypy
uv run --locked pytest --cov
uv run --locked python scripts/check_docs.py
uv run --locked mkdocs build --strict
```

Tests include docstring examples. Tests requiring `stumpy` or `ruptures` skip
when the corresponding extras are absent; CI also runs them with `mp` and `cpd`
installed on Python 3.12. The `minimal-deps` CI job separately runs detection
without optional dependencies.
