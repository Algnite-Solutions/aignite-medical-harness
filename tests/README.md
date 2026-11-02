# Test layout

The default suite remains deterministic and includes cross-module chains and local HTTP transport. Directory names describe responsibility; they do not select an environment or skip a test.

| Directory | Responsibility |
|---|---|
| `runtime` | Agent, model requests, Decisions, turn semantics, concurrency and recovery |
| `benchmarks` | Importers, scorers and benchmark data contracts |
| `remote_tools` | Registration, protocol, actual tool probes, sessions and drain |
| `regression` | Configuration, input preflight, preparation, reports and comparisons |
| `deployment` | Image archives, candidate identity, Compose, internal CI and promotion |
| `integration` | CLI/run/eval, importer lifecycle, HTTP cleanup and execution chains |
| `support` | Shared fake models, synthetic data builders and service fixtures |

Scoped `conftest.py` files expose fixtures only where they are used. Shared helpers are imported from `tests.support`; tests never import fixtures or builders from another `test_*.py` module. Use `tests.support.REPO` for repository paths so moving a test does not change its inputs.

```sh
RUN_API_TESTS=0 python -m pytest -q
python -m pytest -q tests/runtime tests/remote_tools
python -m pytest -q -m loopback
```

Registered markers carry shared run conditions in `tests/support/conditions.py`:

- `loopback` runs by default and uses only local HTTP sockets.
- `compose` needs the installed Compose parser; it does not need a Docker daemon.
- `upstream_medagentbench` needs the optional sibling upstream checkout for differential grading.
- `api` requires explicit `RUN_API_TESTS=1` and provider credentials; real provider calls stay disabled by default.

The reorganization preserves all 792 collected function/class/parameter IDs from the preceding correctness-fix commit. Helpers moved to support modules, and scheduler-only cases moved out of the broader execution chain. Assertions and parameter sets remain unchanged.
