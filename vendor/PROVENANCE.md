# Vendored dependencies

GitHub Actions runners have no credentials for private repositories, so private dependencies are
vendored here as wheels and installed through `[tool.uv.sources]` in `pyproject.toml`.

## aces-relaxations

| | |
|---|---|
| File | `aces_relaxations-0.1.dev46+gadf435787-py3-none-any.whl` |
| Source | https://github.com/McDermottHealthAI/aces-relaxations (private) |
| Commit | `adf435787169047c6e0de662461b4c0d9932608e` (main, "Merge pull request #23 … normalized-sticks") |
| Version | `0.1.dev46+gadf435787` (setuptools-scm, from the commit above) |
| License | MIT, Copyright (c) 2026 Matthew McDermott (`aces_relaxations-*.dist-info/licenses/LICENSE` in the wheel) |
| SHA-256 | `6ae5156d2734b6e1d8a086687be8b5a30bd578621c4c4a9d94f3eba32b1dc896` |
| Build | `uv build --wheel --out-dir vendor/ <clean checkout of the commit above>` (uv 0.11, setuptools backend) |

Pure Python (`py3-none-any`). Its own dependencies (`es-aces`, `bigtree`, `omegaconf`, `polars`) come
from PyPI.

To update it: check out the new commit cleanly, rebuild with the command above, replace the wheel,
update the path in `pyproject.toml` and this table, then run `uv lock`.

Everything else is public: EveryQuery is pinned by git commit (https://github.com/payalchandak/EveryQuery,
public), and the rest comes from PyPI.
