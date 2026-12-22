#!/usr/bin/env bash
# BioTwinBench verified release distribution script (PyPI, Hugging Face Hub, Kaggle Benchmarks).
# Usage:
#   ./scripts/publish_release.sh --dry-run          # Build & verify all artifacts locally (no credentials needed)
#   ./scripts/publish_release.sh --pypi             # Upload wheel & sdist to PyPI (requires TWINE_USERNAME/TWINE_PASSWORD or ~/.pypirc)
#   ./scripts/publish_release.sh --hf <repo_id>     # Push HF Dataset to Hugging Face Hub (requires HF_TOKEN or hf auth login)
#   ./scripts/publish_release.sh --kaggle           # Push Kaggle Benchmarks scripts (requires ~/.kaggle/kaggle.json + kaggle CLI)
#   ./scripts/publish_release.sh --all <hf_repo_id> # Run dry-run build + all configured channels
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DRY_RUN=0
DO_PYPI=0
DO_HF=0
DO_KAGGLE=0
HF_REPO="${HF_REPO:-Flygon-LC/biotwinbench}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --pypi) DO_PYPI=1; shift ;;
    --hf) DO_HF=1; if [[ $# -gt 1 && "$2" != --* ]]; then HF_REPO="$2"; shift; fi; shift ;;
    --kaggle) DO_KAGGLE=1; shift ;;
    --all) DO_PYPI=1; DO_HF=1; DO_KAGGLE=1; if [[ $# -gt 1 && "$2" != --* ]]; then HF_REPO="$2"; shift; fi; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

if [[ $DRY_RUN -eq 0 && $DO_PYPI -eq 0 && $DO_HF -eq 0 && $DO_KAGGLE -eq 0 ]]; then
  DRY_RUN=1
fi

echo "==> [1/4] Verifying BioTwinBench suite integrity, audit, and unit tests..."
python3 -m biotwinbench.cli validate
python3 -m biotwinbench.cli check-all
python3 -m biotwinbench.cli audit
python3 -m unittest discover -s tests -v

echo "==> [2/4] Building PyPI wheel & source distribution..."
rm -rf dist/ build/ *.egg-info/
python3 -m pip wheel --no-build-isolation --no-deps --wheel-dir dist/ .
python3 setup.py sdist --dist-dir dist/
ls -lh dist/

echo "==> [3/4] Exporting Hugging Face Dataset, Bioinformatics formats, and Kaggle private-split scripts..."
rm -rf exports/release_hf exports/release_bio exports/release_kaggle
python3 -m biotwinbench.cli export-hf --out exports/release_hf
python3 -m biotwinbench.cli export-bio --out exports/release_bio
mkdir -p exports/release_kaggle
python3 - <<'PY'
from pathlib import Path
from biotwinbench.loader import discover_suites, load_suite
from biotwinbench.adapters.kaggle_adapter import export_kaggle_benchmark_script
import py_compile

out = Path("exports/release_kaggle")
for sid in sorted(discover_suites()):
    suite, _ = load_suite(sid)
    p = export_kaggle_benchmark_script(suite, out / f"{sid}_kaggle.py", private_split=True)
    py_compile.compile(str(p), doraise=True)
print(f"Compiled {len(list(out.glob('*_kaggle.py')))} Kaggle Benchmarks private-split scripts.")
PY

if [[ $DRY_RUN -eq 1 && $DO_PYPI -eq 0 && $DO_HF -eq 0 && $DO_KAGGLE -eq 0 ]]; then
  echo "==> [4/4] Dry-run complete! Verified artifacts ready in dist/, exports/release_hf/, exports/release_bio/, exports/release_kaggle/."
  exit 0
fi

if [[ $DO_PYPI -eq 1 ]]; then
  echo "==> Uploading to PyPI via twine..."
  command -v twine >/dev/null 2>&1 || { echo "ERROR: install twine (pip install twine) first." >&2; exit 1; }
  twine check dist/*
  twine upload dist/*
fi

if [[ $DO_HF -eq 1 ]]; then
  echo "==> Uploading Hugging Face Dataset to ${HF_REPO}..."
  if command -v hf >/dev/null 2>&1; then
    hf upload "${HF_REPO}" exports/release_hf --repo-type dataset
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli upload "${HF_REPO}" exports/release_hf --repo-type dataset
  else
    echo "ERROR: install huggingface_hub CLI (hf or huggingface-cli) and run hf auth login." >&2
    exit 1
  fi
fi

if [[ $DO_KAGGLE -eq 1 ]]; then
  echo "==> Pushing Kaggle Benchmarks scripts..."
  command -v kaggle >/dev/null 2>&1 || { echo "ERROR: install kaggle CLI and configure ~/.kaggle/kaggle.json." >&2; exit 1; }
  [[ -f "${HOME}/.kaggle/kaggle.json" ]] || { echo "ERROR: ~/.kaggle/kaggle.json not found." >&2; exit 1; }
  for script in exports/release_kaggle/*_kaggle.py; do
    echo "  kaggle b t push ${script}"
    kaggle b t push "${script}"
  done
fi

echo "==> BioTwinBench release publishing finished cleanly!"
