"""
download_data.py — загрузка открытых бенчмарков.

Запуск:  python scripts/download_data.py --dataset skab
Данные кладутся в data/ и в репозиторий не коммитятся.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

SOURCES = {
    # SKAB: Katser I.D., Kozitsin V.O. Skoltech Anomaly Benchmark. Лицензия GPL-3.0
    "skab": ("https://github.com/waico/SKAB.git", "skab_repo"),
    # SMD: Su et al., OmniAnomaly (KDD 2019), каталог ServerMachineDataset
    "smd": ("https://github.com/NetManAIOps/OmniAnomaly.git", "omnianomaly_repo"),
}


def clone(url: str, dest: Path) -> None:
    if dest.exists():
        print(f"{dest} уже существует, пропускаю")
        return
    print(f"клонирую {url} -> {dest}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["skab", "smd", "tep"])
    args = ap.parse_args()
    DATA.mkdir(exist_ok=True)

    if args.dataset == "tep":
        print("TEP (Rieth et al.) распространяется через Harvard Dataverse,\n"
              "DOI 10.7910/DVN/6C3JR1. Скачайте .RData вручную в data/tep/\n"
              "и запустите scripts/prepare_tep.py для конвертации в parquet.")
        return

    url, name = SOURCES[args.dataset]
    clone(url, DATA / name)

    if args.dataset == "smd":
        src = DATA / "omnianomaly_repo" / "ServerMachineDataset"
        dst = DATA / "ServerMachineDataset"
        if src.exists() and not dst.exists():
            dst.symlink_to(src, target_is_directory=True) if hasattr(Path, "symlink_to") \
                else None
            print(f"SMD готов: {src}")
        elif not src.exists():
            print("каталог ServerMachineDataset не найден в репозитории OmniAnomaly",
                  file=sys.stderr)


if __name__ == "__main__":
    main()
