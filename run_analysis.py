"""Analiza kampanii EQRNG (sekcja 6) i archiwum danych dla promotora.

Przykłady:
    python run_analysis.py --campaign-dir data_sim/A_3q_quick --results-dir results_sim
    python run_analysis.py --campaign-dir data/A_3q
    python run_analysis.py --archive data --results-dir results
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

from eqrng.analysis.pipeline import analyze_campaign
from eqrng.analysis.report import make_data_archive
from eqrng.backend import PROJECT_ROOT
from eqrng.cli_common import TeeLog


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign-dir", action="append", default=[], help="katalog kampanii (można powtórzyć)")
    ap.add_argument("--results-dir", default=str(PROJECT_ROOT / "results"))
    ap.add_argument("--secrets-dir", default=None,
                    help="potrzebne tylko przed ujawnieniem ziarna; domyślnie secrets/<nazwa katalogu danych>")
    ap.add_argument("--allow-incomplete", action="store_true", help="analiza częściowa (np. wstępna)")
    ap.add_argument("--archive", default=None, help="katalog danych do spakowania w EQRNG_dane_<data>.zip")
    args = ap.parse_args(argv)

    results = Path(args.results_dir)
    log = TeeLog(results / "analysis_log.txt")
    for cdir in args.campaign_dir:
        cdir = Path(cdir)
        secrets_dir = Path(args.secrets_dir) if args.secrets_dir else PROJECT_ROOT / "secrets" / cdir.resolve().parent.name
        analyze_campaign(cdir, results, secrets_dir, args.allow_incomplete, log)
    if args.archive:
        data_dir = Path(args.archive).resolve()
        out = PROJECT_ROOT / f"EQRNG_dane_{dt.date.today().isoformat()}.zip"
        info = make_data_archive([data_dir, results.resolve()], out, PROJECT_ROOT)
        log(f"Archiwum: {info['zip']} ({info['files']} plików), SHA-256 = {info['sha256']}")
    if not args.campaign_dir and not args.archive:
        ap.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
