"""Faza 0 – empiryczna kolejność bitów w `memory` (samodzielnie, poza kampanią).

Przykłady:
    python run_phase0.py --backend sim
    python run_phase0.py --backend iqm --confirm-qpu
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eqrng.backend import PROJECT_ROOT, make_executor
from eqrng.cli_common import SIM_PRESETS, TeeLog, backend_config, phase0_config, require_qpu_confirmation
from eqrng.decode import Phase0Failure
from eqrng.runner import run_phase0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["sim", "iqm"], required=True)
    ap.add_argument("--confirm-qpu", action="store_true", help="zgoda na wykonanie na QPU")
    ap.add_argument("--data-dir", default=None, help="domyślnie data/phase0 (iqm) albo data_sim/phase0 (sim)")
    ap.add_argument("--criterion", choices=["strict", "identification"], default="strict")
    ap.add_argument("--sim-preset", choices=sorted(SIM_PRESETS), default="injected")
    ap.add_argument("--label", default="standalone")
    args = ap.parse_args(argv)
    require_qpu_confirmation(args)

    root = Path(args.data_dir) if args.data_dir else PROJECT_ROOT / ("data" if args.backend == "iqm" else "data_sim") / "phase0"
    log = TeeLog(root / "phase0_log.txt")
    bcfg = backend_config()
    ex = make_executor(args.backend, bcfg, SIM_PRESETS[args.sim_preset])
    log(f"Wykonawca: {ex.name} ({ex.server_url})")
    try:
        bm, report, path = run_phase0(ex, phase0_config(), bcfg, root, args.label, args.criterion, log)
    except Phase0Failure as exc:
        log(f"FAZA 0 NIEUDANA: {exc}")
        return 2
    log(f"FAZA 0 OK: {report['map']['by_qubit']} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
