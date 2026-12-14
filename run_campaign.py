"""Uruchomienie / wznowienie kampanii EQRNG.

Przykłady:
    python run_campaign.py --config config/campaign_3q.yaml --backend sim --quick
    python run_campaign.py --config config/campaign_3q.yaml --backend iqm --quick --confirm-qpu
    python run_campaign.py --config config/campaign_3q.yaml --backend iqm --confirm-qpu

Ponowne uruchomienie tego samego polecenia wznawia kampanię od pierwszej brakującej paczki.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from eqrng.backend import PROJECT_ROOT, make_executor
from eqrng.cli_common import SIM_PRESETS, TeeLog, backend_config, phase0_config, require_qpu_confirmation
from eqrng.decode import Phase0Failure
from eqrng.layouts import load_campaign
from eqrng.runner import CampaignRunner, CampaignStopped


def default_data_root(backend: str, quick: bool) -> Path:
    if backend == "sim":
        return PROJECT_ROOT / "data_sim"
    return PROJECT_ROOT / ("data_quick" if quick else "data")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--backend", choices=["sim", "iqm"], required=True)
    ap.add_argument("--confirm-qpu", action="store_true", help="zgoda na wykonanie na QPU")
    ap.add_argument("--quick", action="store_true", help="1 runda, 200 strzałów na obwód, osobny katalog danych")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--secrets-dir", default=None, help="domyślnie secrets/<nazwa katalogu danych>")
    ap.add_argument("--phase0-criterion", choices=["strict", "identification"], default="strict")
    ap.add_argument("--sim-preset", choices=sorted(SIM_PRESETS), default="injected")
    ap.add_argument("--max-batches", type=int, default=None, help="zatrzymaj po N paczkach (test wznowienia)")
    ap.add_argument("--allow-after-failure", action="store_true")
    args = ap.parse_args(argv)
    require_qpu_confirmation(args)

    cc = load_campaign(args.config, quick=args.quick)
    root = Path(args.data_dir) if args.data_dir else default_data_root(args.backend, args.quick)
    log = TeeLog(root / cc.campaign / "runner_log.txt")
    bcfg = backend_config()
    ex = make_executor(args.backend, bcfg, SIM_PRESETS[args.sim_preset])
    log(f"Wykonawca: {ex.name} ({ex.server_url}); dane: {root / cc.campaign}")
    secrets_dir = Path(args.secrets_dir) if args.secrets_dir else PROJECT_ROOT / "secrets" / root.resolve().name
    runner = CampaignRunner(cc, ex, bcfg, phase0_config(), root, secrets_dir, args.phase0_criterion,
                            log, allow_after_failure=args.allow_after_failure)
    try:
        runner.run(max_batches=args.max_batches)
    except Phase0Failure as exc:
        log(f"STOP (Faza 0): {exc}")
        return 2
    except CampaignStopped as exc:
        log(f"STOP: {exc}")
        return 3
    except KeyboardInterrupt:
        log("Przerwano (Ctrl+C). Zapisane paczki są bezpieczne; uruchom ponownie, aby wznowić.")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
