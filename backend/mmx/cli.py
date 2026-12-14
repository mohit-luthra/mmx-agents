"""Manual mode from the terminal: the same service functions the UI and agents use.

  python -m mmx.cli synth --seed 42
  python -m mmx.cli issues <run_id>
  python -m mmx.cli apply <run_id> <issue_id> [--option 0]
  python -m mmx.cli propose <run_id> <issue_id> [--option 0]
  python -m mmx.cli approve <run_id> <proposal_id> [--user analyst]
  python -m mmx.cli agent <run_id>
  python -m mmx.cli panel <run_id>
  python -m mmx.cli eval <run_id>
"""

from __future__ import annotations

import argparse
import json
import sys

from mmx.contracts.common import Actor
from mmx.core.errors import AppError
from mmx.pipeline.service import RunService


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="mmx", description="MMX Agents command line (Manual mode)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth"); s.add_argument("--seed", type=int, default=42); s.add_argument("--mode", default="matched", choices=["matched", "stress"])
    sub.add_parser("runs")
    for name in ("issues", "panel", "eval", "agent"):
        sub.add_parser(name).add_argument("run_id")
    for name in ("apply", "propose"):
        p = sub.add_parser(name); p.add_argument("run_id"); p.add_argument("issue_id"); p.add_argument("--option", type=int, default=0)
    a = sub.add_parser("approve"); a.add_argument("run_id"); a.add_argument("proposal_id"); a.add_argument("--user", default="analyst")
    args = ap.parse_args(argv)
    svc = RunService()
    try:
        if args.cmd == "synth":
            st = svc.create_synthetic(args.seed, args.mode)
            print(f"run {st.run_id}: {len(st.issues)} open issue(s)")
        elif args.cmd == "runs":
            for r in svc.summaries():
                print(f"{r.run_id}  {r.name}  issues={r.open_issues} approvals={r.pending_approvals}")
        elif args.cmd == "issues":
            for i in svc.get(args.run_id).issues:
                opts = ", ".join(f"[{k}] {c.fix_code} T{int(c.tier)}" for k, c in enumerate(i.candidates))
                print(f"{i.severity.value:7s} {i.issue_id}\n        {i.title}\n        {opts or 'no automated option'}")
        elif args.cmd == "apply":
            print(svc.apply_mechanical(args.run_id, args.issue_id, args.option, Actor.HUMAN).model_dump_json(indent=1))
        elif args.cmd == "propose":
            p = svc.propose(args.run_id, args.issue_id, args.option, Actor.HUMAN)
            print(f"proposal {p.proposal_id}: {p.preview.summary if p.preview else ''}")
        elif args.cmd == "approve":
            _, tok = svc.approve(args.run_id, args.proposal_id, args.user)
            print(svc.apply_approved(args.run_id, args.proposal_id, tok).model_dump_json(indent=1))
        elif args.cmd == "agent":
            from mmx.agents.data_agent import DataAgent
            DataAgent().start(args.run_id, background=False)
            ar = svc.get(args.run_id).agent_runs[-1]
            for e in ar.events:
                print(f"{e.seq:3d} {e.kind.value:8s} {e.source.value:13s} {e.message}")
            print("status:", ar.status.value)
        elif args.cmd == "panel":
            st = svc.build_panel(args.run_id)
            print(st.panel.model_dump_json(indent=1) if st.panel else "no panel")
        elif args.cmd == "eval":
            print(json.dumps(svc.evaluation(args.run_id), indent=1))
    except AppError as e:
        print(f"error [{e.code.value}] {e.message}" + (f"\nfix: {e.fix}" if e.fix else ""), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
