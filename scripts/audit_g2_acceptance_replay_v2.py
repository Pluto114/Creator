"""Bind the unchanged exact comparator CLI to the v2 source-inventory runner."""

import audit_g2_acceptance_replay as audit
import run_g2_acceptance_replay_v2 as runner

audit.runner = runner


if __name__ == "__main__":
    raise SystemExit(audit.main())
