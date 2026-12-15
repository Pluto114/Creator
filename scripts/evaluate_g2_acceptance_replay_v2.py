"""Bind the unchanged acceptance evaluator to the v2 source-inventory runner."""

import evaluate_g2_acceptance_replay as evaluation
import run_g2_acceptance_replay_v2 as runner

evaluation.runner = runner
evaluation.ROOT, evaluation.RUN = runner.ROOT, runner.RUN


if __name__ == "__main__":
    evaluation.evaluate()
