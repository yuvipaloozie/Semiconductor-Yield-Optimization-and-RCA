"""Regenerate the evaluation, figures and README from the project root."""
from src.evaluation import run
from src.reporting import publish


if __name__ == '__main__':
    metrics, _ = run()
    publish(metrics)
    for policy in ['alarm', 'fixed']:
        print(policy, metrics[policy])
