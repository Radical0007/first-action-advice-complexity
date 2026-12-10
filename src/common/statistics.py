"""Controller summaries; errors are dimensionless fractions."""
import numpy as np


def rates(array):
    return {"mean_error": float(np.mean(array)), "p95_error": float(np.quantile(array, .95)),
            "max_error": float(np.max(array)), "within_1pct": float(np.mean(array <= .01 + 1e-12)),
            "within_2pct": float(np.mean(array <= .02 + 1e-12))}
