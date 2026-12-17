"""Reject numerical overflow at the model's representation boundaries."""

import numpy as np
import torch


def checked_float32(values, context):
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(values, dtype=np.float32)
    if not np.isfinite(converted).all():
        raise ValueError(f"Nonfinite float32 features: {context}")
    return converted


def checked_scores(scores, context):
    if not torch.isfinite(scores).all():
        raise ValueError(f"Nonfinite model scores during {context}")
    return scores


def checked_probabilities(probabilities, context):
    if not torch.isfinite(probabilities).all():
        raise ValueError(f"Nonfinite probabilities during {context}")
    return probabilities
