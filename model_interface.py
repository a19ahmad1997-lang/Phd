"""
Placeholder interface for a future validated model.
No inference is implemented; do not substitute heuristic scores for clinical predictions.
"""
from dataclasses import dataclass
from typing import Optional

@dataclass
class FramePrediction:
    frame_index: int
    mitral_valve_mask: Optional[object] = None
    aortic_valve_mask: Optional[object] = None
    mr_jet_mask: Optional[object] = None
    ar_jet_mask: Optional[object] = None
    uncertainty: Optional[float] = None

class RHDModelNotConfigured(RuntimeError):
    pass

def load_model(checkpoint_path: str):
    raise RHDModelNotConfigured(
        "No validated model checkpoint is included. Train and externally validate a model first."
    )

def predict_cine(model, frames):
    raise RHDModelNotConfigured(
        "Inference is disabled until a validated model and preprocessing pipeline are supplied."
    )
