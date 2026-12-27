"""Predictive models of nested records, on Burn: Arrow data in, predictions out.

Declare a record with fields and branches, train on an ``rf.Data``, and predict or serve. The runtime
is Rust, and so is every data module and data type.
"""

from relflow import leaves, presets
from relflow.data import Data
from relflow.fields import Branch, Index, Leaf
from relflow.leaves import *
from relflow.model import Model, load
from relflow.mutate import Node, NodeAttribute, NodePredicate, NodeSelector, get, predicate
from relflow.native import __version__
from relflow.presets import Preset
from relflow.process import Processor, postprocess, preprocess
from relflow.profile import Profile
from relflow.seeds import seed
from relflow.serve import Server
from relflow.tasks import contrast, forecast, reconstruct
from relflow.training import AdamW, Callback, Checkpoint, adamw

__all__ = [
    "AdamW",
    "Branch",
    "Callback",
    "Checkpoint",
    "Data",
    "Index",
    "Leaf",
    "Model",
    "Node",
    "NodeAttribute",
    "NodePredicate",
    "NodeSelector",
    "Preset",
    "Processor",
    "Profile",
    "Server",
    "__version__",
    "adamw",
    "contrast",
    "forecast",
    "get",
    "load",
    "postprocess",
    "predicate",
    "preprocess",
    "presets",
    "reconstruct",
    "seed",
]
__all__ += leaves.__all__
