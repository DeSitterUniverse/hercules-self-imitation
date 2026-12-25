"""Optional DirectML deployment of the CNN, temporal policy and V1 search."""

import io
import threading
import warnings
from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from .temporal import HISTORY
from .world_model import plan, rgb


class Graph(nn.Module):
    """A single decision with explicit per-controller inputs and no persistent state."""

    def __init__(self, policy):
        super().__init__()
        self.cnn = policy.network
        self.temporal = policy.head
        self.planner = policy.planner
        self.lookahead = policy.lookahead
        if self.temporal is not None:
            self.scale = policy.scale
        if self.planner is not None:
            self.weights = policy.weights

    def forward(self, stack, earlier=None, cold=None, image=None, previous=None):
        current, scores = self.cnn(stack)
        if self.temporal is None:
            return current, scores
        # Match temporal.advance at the very first view. During a takeover
        # the input history advances even though the last move stays unknown.
        earlier = torch.where(cold, current[:, None, :], earlier)
        scores = scores + self.scale * self.temporal(earlier)
        if self.planner is None:
            return current, scores
        memory = torch.cat((earlier, current[:, None, :]), dim=1)
        state = self.planner.represent(image, memory, previous)
        selected, candidates = plan(
            self.planner, state, scores, self.weights, lookahead=self.lookahead
        )
        return current, scores, selected, candidates


def export(graph):
    stream = io.BytesIO()
    inputs = dict(stack=torch.zeros(1, 3, 48, 64, dtype=torch.uint8))
    outputs = ["features", "scores"]
    if graph.temporal is not None:
        inputs.update(
            earlier=torch.zeros(1, HISTORY, 128), cold=torch.ones(1, 1, 1, dtype=torch.bool)
        )
    if graph.planner is not None:
        inputs.update(
            image=torch.zeros(1, 72, 96, 3, dtype=torch.uint8), previous=torch.tensor([-1])
        )
        outputs.extend(("selected", "candidates"))
    with torch.no_grad(), warnings.catch_warnings():
        warnings.simplefilter("ignore", torch.jit.TracerWarning)
        # This graph always has one observation and a fixed history length.
        warnings.filterwarnings(
            "ignore", message="Exporting a model to ONNX with a batch_size.*GRU"
        )
        torch.onnx.export(
            graph,
            tuple(inputs.values()),
            stream,
            opset_version=18,
            dynamo=False,
            input_names=list(inputs),
            output_names=outputs,
        )
    return stream.getvalue()


class DirectML:
    def __init__(self, policy, *, profile=None):
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise RuntimeError(
                "Install the Windows GPU extra with uv sync --frozen --extra gpu"
            ) from e
        if "DmlExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("DirectML execution provider unavailable")
        adapters = [
            d.device.metadata
            for d in ort.get_ep_devices()
            if d.ep_name == "DmlExecutionProvider"
            and d.device.metadata.get("DxgiAdapterNumber") == "0"
        ]
        if not adapters:
            raise RuntimeError("No DirectML adapter at device 0")
        options = ort.SessionOptions()
        options.enable_mem_pattern = False
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        if profile:
            options.enable_profiling = True
            options.profile_file_prefix = str(profile)
        self.session = ort.InferenceSession(
            export(Graph(policy).eval()),
            sess_options=options,
            providers=[("DmlExecutionProvider", {"device_id": 0})],
        )
        if self.session.get_providers()[0] != "DmlExecutionProvider":
            raise RuntimeError("ONNX Runtime did not select DirectML")
        self.session.disable_fallback()
        self.info = dict(
            provider="DmlExecutionProvider",
            device=adapters[0]["Description"],
            version=ort.__version__,
            cpu_fallback=False,
        )
        self.lookahead = policy.lookahead
        self.temporal = policy.head is not None
        self.planning = policy.planner is not None

    def predict(self, stack, history, image, previous):
        inputs = dict(stack=stack)
        if self.temporal:
            earlier = (
                np.zeros((1, HISTORY, 128), dtype=np.float32)
                if history is None
                else history[:, 1:].numpy()
            )
            inputs.update(earlier=earlier, cold=np.array([[[history is None]]]))
        if self.planning:
            inputs.update(image=rgb(image)[None], previous=np.array([previous], dtype=np.int64))
        # Separate sessions on this adapter can share a DirectML command queue.
        # Serialize submission and session construction across worker threads.
        with _device_lock:
            current, scores, *result = self.session.run(None, inputs)
        selected, candidates = (int(result[0].item()), result[1][0]) if result else (None, None)
        return torch.from_numpy(current), torch.from_numpy(scores), selected, candidates


# Keep the common models compiled across handoffs, without retaining their histories.
_device_lock = threading.Lock()
_cache = OrderedDict()


def shared_session(policy):
    key = (policy.fingerprint, policy.lookahead)
    with _device_lock:
        if key not in _cache:
            _cache[key] = DirectML(policy)
            if len(_cache) > 4:
                _cache.popitem(last=False)
        _cache.move_to_end(key)
        return _cache[key]
