import runpy
import sys

import pytest
import torch

from src.device_utils import resolve_device


@pytest.mark.parametrize("cuda,mps,expected", [
    (False, False, "cpu"),
    (False, True, "mps"),
    (True, True, "cuda:0"),
])
def test_auto_selection(monkeypatch, cuda, mps, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"


def test_explicit_device_errors(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("cuda:1") == "cuda:1"
    with pytest.raises(ValueError):
        resolve_device("cuda:2")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(RuntimeError):
        resolve_device("mps")


@pytest.mark.parametrize("entry", ["run_anomalydino", "run_anomalydino_batched"])
@pytest.mark.parametrize("device", ["cpu", "mps", "cuda:1"])
def test_entry_device(monkeypatch, entry, device):
    # Stop before loading weights. Exercise both CLIs even on a CPU-only host.
    class ModelRequested(Exception):
        pass

    def fake_model(name, selected, **kwargs):
        assert selected == device
        raise ModelRequested

    calls = []
    monkeypatch.setattr(sys, "argv", [entry, "--device", device])
    monkeypatch.setattr("src.backbones.get_model", fake_model)
    monkeypatch.setattr("src.utils.limit_cpu_threads", lambda n: None)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "set_device", calls.append)
    with pytest.raises(ModelRequested):
        runpy.run_module(entry, run_name="__main__")
    assert calls == ([device] if device.startswith("cuda") else [])
