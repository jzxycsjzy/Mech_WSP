import json
import socket
import threading

import pytest
import torch
from safetensors.torch import load_file

from lrp_editing.vllm_client import VllmClient, receive_message, send_message


def connected_client(tmp_path, monkeypatch, response):
    monkeypatch.setattr("lrp_editing.vllm_client.APPROVED_ROOT", tmp_path)
    client = VllmClient("python", tmp_path / "worker", {"model": str(tmp_path / "model")})
    local, remote = socket.socketpair()
    local.settimeout(1)
    client._socket = local
    client._stream = local.makefile("rwb")
    requests = []

    def server():
        with remote, remote.makefile("rwb") as stream:
            request = receive_message(stream)
            requests.append(request)
            send_message(stream, response(request))

    thread = threading.Thread(target=server)
    thread.start()
    return client, requests, thread


def test_client_sends_ordered_token_batches_without_text_roundtrip(tmp_path, monkeypatch):
    client, requests, thread = connected_client(
        tmp_path, monkeypatch,
        lambda req: {"ok": True, "result": [{"token_ids": [9], "finish_reason": "eos"}]},
    )
    try:
        assert client.generate([[2, 3]], 4, [9]) == [{"token_ids": [9], "finish_reason": "eos"}]
        thread.join(2)
        assert requests[0]["prompt_token_ids"] == [[2, 3]]
        assert requests[0]["max_new_tokens"] == 4
    finally:
        client.close()


def test_sync_transmits_atomic_cpu_snapshot_and_waits_for_matching_ack(tmp_path, monkeypatch):
    def respond(request):
        assert load_file(request["path"])["weight"].tolist() == [1, 2]
        return {"ok": True, "result": {"sha256": request["sha256"], "verified_tensors": 1}}

    client, requests, thread = connected_client(tmp_path, monkeypatch, respond)
    try:
        result = client.sync_weights({"weight": torch.tensor([1, 2], dtype=torch.float32)})
        thread.join(2)
        assert result["sha256"] == requests[0]["sha256"]
        assert not list(client.work_dir.glob("*.tmp"))
    finally:
        client.close()


def test_worker_failure_is_fatal_and_never_retried(tmp_path, monkeypatch):
    client, _, thread = connected_client(
        tmp_path, monkeypatch, lambda req: {"ok": False, "error": "weight verification failed"},
    )
    with pytest.raises(RuntimeError, match="weight verification failed"):
        client.generate([[1]], 1, [9])
    thread.join(2)
    with pytest.raises(RuntimeError, match="closed"):
        client.generate([[1]], 1, [9])


def test_mismatched_sync_ack_is_rejected(tmp_path, monkeypatch):
    client, _, thread = connected_client(
        tmp_path, monkeypatch,
        lambda req: {"ok": True, "result": {"sha256": "wrong", "verified_tensors": 1}},
    )
    with pytest.raises(RuntimeError, match="acknowledgement"):
        client.sync_weights({"weight": torch.ones(2)})
    thread.join(2)


def test_transport_rejects_non_object_messages():
    import io

    with pytest.raises(RuntimeError, match="object"):
        receive_message(io.BytesIO(json.dumps([1]).encode() + b"\n"))
