"""The layers a deployment pulls (`backend.release_layers`): the deploy's
pre-roll check passes only when every one of them has an index for the
engine being rolled, and the boot-time pull of an unpublished layer stays a
warning (it must never crash-loop a machine) — the deploy, not the machine,
is where an unpublished release is refused."""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from backend import release_artifacts, release_layers
from backend.release_layers import LAYERS, check

# Supabase Storage's answer for a missing object (see test_release_artifacts).
SUPABASE_MISSING = (
    400, b'{"statusCode":"404","error":"not_found",'
         b'"message":"Object not found","code":"NoSuchKey"}')
ENGINE = "e" * 16


@pytest.fixture
def supabase(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "https://s")
    monkeypatch.setenv("SUPABASE_SERVICE_ROLE_KEY", "k")
    monkeypatch.setattr(release_layers, "cache_engine_version", lambda: ENGINE)
    return monkeypatch


def _index_for(published: set) -> object:
    """A `request` answering an index for the prefixes in `published` and
    Supabase's missing-object error for everything else."""
    def request(url, key, timeout):
        prefix = url.split(f"/{release_artifacts.bucket()}/")[1].split("/")[0]
        if prefix not in published:
            raise urllib.error.HTTPError(url, SUPABASE_MISSING[0], "x", {},
                                         io.BytesIO(SUPABASE_MISSING[1]))
        body = json.dumps({"schema": 1, "engine_version": ENGINE, "artifacts": [
            {"path": f"{prefix}/{ENGINE}/{'a' * 64}.tar.gz", "sha256": "a" * 64}]}).encode()
        return io.BytesIO(body)
    return request


def test_a_release_with_every_layer_published_is_rolled(supabase, capsys):
    supabase.setattr(release_layers, "request",
                     _index_for({layer.prefix for layer in LAYERS}))
    assert check(timeout=1) == 0
    out = capsys.readouterr()
    for layer in LAYERS:
        assert f"{layer.label}: {layer.prefix}/{ENGINE}" in out.out
    assert out.err == ""


@pytest.mark.parametrize("missing", [layer.prefix for layer in LAYERS])
def test_one_unpublished_layer_refuses_the_roll_and_names_it(supabase, capsys, missing):
    """A layer with no artifact is recomputed on request — the public
    Gallery and Scaling answered 503 for hours after one shipped
    unpublished — so the deploy keeps what serves instead of rolling."""
    supabase.setattr(release_layers, "request", _index_for(
        {layer.prefix for layer in LAYERS} - {missing}))
    assert check(timeout=1) == 1
    [label] = [layer.label for layer in LAYERS if layer.prefix == missing]
    err = capsys.readouterr().err
    assert f"{label}: NONE PUBLISHED for engine {ENGINE}" in err
    assert f"would start cold on {label}" in err


def test_without_supabase_the_check_cannot_pass(supabase):
    """Unreadable indexes are not an answer: a check that cannot read them
    must not report everything published."""
    supabase.delenv("SUPABASE_SERVICE_ROLE_KEY")
    with pytest.raises(RuntimeError, match="not configured"):
        check(timeout=1)
