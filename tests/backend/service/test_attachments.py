"""What a turn may attach: judged by the bytes, not by the name.

A PDF is refused for now — only one of the three agent CLIs can read one,
so accepting it would make the model depend on whose key ran the turn.
"""
from __future__ import annotations

import base64

import pytest
from fastapi import HTTPException

from backend.service.attachments import UploadedFile, collect

_PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32
_PDF = b"%PDF-1.7\n" + b"0" * 32


def _upload(name: str, data: bytes) -> UploadedFile:
    return UploadedFile(name=name, data=base64.b64encode(data).decode())


def test_an_image_is_kept_and_a_pdf_is_refused_by_its_bytes():
    (image,) = collect([_upload("Diagram.PNG", _PNG)], [])
    assert image.name == "Diagram.png" and image.data == _PNG

    # named as an image, and still refused — the bytes decide
    with pytest.raises(HTTPException) as refusal:
        collect([_upload("paper.png", _PDF)], [])
    assert "PDF is not supported yet" in refusal.value.detail
