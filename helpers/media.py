"""Provider-neutral image discovery and prompt projection helpers."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from helpers import files, images
FILE_MARKER_PATTERN = re.compile(r"<<file:([^>\r\n]+)>>")
SUPPORTED_IMAGE_MIMES = frozenset(
    {"image/jpeg", "image/png", "image/gif", "image/webp"}
)


@dataclass(frozen=True)
class ImageRef:
    path: str
    mime_type: str
    sha256: str
    size: int
    ordinal: int

    @property
    def url(self) -> str:
        return f"file://{self.path}"

    @property
    def label(self) -> str:
        return Path(self.path).name or f"image-{self.ordinal}"


@dataclass
class MediaMessage:
    output_index: int
    message_id: str
    sequence: int
    text: str
    images: list[ImageRef]
    original_content: Any


def canonicalize_user_envelope(content: Any) -> dict[str, Any] | str | None:
    """Convert a new user envelope into durable native prompt content.

    Text and ordinary files become a plain string with ``<<file:path>>``
    markers. Messages containing supported images use Agent Zero's RawMessage
    shape because native multimodal blocks cannot be represented as text.
    """
    if isinstance(content, str):
        text, refs = content_text_and_images(content)
        if not refs:
            return None
        raw_content: list[dict[str, Any]] = []
        if text:
            raw_content.append({"type": "text", "text": text})
        raw_content.extend(image_part(ref) for ref in refs)
        preview = FILE_MARKER_PATTERN.sub("", content)
        preview = re.sub(r"\n{3,}", "\n\n", preview).strip()
        return {
            "raw_content": raw_content,
            "preview": preview or f"<{len(refs)} image attachment(s)>",
        }

    if not isinstance(content, Mapping):
        return None
    if "raw_content" in content:
        return None
    if "user_message" not in content and "user_intervention" not in content:
        return None

    preview_parts: list[str] = []
    system_message = content.get("system_message")
    if isinstance(system_message, (list, tuple)):
        preview_parts.extend(
            str(item).strip() for item in system_message if str(item).strip()
        )
    elif system_message:
        preview_parts.append(str(system_message).strip())

    attachments = content.get("attachments")
    has_attachments = isinstance(attachments, (list, tuple)) and bool(attachments)
    body = (
        content.get("user_intervention")
        if "user_intervention" in content
        else content.get("user_message")
    )
    body_text = str(body or "").strip()
    if body_text and not (has_attachments and body_text == "[No text content]"):
        preview_parts.append(body_text)

    image_parts: list[dict[str, Any]] = []
    attachment_lines: list[str] = []
    if isinstance(attachments, (list, tuple)):
        for ordinal, raw_path in enumerate(attachments, start=1):
            path = _absolute_local_path(str(raw_path or ""))
            ref = image_ref(path, ordinal=ordinal) if path else None
            if ref is None:
                if path:
                    attachment_lines.append(f"<<file:{path}>>")
                continue
            attachment_lines.append(
                f"[Attached image {len(image_parts) + 1} local path: {ref.path}]"
            )
            image_parts.append(image_part(ref))

    model_text_parts = [*preview_parts, *attachment_lines]
    model_text = "\n\n".join(part for part in model_text_parts if part).strip()
    if not image_parts:
        return model_text or None

    raw_content: list[dict[str, Any]] = []
    if model_text:
        raw_content.append({"type": "text", "text": model_text})
    raw_content.extend(image_parts)
    return {
        "raw_content": raw_content,
        "preview": "\n\n".join(preview_parts).strip()
        or f"<{len(image_parts)} image attachment(s)>",
    }


def discover_media_messages(outputs: list[dict[str, Any]]) -> list[MediaMessage]:
    messages: list[MediaMessage] = []
    for index, output in enumerate(outputs):
        if output.get("ai"):
            continue
        content = output.get("content")
        text, refs = content_text_and_images(content)
        if not refs:
            continue
        messages.append(
            MediaMessage(
                output_index=index,
                message_id=str(
                    output.get("id")
                    or output.get("sequence")
                    or f"output-{index}"
                ),
                sequence=_int(output.get("sequence"), index),
                text=text,
                images=refs,
                original_content=content,
            )
        )
    return messages


def content_text_and_images(content: Any) -> tuple[str, list[ImageRef]]:
    if isinstance(content, str):
        refs: list[ImageRef] = []
        selected_paths: set[str] = set()
        for ordinal, match in enumerate(FILE_MARKER_PATTERN.finditer(content), start=1):
            path = _absolute_local_path(match.group(1).strip())
            ref = image_ref(path, ordinal=ordinal) if path else None
            if ref is None:
                continue
            refs.append(ref)
            selected_paths.add(ref.path)
        text = _replace_image_markers(content, selected_paths)
        return text, refs

    if isinstance(content, Mapping) and "raw_content" in content:
        content = content.get("raw_content")

    if not isinstance(content, list):
        return str(content or ""), []

    texts: list[str] = []
    refs = []
    for item in content:
        if isinstance(item, str):
            if item.strip():
                texts.append(item.strip())
            continue
        if not isinstance(item, Mapping):
            continue
        item_type = str(item.get("type") or "")
        if item_type in {"text", "input_text"}:
            text = str(item.get("text") or "").strip()
            if text:
                texts.append(text)
            continue
        if item_type not in {"image_url", "input_image"}:
            continue
        payload = item.get("image_url")
        if payload is None:
            payload = item.get("url")
        url = payload.get("url") if isinstance(payload, Mapping) else payload
        path = _absolute_local_path(str(url or ""))
        ref = image_ref(path, ordinal=len(refs) + 1) if path else None
        if ref is not None:
            refs.append(ref)
    return "\n\n".join(texts).strip(), refs


def image_ref(path: str, *, ordinal: int) -> ImageRef | None:
    if not path or not os.path.isfile(path):
        return None
    try:
        mime_type = _detect_media_mime(path)
    except (FileNotFoundError, OSError):
        return None
    if mime_type not in SUPPORTED_IMAGE_MIMES:
        return None
    try:
        stat = os.stat(path)
        digest = file_sha256(path)
    except OSError:
        return None
    return ImageRef(
        path=path,
        mime_type=mime_type,
        sha256=digest,
        size=int(stat.st_size),
        ordinal=ordinal,
    )


def image_part(ref: ImageRef) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": ref.url,
            "media_type": ref.mime_type,
        },
    }


def native_content(
    media: MediaMessage,
    *,
    selected_images: set[tuple[str, int, str]],
) -> list[dict[str, Any]] | str:
    parts: list[dict[str, Any]] = []
    text = media.text.strip()
    if text:
        parts.append({"type": "text", "text": text})
    omitted = 0
    for ref in media.images:
        if (media.message_id, ref.ordinal, ref.sha256) in selected_images:
            parts.append(image_part(ref))
        else:
            omitted += 1
    if omitted:
        note = f"[{omitted} older image attachment(s) omitted by the active model's image limit.]"
        if parts and parts[0].get("type") == "text":
            parts[0]["text"] = f"{parts[0]['text']}\n\n{note}"
        else:
            parts.insert(0, {"type": "text", "text": note})
    return parts or media.text


def text_only_content(
    media: MediaMessage,
    analysis_blocks: list[str],
    *,
    missing_analysis: bool,
) -> str:
    text = media.text.strip()
    chunks = [text] if text else []
    chunks.extend(block for block in analysis_blocks if block)
    if missing_analysis:
        chunks.append(
            "[Vision Router: this image could not be supplied to the active "
            "text-only model, and no cached visual analysis was available.]"
        )
    return "\n\n".join(chunks).strip()


def file_sha256(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _detect_media_mime(path: str) -> str:
    """Identify supported images from bytes, with extension as fallback."""

    try:
        with open(path, "rb") as handle:
            head = handle.read(16)
    except OSError:
        return ""
    if head.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if head.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if head.startswith(b"RIFF") and head[8:12] == b"WEBP":
        return "image/webp"
    return mimetypes.guess_type(path)[0] or ""


def _absolute_local_path(value: str) -> str:
    value = str(value or "").strip()
    if not value:
        return ""
    try:
        if images.is_local_ref(value):
            return _agent_visible_path(str(images.resolve_ref(value)))
    except (FileNotFoundError, ValueError, OSError):
        pass
    if value.startswith("file://"):
        value = value[7:]
    try:
        return _agent_visible_path(files.get_abs_path(value))
    except Exception:
        return ""


def _agent_visible_path(path: str) -> str:
    """Present user files through an optional deployment-level home alias."""

    normalized = str(path or "")
    user_dir = str(files.get_abs_path("usr")).rstrip("/")
    presented_dir = str(os.environ.get("AGENT_HOME") or user_dir).rstrip("/")
    if normalized == user_dir:
        return presented_dir
    if normalized.startswith(user_dir + "/"):
        return presented_dir + normalized[len(user_dir):]
    return normalized


def _replace_image_markers(content: str, selected_paths: set[str]) -> str:
    def replace(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        path = _absolute_local_path(raw)
        if path not in selected_paths:
            return match.group(0)
        return f"[Attached image local path: {path}]"

    cleaned = FILE_MARKER_PATTERN.sub(replace, content)
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
