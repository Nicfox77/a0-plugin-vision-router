"""Persist inbound text, file markers, and images in model-native shapes."""

from __future__ import annotations

from helpers.extension import Extension
from usr.plugins.vision_router.helpers.media import canonicalize_user_envelope


class CanonicalizeUserContent(Extension):
    def execute(
        self,
        content_data: dict | None = None,
        ai: bool = False,
        **kwargs,
    ):
        if self.agent is None or ai or not isinstance(content_data, dict):
            return
        canonical = canonicalize_user_envelope(content_data.get("content"))
        if canonical is not None:
            content_data["content"] = canonical
