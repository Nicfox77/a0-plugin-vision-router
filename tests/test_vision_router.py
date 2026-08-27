from __future__ import annotations

import asyncio
from types import SimpleNamespace

from usr.plugins.vision_router.helpers.cache import VisionCache
from usr.plugins.vision_router.helpers.media import (
    canonicalize_user_envelope,
    content_text_and_images,
)


class FakeContext:
    def __init__(self, context_id: str = "session-1"):
        self.id = context_id
        self.data = {}

    def get_data(self, key, recursive=False):
        del recursive
        return self.data.get(key)

    def set_data(self, key, value):
        self.data[key] = value


class FakeAgent:
    def __init__(self, context_id: str = "session-1"):
        self.context = FakeContext(context_id)
        self.data = {}
        self.config = SimpleNamespace(profile="developer")
        self.history = SimpleNamespace(_embed_limit_override=None)
        self.rate_limiter_callback = None


def write_png(path):
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + b"image-data")
    return path


def output_for(image, *, message_id="u1", text="What is shown?"):
    return [
        {
            "ai": False,
            "id": message_id,
            "sequence": 1,
            "content": f"{text}\n\n<<file:{image}>>",
        }
    ]


def loop_data(outputs):
    return SimpleNamespace(history_output=outputs)


def router_config(**overrides):
    from usr.plugins.vision_router.helpers.router import DEFAULTS

    return {**DEFAULTS, **overrides}


def fake_result(text="A red status light is visible."):
    return SimpleNamespace(
        response=text,
        reasoning="",
        usage={
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "total_tokens": 125,
            "prompt_tokens_details": {"cached_tokens": 20},
        },
        provider_model_key="minimax/MiniMax-M3",
        duration_ms=321,
    )


def test_analysis_token_budget_defaults_high_and_allows_ui_max(monkeypatch):
    from usr.plugins.vision_router.helpers import router

    monkeypatch.setattr(
        router.plugins,
        "get_plugin_config",
        lambda *_args, **_kwargs: {},
    )
    assert router.plugin_config(FakeAgent())["analysis_max_tokens"] == 32768

    monkeypatch.setattr(
        router.plugins,
        "get_plugin_config",
        lambda *_args, **_kwargs: {"analysis_max_tokens": 65536},
    )
    assert router.plugin_config(FakeAgent())["analysis_max_tokens"] == 65536


def test_analysis_cache_key_includes_token_budget():
    from usr.plugins.vision_router.helpers import router

    common = {
        "kind": "initial",
        "model_key": "minimax/MiniMax-M3",
        "images": [],
        "prompt_hash": "prompt",
    }
    assert router._cache_key(**common, max_tokens=32768) != router._cache_key(
        **common,
        max_tokens=65536,
    )


def test_text_only_model_gets_vision_load_bridge_instruction(monkeypatch):
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {
            "provider": "zai_coding",
            "name": "glm-5.2",
            "vision": False,
        },
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
            "primary",
            "zai_coding/glm-5.2",
        ),
    )

    prompt = router.system_instruction(agent)

    assert "active model does not have native vision" in prompt
    assert "`vision_load`" in prompt
    assert "absolute path or ephemeral image reference" in prompt
    assert "Do not call it again for an image already attached" in prompt
    assert "VISION FALLBACK OBSERVATION" in prompt


def test_native_model_does_not_get_duplicate_vision_load_instruction(
    monkeypatch,
):
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {
            "provider": "minimax",
            "name": "MiniMax-M3",
            "vision": True,
        },
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {"provider": "minimax", "name": "MiniMax-M3", "vision": True},
            "primary",
            "minimax/MiniMax-M3",
        ),
    )

    prompt = router.system_instruction(agent)

    assert "Image handling is capability-routed automatically" in prompt
    assert "active model does not have native vision" not in prompt
    assert "`vision_load`" not in prompt


def test_canonicalizes_user_images_independent_of_active_model(tmp_path):
    image = write_png(tmp_path / "screen.png")
    content = {
        "system_message": [],
        "user_message": "Please inspect this.",
        "attachments": [str(image), str(tmp_path / "missing.pdf")],
    }

    canonical = canonicalize_user_envelope(content)

    assert canonical is not None
    assert canonical["preview"] == "Please inspect this."
    text = canonical["raw_content"][0]["text"]
    assert "Attached image 1 local path" in text
    assert f"<<file:{tmp_path / 'missing.pdf'}>>" in text
    assert canonical["raw_content"][1] == {
        "type": "image_url",
        "image_url": {
            "url": f"file://{image}",
            "media_type": "image/png",
        },
    }


def test_canonicalizes_plain_user_envelope_to_string():
    canonical = canonicalize_user_envelope(
        {
            "system_message": [],
            "user_message": "Just plain text.",
            "attachments": [],
        }
    )

    assert canonical == "Just plain text."


def test_canonicalizes_document_attachment_to_file_marker(tmp_path):
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4\n")

    canonical = canonicalize_user_envelope(
        {
            "system_message": [],
            "user_message": "Summarize this.",
            "attachments": [str(document)],
        }
    )

    assert canonical == f"Summarize this.\n\n<<file:{document}>>"


def test_attachment_only_drops_empty_text_placeholder(tmp_path):
    document = tmp_path / "report.pdf"
    document.write_bytes(b"%PDF-1.4\n")

    canonical = canonicalize_user_envelope(
        {
            "user_message": "[No text content]",
            "attachments": [str(document)],
        }
    )

    assert canonical == f"<<file:{document}>>"


def test_canonicalizes_user_volume_path_to_stock_agent_zero_path(monkeypatch):
    monkeypatch.delenv("AGENT_HOME", raising=False)
    canonical = canonicalize_user_envelope(
        {
            "user_message": "Read this.",
            "attachments": ["/a0/usr/uploads/report.pdf"],
        }
    )

    assert canonical == "Read this.\n\n<<file:/a0/usr/uploads/report.pdf>>"


def test_canonicalizes_user_volume_path_to_configured_agent_home(monkeypatch):
    monkeypatch.setenv("AGENT_HOME", "/home/developer")
    canonical = canonicalize_user_envelope(
        {
            "user_message": "Read this.",
            "attachments": ["/a0/usr/uploads/report.pdf"],
        }
    )

    assert canonical == "Read this.\n\n<<file:/home/developer/uploads/report.pdf>>"


def test_canonicalizes_after_database_history_simplifies_envelope(tmp_path):
    image = write_png(tmp_path / "screen.png")
    content = f"Please inspect this.\n\n<<file:{image}>>"

    canonical = canonicalize_user_envelope(content)

    assert canonical is not None
    assert canonical["preview"] == "Please inspect this."
    assert canonical["raw_content"][0]["text"].startswith(
        "Please inspect this."
    )
    assert canonical["raw_content"][1]["image_url"]["url"] == f"file://{image}"


def test_reads_persisted_image_blocks(tmp_path):
    image = write_png(tmp_path / "screen.png")
    text, refs = content_text_and_images(
        [
            {"type": "text", "text": "Inspect"},
            {
                "type": "image_url",
                "image_url": {
                    "url": f"file://{image}",
                    "media_type": "image/png",
                },
            },
        ]
    )
    assert text == "Inspect"
    assert len(refs) == 1
    assert refs[0].path == str(image)


def test_native_model_receives_original_image_without_fallback(
    monkeypatch, tmp_path
):
    from usr.plugins.vision_router.helpers import router

    image = write_png(tmp_path / "screen.png")
    data = loop_data(output_for(image))
    agent = FakeAgent()
    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {"provider": "minimax", "name": "MiniMax-M3", "vision": True, "max_embeds": 10},
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {
                "provider": "minimax",
                "name": "MiniMax-M3",
                "vision": True,
                "max_embeds": 10,
            },
            "primary",
            "minimax/MiniMax-M3",
        ),
    )

    async def should_not_run(*args, **kwargs):
        raise AssertionError("fallback should not run for native vision")

    monkeypatch.setattr(router, "_project_fallback", should_not_run)
    asyncio.run(router.route_prompt_history(agent, data))

    assert data.history_output[0]["content"][-1]["type"] == "image_url"
    assert data.history_output[0]["content"][-1]["image_url"]["url"] == f"file://{image}"


def test_post_rotation_swap_routes_through_fallback(monkeypatch, tmp_path):
    from usr.plugins.vision_router.helpers import router

    monkeypatch.setenv(
        "VISION_ROUTER_CACHE_PATH", str(tmp_path / "vision.sqlite3")
    )
    image = write_png(tmp_path / "screen.png")
    agent = FakeAgent()
    agent.config.profile = "agent0"

    monkeypatch.setattr(
        router.plugins, "get_plugin_config", lambda *_a, **_kw: {}
    )
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {
            "provider": "minimax",
            "name": "MiniMax-M3",
            "vision": True,
        },
    )

    import usr.plugins.llm_transport.helpers.model_rotation as rotation

    monkeypatch.setattr(
        rotation, "get_chain", lambda _profile: ["minimax", "z.ai"]
    )
    monkeypatch.setattr(
        rotation,
        "is_in_cooldown",
        lambda preset: True if preset == "minimax" else False,
    )

    def resolve(name):
        if name == "z.ai":
            return {
                "name": "z.ai",
                "chat": {
                    "provider": "zai_coding",
                    "name": "glm-5.3",
                    "vision": False,
                },
            }
        return None

    monkeypatch.setattr(rotation, "resolve_preset", resolve)

    def native_should_not_run(*args, **kwargs):
        raise AssertionError(
            "native should not run when rotated to non-vision"
        )

    monkeypatch.setattr(router, "_project_native", native_should_not_run)

    calls = []

    async def call(*args, **kwargs):
        calls.append((args, kwargs))
        return fake_result()

    monkeypatch.setattr(router, "_call_vision_model", call)

    data = loop_data(output_for(image))
    asyncio.run(router.route_prompt_history(agent, data))

    assert len(calls) == 1
    rendered = str(data.history_output[0]["content"])
    assert "BEGIN VISION FALLBACK OBSERVATION" in rendered
    assert "image_url" not in rendered


def test_effective_chat_config_returns_primary_when_chain_unavailable(
    monkeypatch, tmp_path
):
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    agent.config.profile = "agent0"

    monkeypatch.setattr(
        router.plugins, "get_plugin_config", lambda *_a, **_kw: {}
    )
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {
            "provider": "minimax",
            "name": "MiniMax-M3",
            "vision": True,
        },
    )

    import builtins

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if "llm_transport" in name:
            raise ImportError("simulated missing llm_transport")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    cfg, source, primary_key = router._effective_chat_config(agent)
    assert cfg.get("provider") == "minimax"
    assert cfg.get("name") == "MiniMax-M3"
    assert cfg.get("vision") is True
    assert source == "primary"
    assert primary_key == "minimax/MiniMax-M3"


def test_fallback_processes_once_then_reuses_durable_cache(
    monkeypatch, tmp_path
):
    from usr.plugins.vision_router.helpers import router

    cache_path = tmp_path / "vision.sqlite3"
    monkeypatch.setenv("VISION_ROUTER_CACHE_PATH", str(cache_path))
    image = write_png(tmp_path / "screen.png")
    agent = FakeAgent()
    calls = []

    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
            "primary",
            "zai_coding/glm-5.2",
        ),
    )

    async def call(*args, **kwargs):
        calls.append((args, kwargs))
        return fake_result()

    monkeypatch.setattr(router, "_call_vision_model", call)

    first = loop_data(output_for(image))
    asyncio.run(router.route_prompt_history(agent, first))
    second = loop_data(output_for(image))
    asyncio.run(router.route_prompt_history(agent, second))

    assert len(calls) == 1
    assert "BEGIN VISION FALLBACK OBSERVATION" in first.history_output[0]["content"]
    assert "A red status light is visible." in second.history_output[0]["content"]
    assert "image_url" not in str(second.history_output[0]["content"])
    stats = VisionCache(cache_path).stats()
    assert stats["analyses"] == 1
    assert stats["message_links"] == 1
    assert agent.context.data["_vision_router_usage"]["fallback_calls"] == 1
    assert agent.context.data["_vision_router_usage"]["analysis_cache_hits"] == 1
    assert (
        agent.context.data["_token_usage_by_model"]["minimax/MiniMax-M3"][
            "total_tokens"
        ]
        == 125
    )


def test_switching_to_native_vision_uses_original_after_cached_fallback(
    monkeypatch, tmp_path
):
    from usr.plugins.vision_router.helpers import router

    monkeypatch.setenv(
        "VISION_ROUTER_CACHE_PATH", str(tmp_path / "vision.sqlite3")
    )
    image = write_png(tmp_path / "screen.png")
    agent = FakeAgent()
    vision = {"enabled": False}
    calls = 0

    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {
            "provider": "minimax" if vision["enabled"] else "zai_coding",
            "name": "MiniMax-M3" if vision["enabled"] else "glm-5.2",
            "vision": vision["enabled"],
            "max_embeds": 10,
        },
    )

    def effective(_agent):
        cfg = {
            "provider": "minimax" if vision["enabled"] else "zai_coding",
            "name": "MiniMax-M3" if vision["enabled"] else "glm-5.2",
            "vision": vision["enabled"],
            "max_embeds": 10,
        }
        provider = cfg["provider"]
        name = cfg["name"]
        return cfg, "primary", f"{provider}/{name}"

    monkeypatch.setattr(router, "_effective_chat_config", effective)

    async def call(*args, **kwargs):
        nonlocal calls
        calls += 1
        return fake_result()

    monkeypatch.setattr(router, "_call_vision_model", call)
    asyncio.run(router.route_prompt_history(agent, loop_data(output_for(image))))
    vision["enabled"] = True
    native = loop_data(output_for(image))
    asyncio.run(router.route_prompt_history(agent, native))

    assert calls == 1
    assert native.history_output[0]["content"][-1]["type"] == "image_url"


def test_visual_followup_gets_one_targeted_reanalysis(monkeypatch, tmp_path):
    from usr.plugins.vision_router.helpers import router

    monkeypatch.setenv(
        "VISION_ROUTER_CACHE_PATH", str(tmp_path / "vision.sqlite3")
    )
    image = write_png(tmp_path / "screen.png")
    agent = FakeAgent()
    calls = []
    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
            "primary",
            "zai_coding/glm-5.2",
        ),
    )

    async def call(*args, **kwargs):
        calls.append(kwargs["request"].kind)
        return fake_result(
            "The upper-right corner contains the label READY."
        )

    monkeypatch.setattr(router, "_call_vision_model", call)
    asyncio.run(router.route_prompt_history(agent, loop_data(output_for(image))))

    history = [
        *output_for(image),
        {"ai": True, "id": "a1", "sequence": 2, "content": "Initial answer"},
        {
            "ai": False,
            "id": "u2",
            "sequence": 3,
            "content": "Can you read the label in the upper-right corner?",
        },
    ]
    first_followup = loop_data(history)
    asyncio.run(router.route_prompt_history(agent, first_followup))
    repeated_followup = loop_data(history)
    asyncio.run(router.route_prompt_history(agent, repeated_followup))

    assert calls == ["initial", "followup"]
    assert "READY" in first_followup.history_output[-1]["content"]
    assert "READY" in repeated_followup.history_output[-1]["content"]


def test_fallback_failure_is_visible_and_never_claims_image_access(
    monkeypatch, tmp_path
):
    from usr.plugins.vision_router.helpers import router

    monkeypatch.setenv(
        "VISION_ROUTER_CACHE_PATH", str(tmp_path / "vision.sqlite3")
    )
    image = write_png(tmp_path / "screen.png")
    agent = FakeAgent()
    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    monkeypatch.setattr(
        router,
        "get_chat_model_config",
        lambda _agent: {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
    )
    monkeypatch.setattr(
        router,
        "_effective_chat_config",
        lambda _agent: (
            {"provider": "zai_coding", "name": "glm-5.2", "vision": False},
            "primary",
            "zai_coding/glm-5.2",
        ),
    )

    async def call(*args, **kwargs):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(router, "_call_vision_model", call)
    data = loop_data(output_for(image))
    asyncio.run(router.route_prompt_history(agent, data))

    assert "Vision Router error" in data.history_output[0]["content"]
    assert "provider unavailable" in data.history_output[0]["content"]
    assert "image_url" not in str(data.history_output[0]["content"])
    assert agent.context.data["_vision_router_usage"]["fallback_failures"] == 1


def test_history_media_override_is_always_restorable(monkeypatch):
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())
    router.preserve_history_media(agent)
    assert agent.history._embed_limit_override == -1
    router.restore_history_media(agent)
    assert agent.history._embed_limit_override is None


def test_history_media_override_respects_provider_recovery(monkeypatch):
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    agent.history._embed_limit_override = 0
    monkeypatch.setattr(router, "plugin_config", lambda _agent: router_config())

    router.preserve_history_media(agent)

    assert agent.history._embed_limit_override == 0
    assert router.RESTORE_STATE_KEY not in agent.data


def test_tool_result_is_not_treated_as_latest_user_turn():
    from usr.plugins.vision_router.helpers import router

    outputs = [
        {
            "ai": False,
            "id": "u1",
            "metadata": {"temporal_role": "user"},
            "content": "Please inspect the image.",
        },
        {
            "ai": True,
            "id": "a1",
            "content": {"raw_content": "", "native_tool_calls": []},
        },
        {
            "ai": False,
            "id": "t1",
            "content": {
                "tool_name": "read_file",
                "tool_call_id": "call-1",
                "tool_result": "contents",
            },
        },
    ]

    assert router._latest_user_index(outputs) == 0


def test_responses_chain_resets_once_for_projected_vision():
    from usr.plugins.vision_router.helpers import router

    agent = FakeAgent()
    cleared = []
    agent._clear_responses_pending_state = lambda: cleared.append(True)
    agent.data[router.RESPONSES_RESET_PENDING_KEY] = "u-image"
    call_data = {
        "previous_response_id": "resp-before-image",
        "responses_input_items": [{"type": "message"}],
        "responses_local_input_items": [{"type": "projected-message"}],
    }

    router.prepare_responses_call(agent, call_data)

    assert call_data["previous_response_id"] is None
    assert call_data["responses_input_items"] is None
    assert call_data["responses_local_input_items"] == [
        {"type": "projected-message"}
    ]
    assert cleared == [True]

    second = {
        "previous_response_id": "resp-after-image",
        "responses_input_items": [{"type": "message"}],
    }
    router.prepare_responses_call(agent, second)
    assert second["previous_response_id"] == "resp-after-image"
    assert cleared == [True]
