"""Tests for the fork's write_file size limit and read_file limits (upstream retired edit_file)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from nanobot.agent.tools.context import ToolContext
from nanobot.agent.tools.filesystem import (
    _DEFAULT_MAX_TOKENS,
    _READ_FILE_MAX_PDF_PAGES,
    ReadFileTool,
    WriteFileTool,
    _max_content_chars_for_tokens,
)
from nanobot.config.schema import ToolsConfig


def test_tools_never_read_the_config_file(tmp_path):
    with patch("nanobot.config.loader.load_config", side_effect=AssertionError("must not load config")):
        write = WriteFileTool(workspace=tmp_path)
    assert write._max_content_chars == _max_content_chars_for_tokens(_DEFAULT_MAX_TOKENS)


def test_create_from_context_uses_loop_output_budget(tmp_path):
    ctx = ToolContext(config=ToolsConfig(), workspace=str(tmp_path), max_output_tokens=2000)
    write = WriteFileTool.create(ctx)
    assert isinstance(write, WriteFileTool)
    assert write._max_content_chars == _max_content_chars_for_tokens(2000)

    default_ctx = ToolContext(config=ToolsConfig(), workspace=str(tmp_path))
    write_default = WriteFileTool.create(default_ctx)
    assert isinstance(write_default, WriteFileTool)
    assert write_default._max_content_chars == _max_content_chars_for_tokens(_DEFAULT_MAX_TOKENS)


def _fork_loop(tmp_path, **settings_kwargs):
    from unittest.mock import MagicMock

    from nanobot.agent.context import ContextBuilder
    from nanobot.agent.loop import AgentLoop
    from nanobot.agent.model_runtime import ModelRuntimeResolver
    from nanobot.agent.tool_assembly import register_default_tools
    from nanobot.agent.tools.registry import ToolRegistry
    from nanobot.bus.queue import MessageBus
    from nanobot.config.schema import AgentDefaults, NetworkConfig
    from nanobot.providers.base import GenerationSettings
    from nanobot.session.manager import SessionManager

    provider = MagicMock()
    provider.get_default_model.return_value = "test-model"
    provider.generation = GenerationSettings()
    settings = AgentDefaults(workspace=str(tmp_path), idle_compact_check_interval_seconds=0, **settings_kwargs)
    loop = AgentLoop(
        bus=MessageBus(),
        context_builder=ContextBuilder(tmp_path, timezone="UTC"),
        runtime_resolver=ModelRuntimeResolver.from_provider(
            provider, context_window_tokens=settings.context_window_tokens,
        ),
        session_manager=SessionManager(tmp_path),
        tool_registry=ToolRegistry(),
        settings=settings,
    )
    # Upstream injects tool config at registration time (tool_assembly), not in the ctor.
    register_default_tools(loop, tools_config=ToolsConfig(), network_config=NetworkConfig())
    return loop


def test_loop_settings_max_tokens_reach_write_tool(tmp_path):
    """FORK: AgentLoop takes injected ``settings: AgentDefaults``; its ``max_tokens``
    must still size the registered write_file limit."""
    loop = _fork_loop(tmp_path, max_tokens=2000)
    assert loop.max_tokens == 2000
    write = loop.tools.get("write_file")
    assert isinstance(write, WriteFileTool)
    assert write._max_content_chars == _max_content_chars_for_tokens(2000)
    assert loop.tools.get("edit_file") is None  # retired upstream in favor of apply_patch


def test_auto_max_tokens_resolves_to_runtime_reserve(tmp_path):
    """FORK: upstream's ``max_tokens: "auto"`` (the new default) must size write_file
    from the runtime's guaranteed per-request reserve, never from the raw string."""
    loop = _fork_loop(tmp_path, max_tokens="auto")
    reserve = loop.runtime_resolver.runtime.generation.max_tokens
    assert isinstance(reserve, int) and reserve > 0
    assert loop.max_tokens == reserve
    write = loop.tools.get("write_file")
    assert isinstance(write, WriteFileTool)
    assert write._max_content_chars == _max_content_chars_for_tokens(reserve)


def test_auto_max_tokens_unresolvable_falls_back_to_tool_default():
    """FORK: if the runtime cannot be resolved, write_file keeps its own default."""
    from types import SimpleNamespace

    from nanobot.agent.loop import _fork_write_max_tokens

    class _NoRuntime:
        @property
        def runtime(self):
            raise RuntimeError("no provider")

    assert _fork_write_max_tokens(SimpleNamespace(max_tokens="auto"), _NoRuntime()) is None  # type: ignore[arg-type]
    assert WriteFileTool(workspace=".")._max_content_chars == _max_content_chars_for_tokens(_DEFAULT_MAX_TOKENS)


def test_max_content_chars_floor():
    assert _max_content_chars_for_tokens(100) == 4_000
    assert _max_content_chars_for_tokens(8192) == 8192 * 3 - 1_500


@pytest.mark.asyncio
async def test_write_file_rejects_oversized_content(tmp_path):
    tool = WriteFileTool(workspace=tmp_path, max_tokens=2000)
    limit = tool._max_content_chars
    target = tmp_path / "out.md"

    result = await tool.execute(path=str(target), content="x" * (limit + 1))
    assert "content too large" in result
    assert f"limit {limit:,}" in result
    assert not target.exists()

    result = await tool.execute(path=str(target), content="y" * limit)
    assert "too large" not in result
    assert target.read_text(encoding="utf-8") == "y" * limit


def test_read_file_schema_matches_pdf_page_limit():
    assert ReadFileTool._MAX_PDF_PAGES == _READ_FILE_MAX_PDF_PAGES
    schema = ReadFileTool().parameters
    pages_desc = schema["properties"]["pages"]["description"]
    assert f"max {_READ_FILE_MAX_PDF_PAGES} pages" in pages_desc
    assert "minimum 200" not in schema["properties"]["limit"]["description"]


def test_write_file_forwards_every_upstream_fs_param(tmp_path):
    """FORK: WriteFileTool only owns ``max_tokens``; every upstream ``_FsTool``
    parameter must reach the base class, otherwise ``WriteFileTool.create``
    raises and write_file silently disappears. Name-agnostic: upstream adds and
    removes ``_FsTool`` params (``shared_skills`` came and went)."""
    import inspect

    from nanobot.agent.tools.filesystem import _FsTool

    base = inspect.signature(_FsTool.__init__).parameters
    upstream = [n for n in base if n != "self"]
    assert "workspace" in upstream
    kinds = {p.kind for p in inspect.signature(WriteFileTool.__init__).parameters.values()}
    assert inspect.Parameter.VAR_POSITIONAL in kinds
    assert inspect.Parameter.VAR_KEYWORD in kinds
    kwargs = {n: base[n].default for n in upstream if n != "workspace"}
    WriteFileTool(workspace=tmp_path, **kwargs)  # every upstream param is accepted
    ctx = ToolContext(config=ToolsConfig(), workspace=str(tmp_path), max_output_tokens=3000)
    tool = WriteFileTool.create(ctx)
    assert isinstance(tool, WriteFileTool)
    assert tool._max_content_chars == _max_content_chars_for_tokens(3000)
