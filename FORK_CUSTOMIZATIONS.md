# Nanobot Medical Research Fork - Customizations

## Purpose
This fork adds medical-research specific features to nanobot for ER clinical workflow support:
a hardened tiered web fetcher with PDF support, larger read/result budgets, a per-turn tools
summary, WhatsApp-friendly formatting and a few chat commands.

Every fork change in source is marked with a `# FORK` comment. Upstream code the fork relies on
is marked `# UPSTREAM` where that helps during merges.

## Branches
- `main` – fork on top of upstream `HKUDS/nanobot` main.
- `scrapling` – `main` plus a stealth-browser fetch tier. Differs in `web.py`,
  `tests/tools/test_web_fetch_scrapling.py`, `pyproject.toml` (`scrapling[fetchers]`), and `Dockerfile`.

## Customizations (verified December 20, 2026 — upstream `ceb474aac`, merge main `37ee626eb`)

### `nanobot/agent/tools/web.py`
- `WebFetchConfig.use_jina_reader` defaults to `False` — upstream moved the class to
  `nanobot/agent/tools/web_config.py`, so the fork default lives there now; `DEFAULT_SEARXNG_URL` constant forces
  the SearXNG provider when set.
- `_pinned_dns()`: `_fetch_curl_cffi` gives libcurl the SSRF-checked addresses of each direct hop
  (`CURLOPT_RESOLVE`), so it never resolves the name a second time. That closes the DNS-rebinding gap and
  avoids the c-ares resolver curl_cffi uses since 0.17, which timed out on 54 of 660 requests on Windows
  (0 of 300 when pinned). Proxied hops are not pinned: the proxy owns DNS.
- `_fetch_raw` → `_fetch_curl_cffi` (Chrome impersonation, manual redirect loop with per-hop
  SSRF validation) → `_fetch_httpx` (upstream `PinnedDNSAsyncTransport` + `ProxyRoutes` routing +
  `nanobot.execution.http.open_redirected_get`, every hop checked by `_validate_url_safe`, redirect
  bodies closed unread).
- Proxy routing follows upstream's `ProxyRoutes` (Dec 16 2026; replaced `httpx_env_proxy_mounts` /
  `proxy_allows_remote_dns`): one snapshot per fetch — the shared proxy, else an env proxy, minus
  `NO_PROXY` exclusions (host, subdomains, `*.domain`, scheme and port rules, `*` = all direct).
  `_fetch_httpx` mirrors upstream's `_open_page` (`transport=routes.transport(PinnedDNSAsyncTransport())`,
  no blanket `proxy=`); `_fetch_curl_cffi` passes `proxy=routes.proxy_for(hop)` per redirect hop. On
  the `scrapling` branch `_browser_proxy(url, proxy)` returns `ProxyRoutes(proxy).proxy_for(url)` for
  the browser tier (Chromium ignores the proxy environment).
- DNS trust = the hop's route: `routes.proxy_for(url) is not None` feeds `trust_remote_dns` for
  `_check_target(url, routes)` and every curl_cffi/httpx redirect-hop check, so the proxy that
  resolves DNS is always the one the request uses; direct (incl. `NO_PROXY`) hops resolve locally;
  private/localhost targets stay blocked.
  `RedirectBlockedError` is final and never retried by another tier. The configured
  `web.user_agent` is passed through both tiers.
- `execute()`: HTTP status ≥ 400 → `ToolResult.error`; images detected via `_image_mime_for`
  (Content-Type first); PDFs via `_extract_pdf_text` (PyMuPDF, else bundled pypdf; returns
  `(text, extractor)` so the result names the reader really used; raises on failure so the tool
  reports an error); JSON/HTML/XML/raw branches with `_smart_truncate`,
  `_extract_meta`, `_html_to_text` (trafilatura → readability → strip_tags).
- Upstream's `_fetch_readability`/`_extract_readable_html`/`_to_markdown` path is removed (the
  tiers replace it). `_validate_url_safe(url, *, trust_remote_dns=False)` is the single URL check
  (`execute()` via upstream's `_check_target`, curl_cffi + httpx hops); a configured shared proxy
  passes `trust_remote_dns=True` (upstream: the proxy owns DNS; private/localhost still blocked).
- Jina Reader (opt-in) only receives a URL after upstream's local `_open_page` preflight verified
  the whole redirect chain is credential-free (`_fetch_jina(redirect_chain, …)`); images skip Jina.
- Content is truncated by `_smart_truncate` BEFORE the untrusted banner is prepended, so the banner
  always survives truncation (upstream's contract).
- `WebFetchTool.max_chars` default 500,000; `maxChars` is no longer in the tool schema.
- Scrapling branch only: `AsyncStealthySession` tier between curl_cffi and httpx with
  Cloudflare/reCAPTCHA handling, `_is_content_sufficient`, BBC live-blog/Next.js extractors,
  SearXNG → configured-provider fallback.
- Scrapling branch only — Reddit gating (Nov 2026): `_fetch_raw` tries `old.reddit.com`
  via curl_cffi first; when reddit gates the IP, old.reddit 302s to a 200 "welcome to
  reddit" page whose CSS *references* `shreddit-post` inside selectors. `_is_content_sufficient`
  therefore gates reddit HTML on markup-only element markers (`<shreddit-post` /
  `<shreddit-comment` / `data-testid="post-content"` / `_OLD_REDDIT_CONTENT_MARKERS`
  `commentarea`·`usertext-body`·`sitetable`) with `<style>`/`<script>` payloads stripped,
  host-checked against `*.reddit.com`, and rejects empty bodies; the browser tier's reddit
  result gets the same check (`.json` URLs exempt — the browser wraps reddit JSON in
  `<html><pre>`, unwrapped by `execute()`). A gated thread now escalates
  old.reddit → stealth browser on www → httpx instead of returning the login page.

### `nanobot/agent/loop.py`
- `_ForkProgressHook(AgentProgressHook)`: injects one hidden force-final notice when
  `iteration >= max_tool_iterations - 2` (read from upstream's live `settings_store.current`
  snapshot each turn, `run_ctx.settings` since upstream's Dec 2026 runner split); records every
  tool call in `all_tool_calls_log`.
  Forwards upstream's `workspace=` (per-tool workspace tracking) to `AgentProgressHook`.
- `AgentLoop._build_tools_summary()`; summary published in `_prepare_outbound` for
  `TurnKind.USER` turns only, ahead of upstream's structured turn-failure / background /
  user branching (a failed turn still gets its summary). The log travels via `TurnContext.tool_calls_log` →
  `_run_agent_loop(tool_calls_log=...)`.
- `self.max_tokens = _fork_write_max_tokens(settings, runtime_resolver)` (upstream injects
  `settings: AgentDefaults`, i.e. `agents.defaults.max_tokens`) is forwarded to
  `ToolContext.max_output_tokens` (set in upstream's `nanobot/agent/tool_assembly.py`
  `register_default_tools`) for the write_file size limit. An explicit int is used as-is; upstream's
  `max_tokens: "auto"` (the default since Dec 19 2026) resolves to the runtime's guaranteed
  per-request reserve `GenerationSettings.max_tokens` (8192 for default configs — the same limit as
  before), and an unresolvable runtime leaves WriteFileTool's own 8192 default.
- `_build_tools_summary` renders `apply_patch` per edit (`path action: old_text|new_text`).
- `_build_tools_summary` puts search queries, URLs and file paths in inline code (backticks
  inside a value are replaced) so the WebUI never auto-links a URL into a text-less link.
- The `/c` command turn is not persisted, same as `/new`: upstream now gates persistence on
  `cmd_ctx.record_exchange`, and `cmd_clear` sets it to `False` like `cmd_new` (both reset the
  session; persisting into the reset session would conflict).
- `/c` also sets `cmd_ctx.rebind_session_generation = True` like `cmd_new` (upstream replaced its
  hard-coded `/new` check with this flag, Dec 2026): the reply is delivered on the NEW session
  generation (WebUI history key) instead of the cleared one. Test:
  `test_fork_clear_command.py::test_clear_command_mirrors_new_command_context_flags`.

### `nanobot/webui/outbound_delivery.py`, WebUI and TUI (`tools_summary` kind)
- `WebUIOutboundDelivery._send_message` (upstream moved WebSocket message serialization out of
  `channels/websocket/runtime.py`) tags the summary (`_tools_summary` metadata) with
  `kind: "tools_summary"`, persisted with phase `answer`; `outbound_wire.MessageWirePayload.kind`
  allows the value. WebSocket only; other channels receive a normal message.
- WebUI: `lib/types/messages.ts` (`MessageKind`) and `lib/types/events.ts` (`InboundEvent` kind)
  — upstream split `lib/types.ts` into `lib/types/*.ts` —, `thread-event-projection.ts` (own assistant bubble, does not
  close the active answer), `activity-timeline.ts` (hard boundary like `compaction`, so the
  summary is never merged into the answer) and `components/thread/ThreadMessages.tsx`
  (no `contextBlockKey` — so no Copy/actions menu — and kept out of `classifyMessageBlocks`'
  `activeAnswers`, next to `compaction`, so the folded activity trace stays on the real answer;
  no fork action or source badges on the summary). `classifyMessageBlocks`' `lastReply` (the
  copy-last-reply shortcut) and `lib/received-turn-reply.ts` `isReplyBoundary` (browser notification
  previews) also skip it, because the recap follows the answer.
- TUI: `client/types.ts`, `client/api.ts` (history: own row, never overwrites the answer) and
  `app/app.ts` (live: own row, never `finalMessage`).
- `nanobot/webui/transcript.py`: the thread history endpoint replays the summary with its kind
  (added to the message-kind allow-list) and excludes it from assistant-signature matching and
  incomplete-turn recovery, which treat kind-less messages as answers — so a reload renders the
  same as the live wire.

### `nanobot/agent/turn_hooks.py`
- `AgentTurnHookSpec.progress_hook` lets the loop supply the fork hook subclass. (Upstream moved
  tool-hint rendering into the channels, so neither the spec nor the fork hook carries
  `tool_hint_max_length` any more.)

### `nanobot/agent/tools/context.py`
- `ToolContext.max_output_tokens` (fork field).

### `nanobot/agent/tools/filesystem.py`
- `ReadFileTool`: `_MAX_CHARS` 768,000, `_DEFAULT_LIMIT` 8,000, `_MAX_PDF_PAGES` 120
  (`_READ_FILE_MAX_PDF_PAGES`), longer description.
- `WriteFileTool`: fork-owned `max_tokens` keyword (every other `_FsTool` parameter is
  forwarded via `*args/**kwargs`, so upstream param additions/removals keep working),
  `set_max_tokens()`, `create()` override reading `ctx.max_output_tokens`; limit
  `maxTokens × 3 − 1500`; the oversize hint points at `apply_patch`. Tools never load the
  config file. Upstream retired `edit_file` (Dec 2026) in favor of `apply_patch`; the fork
  accepted that and no longer carries an `EditFileTool` limit (`apply_patch` stays upstream).

### `nanobot/agent/tools/shell.py`
- Upstream's #6228 rewrite (max_runtime/idle limits, `ExecToolConfig` default 3600 s)
  superseded the fork's old 90 s default — a superset of the fork's motive, so the fork
  now keeps upstream's limits and only carries its longer, more instructive
  `description` (platform note, yield_time_ms sessions, runtime-budget note).

### `nanobot/command/builtin.py`
- `/s` alias for `/status`; `/c` (`cmd_clear`: cancels the active turn, drops file state,
  resets through `sessions.state.reset()` without consolidation — the synchronous
  `SessionManager.save()` refuses once the async session owner runs); `/rerun` (`cmd_rerun`: runs `workspace/rerun.bat`,
  intentionally unsandboxed); help text entries (appended as literal lines in `_help_parts`).
- `/c` and `/rerun` reply via upstream's `command_reply()` (a side-channel `CommandResultEvent`
  that keeps the active answer and is rendered per channel), never a plain `OutboundMessage`.

### `nanobot/agent/loop.py` — `_cancel_active_tasks`
- Now upstream behavior (Nov 2026: upstream also keeps the worker's task/inbox registered while
  it runs); the fork test stays as a regression guard. Original fork fix: skips
  `asyncio.current_task()` when cancelling a session's tasks. `/c` and `/new`
  dispatched on an idle session run ON the session worker, and the worker delivers the
  command's own confirmation; cancelling it dropped the reply on every gateway channel
  (discord, whatsapp, websocket showed typing/turn_end but no text; CLI one-shot mode
  dispatches outside the gateway). Mirrors `_aclose_unlocked`'s self-exclusion; other
  tracked tasks, subagents and exec sessions are still cancelled
  (`tests/command/test_fork_clear_command.py::test_session_command_reply_survives_own_worker`).

### `nanobot/channels/whatsapp/runtime.py`
- `_markdown_to_whatsapp()` applied in `WhatsAppChannel.send`.

### `nanobot/channels/manager.py`
- `_dispatch_outbound_loop` breaks when `asyncio.current_task().cancelling()` before each
  iteration. On Python 3.11 `asyncio.wait_for` can return a ready queue item and swallow a racing
  cancel; the fork's extra tools-summary message made that race common at shutdown, so
  `stop_all()` hung (`tests/channels/test_fork_dispatcher_cancel.py`).

### `nanobot/config/schema.py`
- `AgentDefaults.max_tool_result_chars` 400,000 (upstream 16,000).

### `nanobot/providers/base.py`
- `LLMProvider._CHAT_RETRY_DELAYS = (1, 2, 4, 8, 16)` (upstream `(1, 2, 4)`). Upstream's jittered
  backoff (`random.uniform(base / 2, base)`) applies on top of the fork ladder.

### `pyproject.toml` / `Dockerfile`
- Core dependencies (not an extra, so `uv sync`/`pip install -e .` always carry them):
  `curl_cffi`, `trafilatura`, `markdownify`, `pymupdf`; the scrapling branch adds
  `scrapling[fetchers]` and its Dockerfile pre-installs the Patchright Chromium build.
- Floors: `curl_cffi>=0.18.0`, and `scrapling[fetchers]>=0.5.4` on the scrapling branch. Do not go below
  Scrapling 0.5.4: earlier releases install `orjson`, which has unpatched vulnerabilities, and
  `discord.py` uses `orjson` for its traffic whenever it is installed.
- Coverage `fail_under` kept at upstream's value.

### `scripts/install-fork.sh`, `scripts/install-fork.ps1`, `.github/workflows/fork-release.yml`
- The workflow builds a wheel with the WebUI bundled (Bun) on every push to `main`/`scrapling`,
  stamps the version `<base>+fork.<branch>.<sha7>` and publishes it to the rolling release
  `latest-<branch>`. The fork installers resolve that asset through the GitHub API and run
  upstream's `scripts/install.sh` / `install.ps1`, which the fork taught to honour
  `NANOBOT_INSTALL_TARGET` / `NANOBOT_INSTALL_SOURCE` (two-line change each).

### `nanobot/cli/tui_launcher.py`
- `_release_download_base()`: versions stamped `+fork.<branch>.<sha>` download the native TUI
  archive from the fork's `latest-<branch>` release (built by the `tui` job of
  `fork-release.yml`); other versions keep upstream's `HKUDS/nanobot` releases.

### Tests
- Fork-specific: `tests/tools/test_web_fetch_fork.py`, `tests/tools/test_fork_fs_limits.py`,
  `tests/agent/test_fork_loop_hook.py`, `tests/command/test_fork_clear_command.py`,
  `nanobot/channels/whatsapp/tests/test_markdown_to_whatsapp.py`,
  `tests/channels/test_fork_tools_summary_ws.py`, `tests/channels/test_fork_dispatcher_cancel.py`,
  `webui/src/tests/fork-tools-summary.test.tsx`,
  `tui/src/client/fork-tools-summary.test.ts`, `tui/src/app/fork-tools-summary.test.ts`.
- Adapted upstream tests: `tests/tools/test_web_fetch_security.py` (curl_cffi tier pinned
  to unavailable; upstream redirect/SSRF tests restored; upstream folded the Jina-privacy and
  URL-sanitization tests into it in Dec 2026), `test_private_tool_logging.py`,
  `test_tool_registry.py` (tool descriptions, ex-`test_tool_descriptions.py`),
  `tests/command/test_router_dispatchable.py` (help lists the 3 fork commands, ex-`test_command_results.py`),
  `tests/tools/test_message_tool.py` / `test_image_generation_tool.py` (skip `_tools_summary`),
  `tests/command/test_compact_command.py` (payload sized from the fork's 400K result cap),
  `test_filesystem_tools.py`, `test_read_enhancements.py`,
  retry-count tests (`tests/providers/test_provider_retry.py`,
  `tests/agent/test_runner_fallback.py` — jitter bounds asserted against the fork ladder), WebUI settings tests (`use_jina_reader` default),
  outbound collectors that skip `_tools_summary` (`tests/cron/test_cron_reply_contract.py`,
  `tests/webui/test_automation_chat_binding.py`), and in `test_web_fetch_security.py`
  the asserts that counted upstream's preflight + readability double
  fetch (one request chain on the fork), `finalUrl`, image MIME params (dropped) and the removed
  `_extract_readable_html` (fork patches `_html_to_text`); Jina privacy tests enable
  `use_jina_reader` to exercise the verified-chain gate. `test_web_fetch_accepts_json_integer_character_limit`
  is skipped (fork keeps `maxChars` out of the schema).
- Force-final notice adaptations: `tests/agent/test_loop_iteration_limit.py` (the scripted model
  skips the hidden `_FORCE_FINAL_PROMPT` so it still reaches the iteration limit).
- Read-cap adaptation: `tests/agent/test_dream.py::test_one_dream_reads_full_pages_and_defers_new_history`
  pins `ReadFileTool._MAX_CHARS` to upstream's 128K (its page split assumes it; fork reads 768K).
  (`tests/test_openai_api_sessions.py` left with upstream's removal of the standalone API server.)
- Result-cap adaptation: `tests/agent/test_runner_persistence.py::test_runner_persists_large_results_skips_read_file_and_handles_failure`
  pins upstream's 16K `max_tool_result_chars` in its save-failed case (its 20K payload never truncates
  under the fork's 400K cap, and a payload grown past 400K overflows the test model's context window).
- `tests/test_update_jobs.py::test_worker_survives_coordinator_loss_without_unlocking_live_pip`
  waits for the held pip on a 60 s wall-clock deadline instead of 200 × 25 ms (~5 s): the
  worker needs ~3 s to spawn the venv interpreter + pip, which exceeded 5 s on loaded Windows
  CI runners (flaky `assert ready.exists()`).

## Dependencies
Everything is declared in `pyproject.toml`; `pip install -e .` or `uv sync` installs it.
On the scrapling branch the Chromium build is fetched on first use by
`python -m patchright install chromium` (run it yourself to pre-fetch).

## Merge Notes
When merging upstream changes:
1. `git fetch upstream && git merge upstream/main` on `main`.
2. Resolve conflicts keeping every `# FORK` block; re-read this file for the expected shape.
3. `ruff check nanobot/`, `basedpyright`, `pytest` (fork tests above must stay green).
4. Push `main`, then `git checkout scrapling && git merge main` and repeat step 3
   (only `web.py` should conflict).

## Last verified
Jan 2 2027 — merged upstream `7da3ab092` (38 commits: SimpleX channel, resume of interrupted tasks after a
gateway restart, subagents inherit tool restrictions, project and shared skills in the catalog, schema-compliant
tool results, microphone dictation removed from the WebUI). No conflicts; the fork delta is line-identical on both
branches. The tools recap is published before the answer and before the turn end, so the new restart recovery never
sees a finished turn as interrupted.

Dec 30 2026 (second check) — no new upstream commits since `548a1524f`. `web_fetch` now names the PDF
reader it really used (`pypdf` when PyMuPDF cannot load, e.g. on Windows without the Visual C++ runtime).

Dec 30 2026 — merged upstream `548a1524f` (4 commits: Responses tool calls replay in channel conversations, no
next run for a cron job disabled mid-run, WebUI search progress, touchscreen icon alignment). No conflicts and no
fork file touched by upstream.

Dec 29 2026 — merged upstream `5fea652d5` (51 commits: WebUI shortcuts, command palette, HTML preview and
RTL layout, phone pairing by QR code, TUI Ctrl+C/clipboard hardening, cron/memory/MCP fixes, session and
provider refactors). Two clashes with the tools recap fixed: upstream's new copy-last-reply shortcut copied
the recap instead of the answer, and the recap blanked the reply preview in browser notifications.

## Related Skill
- `nanobot-fork-upstream-merge` - Complete guide to merging upstream changes while preserving these customizations
