// FORK: the fork's per-turn "Tools used:" summary arrives as a second assistant
// message with kind "tools_summary". It must render as its own bubble and must
// NOT capture or alter the answer's folded activity trace (completedMessageBlocks
// used to attach activity to "the next assistant message", which became the summary).
import { act, cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { ThreadMessages } from "@/components/thread/ThreadMessages";
import { WorkspaceCommands } from "@/hooks/useWorkspaceCommand";
import { copyTextToClipboard } from "@/lib/clipboard";
import { DEFAULT_LOCAL_PREFS } from "@/lib/local-preferences";
import { pendingTurnReply } from "@/lib/received-turn-reply";
import { projectThreadEvents } from "@/lib/thread-event-projection";
import type { InboundEvent, ThreadProjectionEvent } from "@/lib/types";

// Other test files write local preferences (activity mode, file-edit display mode)
// mid-run, and vitest's file-backed localStorage leaks those writes across
// concurrent workers. Pin the defaults: this suite asserts the folded-trace layout.
vi.mock("@/hooks/useLocalPreferences", () => ({
  useLocalPreferences: () => DEFAULT_LOCAL_PREFS,
}));

vi.mock("@/lib/clipboard", async (original) => ({
  ...await original<typeof import("@/lib/clipboard")>(),
  copyTextToClipboard: vi.fn(async () => true),
}));

afterEach(() => cleanup());

const T = "turn-1";
const SUMMARY_TEXT =
  "**Tools used:**\n- search(`sepsis`)\n- fetch(`https://www.bbc.com/news`)";

const base = [
  { event: "user_message", chat_id: "c", text: "do it", turn_id: T, starts_turn: true },
  { event: "reasoning_delta", chat_id: "c", text: "The user wants me to edit", turn_id: T, turn_phase: "reasoning" },
  { event: "reasoning_end", chat_id: "c", turn_id: T, turn_phase: "reasoning" },
  { event: "message", chat_id: "c", text: "search(sepsis)", kind: "tool_hint", turn_id: T },
  {
    event: "file_edit", chat_id: "c", turn_id: T, turn_phase: "activity",
    edits: [{ version: 1, call_id: "e1", tool: "edit_file", path: "test_tools.md", phase: "end", added: 1, deleted: 1, status: "done" }],
  },
  { event: "message", chat_id: "c", text: "web_fetch(bbc)", kind: "tool_hint", turn_id: T },
  { event: "delta", chat_id: "c", text: "All done.", turn_id: T },
  { event: "stream_end", chat_id: "c", text: "All done.", turn_id: T },
] as unknown as ThreadProjectionEvent[];

const summary = {
  event: "message", chat_id: "c", turn_id: T, text: SUMMARY_TEXT, kind: "tools_summary",
} as unknown as ThreadProjectionEvent;
const end = { event: "turn_end", chat_id: "c", turn_id: T, latency_ms: 9000 } as unknown as ThreadProjectionEvent;

function isSummary(event: ThreadProjectionEvent): boolean {
  return (event as { kind?: string }).kind === "tools_summary";
}

interface RowReport {
  text: string;
  buttons: string[];
}

interface ToggleReport {
  name: string;
  unitText: string;
  expanded: string;
}

/** Render the thread; record each display row and what every "Worked…" activity toggle expands to. */
function inspect(events: ThreadProjectionEvent[]): { rows: RowReport[]; toggles: ToggleReport[] } {
  const { container } = render(
    <ThreadMessages messages={projectThreadEvents(events)} isStreaming={false} />,
  );
  const rows = Array.from(container.querySelectorAll<HTMLElement>("[data-thread-display-unit]")).map(
    (unit) => ({
      text: unit.textContent ?? "",
      buttons: Array.from(unit.querySelectorAll("button")).map(
        (b) => b.getAttribute("aria-label") || b.textContent || "",
      ),
    }),
  );
  // Upstream's trajectory layout: reasoning folds under "Worked" above the answer,
  // the tool trace under "Worked <duration>" below it.
  const toggles: ToggleReport[] = [];
  for (const button of screen.queryAllByRole("button", { name: /^Worked/ })) {
    const unit = button.closest<HTMLElement>("[data-thread-display-unit]");
    fireEvent.click(button);
    const content = unit?.querySelector("[data-testid='agent-activity-content']");
    toggles.push({
      name: button.getAttribute("aria-label") || button.textContent || "",
      unitText: unit?.textContent ?? "",
      expanded: content?.textContent ?? "",
    });
    fireEvent.click(button);
  }
  cleanup();
  return { rows, toggles };
}

function expectIntactTrace(events: ThreadProjectionEvent[]): void {
  // The summary is its own assistant message and does not change the answer.
  const messages = projectThreadEvents(events);
  const answer = messages.find((m) => m.role === "assistant" && m.content === "All done.");
  expect(answer).toBeTruthy();
  expect(answer?.kind).toBeUndefined();
  const summaryMessage = messages.find((m) => m.kind === "tools_summary");
  expect(summaryMessage?.content).toBe(SUMMARY_TEXT);
  expect(summaryMessage?.role).toBe("assistant");

  const withSummary = inspect(events);
  const withoutSummary = inspect(events.filter((e) => !isSummary(e)));

  // Every non-summary row renders exactly as in the same turn without a summary:
  // the summary neither captures nor splits the answer's activity trace.
  const summaryRows = withSummary.rows.filter((r) => r.text.includes("Tools used:"));
  expect(summaryRows).toHaveLength(1);
  expect(withSummary.rows.filter((r) => !r.text.includes("Tools used:"))).toEqual(withoutSummary.rows);
  expect(withSummary.toggles).toEqual(withoutSummary.toggles);

  // The answer's trace is complete: reasoning plus every tool step and the file edit.
  expect(withSummary.toggles.some((t) => /^Worked 9s/.test(t.name))).toBe(true);
  const expanded = withSummary.toggles.map((t) => t.expanded).join("\n");
  expect(expanded).toContain("The user wants me to edit");
  expect(expanded).toContain("Search");
  expect(expanded).toContain("test_tools.md");
  expect(expanded).toContain("Read bbc");

  // The summary is a visible bubble with no activity toggle (or any action) of its own.
  expect(summaryRows[0].buttons).toEqual([]);
  expect(withSummary.toggles.some((t) => t.unitText.includes("Tools used:"))).toBe(false);
}

describe("fork tools summary", () => {
  it("keeps the answer's full folded trace when the summary precedes turn_end", () => {
    expectIntactTrace([...base, summary, end]);
  });

  it("keeps the answer's full folded trace when the summary arrives after turn_end", () => {
    expectIntactTrace([...base, end, summary]);
  });

  it("replays identically from persisted history", () => {
    // Persisted transcript events carry created_at_ms and the same kind.
    const persisted = [...base, summary, end].map((event, index) => ({
      ...(event as object),
      created_at_ms: 1_700_000_000_000 + index,
    })) as unknown as ThreadProjectionEvent[];
    expectIntactTrace(persisted);
  });

  it("never folds the summary text into the answer message", () => {
    const answers = (events: ThreadProjectionEvent[]) => projectThreadEvents(events)
      .filter((m) => m.role === "assistant" && m.kind !== "tools_summary");
    const withSummary = answers([...base, summary, end]);
    // Upstream keeps the pre-tool reasoning carrier as its own empty-content assistant
    // row; the summary must leave every non-summary assistant row exactly as it was.
    expect(withSummary.map((m) => m.content)).toEqual(answers([...base, end]).map((m) => m.content));
    const replies = withSummary.filter((m) => m.content.trim());
    expect(replies).toHaveLength(1);
    expect(replies[0].content).toBe("All done.");
    for (const m of withSummary) expect(m.content).not.toContain("Tools used:");
  });

  it.each([["before", [...base, summary, end]], ["after", [...base, end, summary]]] as const)(
    "copies the answer, not the summary that arrives %s turn_end, with the copy shortcut",
    async (_order, events) => {
      vi.mocked(copyTextToClipboard).mockClear();
      const commands = new Map<string, () => void>();
      const scope = {
        bind: (id: string, run: () => void) => { commands.set(id, run); return () => { commands.delete(id); }; },
        draft: () => {},
        editing: () => {},
      };
      render(
        <WorkspaceCommands.Provider value={scope}>
          <ThreadMessages messages={projectThreadEvents([...events])} isStreaming={false} />
        </WorkspaceCommands.Provider>,
      );
      await act(async () => commands.get("copy")?.());
      expect(vi.mocked(copyTextToClipboard).mock.calls).toEqual([["All done."]]);
    },
  );

  it("keeps the answer as the turn's reply for notification previews", () => {
    const chat = { chat_id: "c", turn_id: T };
    const streamed = [
      { ...chat, event: "stream_end", stream_id: "s", text: "All done." }, summary,
    ] as unknown as InboundEvent[];
    expect(pendingTurnReply(streamed, T)).toBe("All done.");
    const whole = [{ ...chat, event: "message", text: "All done." }, summary] as unknown as InboundEvent[];
    expect(pendingTurnReply(whole, T)).toBe("All done.");
    // Progress still ends the preceding text's claim to be the reply (upstream's rule).
    const working = [
      { ...chat, event: "stream_end", stream_id: "s", text: "Let me check." },
      { ...chat, event: "message", kind: "progress", text: "searching" }, summary,
    ] as unknown as InboundEvent[];
    expect(pendingTurnReply(working, T)).toBeUndefined();
  });

  it("does not offer answer-level fork on the summary bubble", () => {
    const { container } = render(
      <ThreadMessages messages={projectThreadEvents([...base, summary, end])} isStreaming={false} />,
    );
    const summaryUnit = Array.from(
      container.querySelectorAll<HTMLElement>("[data-thread-display-unit]"),
    ).find((unit) => unit.textContent?.includes("Tools used:"));
    expect(summaryUnit).toBeTruthy();
    expect(summaryUnit?.querySelector("[data-message-block-menu-trigger]")).toBeNull();
  });
});
