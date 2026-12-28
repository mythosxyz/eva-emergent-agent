"""Session lifecycle commands: /clear, /new, /resume, /tree, /session, /handoff,
/compact, /export and /copy."""

from __future__ import annotations

import contextlib
from datetime import UTC, datetime
from pathlib import Path

from kon import config

from ...session import Session, SessionInfo
from ..chat import ChatLog
from ..clipboard import copy_to_clipboard
from ..floating_list import FloatingList, ListItem
from ..input import InputBox
from ..selection_mode import SelectionMode
from ..tree import TreeSelector
from ..widgets import InfoBar, StatusLine, format_path
from .base import CommandSupport


class SessionCommands(CommandSupport):
    HANDOFF_BACKLINK_TYPE = "handoff_backlink"
    HANDOFF_FORWARD_LINK_TYPE = "handoff_forward_link"

    def _clear_conversation(self) -> None:
        if self._runtime.session:
            self._runtime.new_session()
            self._sync_runtime_state()
            info_bar = self.query_one("#info-bar", InfoBar)
            info_bar.set_tokens(0, 0, 0, 0)
            info_bar.set_file_changes({})
        chat = self.query_one("#chat-log", ChatLog)
        chat.add_info_message("Conversation cleared")

    def _new_conversation(self) -> None:
        self._runtime.new_session()
        self._sync_runtime_state()

        chat = self.query_one("#chat-log", ChatLog)
        info_bar = self.query_one("#info-bar", InfoBar)
        status = self.query_one("#status-line", StatusLine)

        self.run_worker(self._do_new_conversation(chat, info_bar, status), exclusive=False)

    async def _do_new_conversation(self, chat: ChatLog, info_bar, status) -> None:
        await self._reset_session_ui(chat, info_bar, status)
        chat.add_info_message("Started new conversation")

    async def _reset_session_ui(self, chat: ChatLog, info_bar, status) -> None:
        await chat.remove_all_children()

        status.reset()

        info_bar.set_tokens(0, 0, 0, 0)
        info_bar.set_file_changes({})
        info_bar.set_thinking_level(self._runtime.thinking_level)

        chat.add_session_info(getattr(self, "VERSION", ""))

        self._runtime.reload_context()
        self._sync_runtime_state()
        if self._runtime.agent is not None:
            self._sync_slash_commands()
            # TODO: Surface self._runtime.agent.context.skill_warnings in UI
            chat.add_loaded_resources(
                context_paths=[
                    format_path(f.path) for f in self._runtime.agent.context.agents_files
                ],
                skills=self._runtime.agent.context.skills,
                tools=self._runtime.tools,
            )

    def _handle_handoff_command(self, args: str) -> None:
        chat = self.query_one("#chat-log", ChatLog)

        if self._is_running:
            chat.add_info_message("Cannot handoff while agent is running", error=True)
            return

        if (
            self._runtime.provider is None
            or self._runtime.session is None
            or self._runtime.agent is None
        ):
            chat.add_info_message("Agent not initialized", error=True)
            return

        query = args.strip()
        if not query:
            chat.add_info_message(
                "Usage: /handoff <query>. Example: /handoff implement phase two", error=True
            )
            return

        if not self._runtime.session.all_messages:
            chat.add_info_message("No conversation to handoff", error=True)
            return

        chat.show_spinner_status("Creating handoff...")
        self.run_worker(self._do_handoff(query), exclusive=False)

    def _resolve_system_prompt(self, session: Session | None = None) -> str:
        return self._runtime.resolve_system_prompt(session)

    def _create_new_session(self) -> Session:
        return self._runtime.create_session()

    async def _do_handoff(self, query: str) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        info_bar = self.query_one("#info-bar", InfoBar)
        status = self.query_one("#status-line", StatusLine)
        input_box = self.query_one("#input-box", InputBox)

        if (
            self._runtime.provider is None
            or self._runtime.session is None
            or self._runtime.agent is None
        ):
            chat.add_info_message("Agent not initialized", error=True)
            return

        try:
            result = await self._runtime.create_handoff(query)
        except Exception as e:
            chat.show_status("Handoff failed")
            chat.add_info_message(f"Handoff failed: {e}", error=True)
            return

        self._sync_runtime_state()
        await self._reset_session_ui(chat, info_bar, status)
        self._render_session_entries(result.new_session)

        input_box.clear()
        input_box.insert(result.prompt)
        chat.show_status("Handoff ready")
        input_box.focus()

    def _show_session_info(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        if not self._runtime.session:
            chat.add_info_message("No active session")
            return

        session_path = self._runtime.session.session_file
        session_dir = str(session_path.parent) if session_path else None
        session_file = session_path.name if session_path else "(in-memory session)"

        counts = self._runtime.session.message_counts()
        token_totals = self._runtime.session.token_totals()

        chat.add_session_details(
            session_dir=session_dir,
            session_file=session_file,
            user_messages=counts.user_messages,
            assistant_messages=counts.assistant_messages,
            tool_calls=counts.tool_calls,
            tool_results=counts.tool_results,
            total_messages=counts.total_messages,
            input_tokens=token_totals.input_tokens,
            output_tokens=token_totals.output_tokens,
            cache_read_tokens=token_totals.cache_read_tokens,
            cache_write_tokens=token_totals.cache_write_tokens,
            total_tokens=token_totals.total_tokens,
        )

    def _build_resume_items(self) -> list[ListItem]:
        sessions = Session.list(self._cwd)

        # Build tree structure from handoff relationships
        by_id: dict[str, SessionInfo] = {s.id: s for s in sessions}
        children: dict[str, list[SessionInfo]] = {}
        roots: list[SessionInfo] = []

        for session in sessions:
            pid = session.parent_session_id
            if pid and pid in by_id:
                children.setdefault(pid, []).append(session)
            else:
                roots.append(session)

        # Sort children within each parent by modified time (newest first,
        # matching the root-level sort from Session.list)
        for kids in children.values():
            kids.sort(key=lambda s: s.modified, reverse=True)

        # DFS flatten: roots are already sorted by modified (from Session.list)
        items: list[ListItem] = []
        accent = config.ui.colors.accent

        def _walk(node: SessionInfo, depth: int) -> None:
            prefix = ""
            if depth > 0:
                prefix = f"{'   ' * (depth - 1)} └ [handoff] "
            label = self._format_session_label(node.first_message)
            caption = f"{self._format_session_age(node.modified)} {node.message_count}"
            items.append(
                ListItem(
                    value=node,
                    label=label,
                    description=caption,
                    prefix=prefix,
                    prefix_style=accent,
                )
            )
            for child in children.get(node.id, []):
                _walk(child, depth + 1)

        for root in roots:
            _walk(root, 0)

        return items

    def _show_tree_selector(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)
        input_box = self.query_one("#input-box", InputBox)
        if self._is_running:
            chat.add_info_message("Cannot open tree while agent is running", error=True)
            return
        if not self._runtime.session or not self._runtime.session.all_entries:
            chat.add_info_message("No entries in session")
            return
        tree = self._runtime.session.get_tree()
        selector = self.query_one("#tree-selector", TreeSelector)
        input_box.clear()
        input_box.set_autocomplete_enabled(False)
        input_box.set_completing(True)
        selector.show(
            tree,
            self._runtime.session.leaf_id,
            getattr(self, "size", None).height if getattr(self, "size", None) else 24,  # pyright: ignore[reportOptionalMemberAccess]
        )
        self._selection_mode = SelectionMode.TREE

    def _show_resume_sessions(self) -> None:
        items = self._build_resume_items()
        if not items:
            self.notify(
                "No saved sessions found", title="Sessions", timeout=3, severity="information"
            )
            return

        self._show_selection_picker(items, SelectionMode.SESSION, max_label_width=87)

    def _delete_selected_resume_session(self) -> None:
        if self._selection_mode != SelectionMode.SESSION:
            return

        completion_list = self.query_one("#completion-list", FloatingList)
        selected_item = completion_list.selected_item
        if selected_item is None:
            return

        session_info = selected_item.value
        session_path = Path(session_info.path)

        current_session_path: Path | None = None
        if self._runtime.session and self._runtime.session.session_file is not None:
            current_session_path = Path(self._runtime.session.session_file)

        if current_session_path is not None and session_path == current_session_path:
            self.notify(
                "Cannot delete current session", title="Sessions", timeout=2, severity="warning"
            )
            return

        try:
            session_path.unlink()
        except FileNotFoundError:
            pass
        except Exception as exc:
            self.notify(
                f"Failed to delete session: {exc}", title="Sessions", timeout=3, severity="error"
            )
            return

        items = self._build_resume_items()
        was_at_bottom = self._is_chat_at_bottom()
        if not items:
            self._hide_completion_list()
            input_box = self.query_one("#input-box", InputBox)
            input_box.set_autocomplete_enabled(True)
            input_box.set_completing(False)
            self._selection_mode = None
            self.notify(
                "Session deleted (no saved sessions left)",
                title="Sessions",
                timeout=2,
                severity="information",
            )
        else:
            completion_list.update_items(items)
            self.notify("Session deleted", title="Sessions", timeout=2, severity="information")

        self._restore_chat_scroll_after_refresh(was_at_bottom)

    def _handle_export_command(self) -> None:
        from ..export import export_session_html

        chat = self.query_one("#chat-log", ChatLog)

        if not self._runtime.session:
            chat.add_info_message("No active session to export")
            return

        if not self._runtime.session.entries:
            chat.add_info_message("Session has no messages to export")
            return

        try:
            path = export_session_html(
                cwd=self._cwd,
                session_id=self._runtime.session.id,
                output_dir=self._cwd,
                version=getattr(self, "VERSION", ""),
            )
            chat.add_info_message(f"Session exported to {path.name}")
        except Exception as e:
            chat.add_info_message(f"Export failed: {e}", error=True)

    def _handle_copy_command(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)

        if not self._runtime.session:
            chat.add_info_message("No agent messages to copy yet", error=True)
            return

        text = self._runtime.session.get_last_assistant_text()
        if not text:
            chat.add_info_message("No agent messages to copy yet", error=True)
            return

        copy_to_clipboard(text)
        chat.show_status("Copied last agent message to clipboard")

    def _handle_compact_command(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)

        if self._is_running:
            chat.add_info_message("Cannot compact while agent is running", error=True)
            return

        if self._compacting:
            chat.add_info_message("Compaction already in progress", error=True)
            return

        if self._runtime.provider is None or self._runtime.session is None:
            chat.add_info_message("Agent not initialized", error=True)
            return

        if not self._runtime.session.all_messages:
            chat.add_info_message("No conversation to compact", error=True)
            return

        chat.show_spinner_status("Compacting...")
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="compact")
        self.run_worker(self._do_compact(), exclusive=True)

    async def _do_compact(self) -> None:
        chat = self.query_one("#chat-log", ChatLog)

        if self._runtime.provider is None or self._runtime.session is None:
            self._compacting = False
            chat.add_info_message("Agent not initialized", error=True)
            self._publish_boundary_event(
                "compaction_complete",
                boundary="compact",
                aborted=True,
                reason="Agent not initialized",
            )
            return

        try:
            result = await self._runtime.compact_now()
            self._compacting = False
            chat.add_compaction_message(result.tokens_before)
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", tokens_before=result.tokens_before
            )
        except Exception as e:
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="compact", aborted=True, reason=str(e)
            )
            # Surface compaction failures loudly: the session is at risk
            # because the next agent turn will continue accumulating context
            # past the model's actual window, eventually producing API 422s
            # on the main agent too. Bell + sticky status so the user can't
            # miss it; full error in the chat log.
            with contextlib.suppress(Exception):
                self.app.bell()
            chat.show_status("⚠ Compaction failed — context may overflow")
            chat.add_info_message(
                f"⚠ Compaction failed: {e}. The session was NOT compacted; "
                "either fix the config and retry /compact, or export the "
                "session and start a new one.",
                error=True,
            )
        finally:
            self._compacting = False

    def _handle_compactvision_command(self, args: str) -> None:
        """Manual, LLM-free vision compaction: redact all but the last image(s)."""
        chat = self.query_one("#chat-log", ChatLog)

        if self._is_running:
            chat.add_info_message("Cannot compact vision while agent is running", error=True)
            return
        if self._runtime.session is None:
            chat.add_info_message("No active session", error=True)
            return
        if not self._runtime.session.all_messages:
            chat.add_info_message("No conversation to compact", error=True)
            return

        keep_last: int | None = None
        requested = args.strip()
        if requested:
            try:
                keep_last = int(requested)
            except ValueError:
                chat.add_info_message(
                    f"Invalid keep count: {requested}. Usage: /compactvision [keep]", error=True
                )
                return
            if keep_last < 0:
                chat.add_info_message(f"Keep count must be >= 0, got {keep_last}", error=True)
                return

        try:
            result = self._runtime.compact_vision_now(keep_last)
        except Exception as e:
            chat.add_info_message(f"/compactvision failed: {e}", error=True)
            return

        if not result.fired:
            chat.add_info_message(
                f"Nothing to redact — {result.kept} image"
                f"{'s' if result.kept != 1 else ''} in context, all within the keep count"
            )
            return

        self._publish_boundary_event(
            "vision_compacted",
            boundary="compactvision",
            redacted=result.redacted,
            kept=result.kept,
        )
        chat.add_info_message(
            f"🖼 Vision compacted: {result.redacted} of {result.total_before} images "
            f"redacted from context, {result.kept} kept — the model now sees "
            "placeholders for the rest (re-readable via the read tool)"
        )

    def _handle_compacttools_command(self, args: str) -> None:
        """Manual, LLM-free tool call compaction: redact all but the last result(s)."""
        chat = self.query_one("#chat-log", ChatLog)

        if self._is_running:
            chat.add_info_message("Cannot compact tools while agent is running", error=True)
            return
        if self._runtime.session is None:
            chat.add_info_message("No active session", error=True)
            return
        if not self._runtime.session.all_messages:
            chat.add_info_message("No conversation to compact", error=True)
            return

        keep_last: int | None = None
        requested = args.strip()
        if requested:
            try:
                keep_last = int(requested)
            except ValueError:
                chat.add_info_message(
                    f"Invalid keep count: {requested}. Usage: /compacttools [keep]", error=True
                )
                return
            if keep_last < 0:
                chat.add_info_message(f"Keep count must be >= 0, got {keep_last}", error=True)
                return

        try:
            result = self._runtime.compact_tools_now(keep_last)
        except Exception as e:
            chat.add_info_message(f"/compacttools failed: {e}", error=True)
            return

        if not result.fired:
            chat.add_info_message(
                f"Nothing to redact — {result.kept} tool result"
                f"{'s' if result.kept != 1 else ''} in context, all within the keep count"
            )
            return

        self._publish_boundary_event(
            "tool_compacted",
            boundary="compacttools",
            redacted=result.redacted,
            kept=result.kept,
            chars_redacted=result.chars_redacted,
        )
        chat.add_info_message(
            f"🔧 Tool compacted: {result.redacted} of {result.total_before} results "
            f"(~{result.chars_redacted:,} chars) redacted from context, {result.kept} kept "
            "— the model now sees pointers for the rest (verbatim output stays "
            "in the session file; re-run a call if you need it again)"
        )

    def _handle_newshard_command(self, args: str) -> None:
        """Manual, LLM-free shard boundary — the provider-death escape hatch.

        Unlike /compact this needs no working model (and no compaction
        delegate): the summary is the operator/agent-provided text or a stub.
        """
        chat = self.query_one("#chat-log", ChatLog)

        if self._is_running:
            chat.add_info_message("Cannot rotate while agent is running", error=True)
            return
        if self._compacting:
            chat.add_info_message("Compaction already in progress", error=True)
            return
        session = self._runtime.session
        if session is None:
            chat.add_info_message("No active session", error=True)
            return
        if not session.active_entries:
            chat.add_info_message("No conversation to archive", error=True)
            return
        if not session.has_entries_since_last_compaction:
            chat.add_info_message(
                "Nothing new since the last boundary — refusing to write an empty shard",
                error=True,
            )
            return

        chat.show_spinner_status("Rotating shard...")
        self._compacting = True
        self._publish_boundary_event("compaction_start", boundary="newshard")
        try:
            result = self._runtime.rotate_now(args)
            self._compacting = False
            chat.add_compaction_message(result.tokens_before)
            suffix = (
                " — recovery briefing injected"
                if result.recovery_injected
                else " from the boundary summary"
            )
            chat.add_info_message(
                "Shard boundary rotated — previous segment archived, context now starts" + suffix
            )
            self._publish_boundary_event(
                "compaction_complete", boundary="newshard", tokens_before=result.tokens_before
            )
        except Exception as e:
            self._compacting = False
            self._publish_boundary_event(
                "compaction_complete", boundary="newshard", aborted=True, reason=str(e)
            )
            chat.add_info_message(f"/newshard failed: {e}", error=True)
        finally:
            self._compacting = False

    def _format_session_label(self, message: str) -> str:
        return " ".join(message.split())

    def _format_session_age(self, modified: datetime) -> str:
        now = datetime.now(UTC)
        delta = max(0, int((now - modified).total_seconds()))
        minutes = delta // 60
        hours = delta // 3600
        days = delta // 86400
        weeks = days // 7

        if minutes < 60:
            value, unit = minutes, "m"
        elif hours < 24:
            value, unit = hours, "h"
        elif days < 7:
            value, unit = days, "d"
        elif weeks < 52:
            value, unit = weeks, "w"
        else:
            value, unit = weeks // 52, "y"

        return f"{value:>2}{unit}"
