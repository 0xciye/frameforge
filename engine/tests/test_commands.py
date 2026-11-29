"""Ensure the Rust Tauri allowlist and the Python engine command dispatcher never drift."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ENGINE_ROOT.parent
sys.path.insert(0, str(ENGINE_ROOT))

import frameforge_engine


def _rust_allowlist_commands() -> set[str]:
    source = (REPO_ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    fn_start = source.index("fn validate_request(")
    match_start = source.index("match command {", fn_start)
    # Walk brace depth from `match command {` so nested matches inside arms are ignored.
    depth = 0
    commands: set[str] = set()
    i = source.index("{", match_start)
    in_string = False
    escaped = False
    line_comment = False
    arm_buffer: list[str] = []
    while i < len(source):
        ch = source[i]
        if line_comment:
            if ch == "\n":
                line_comment = False
            i += 1
            continue
        if in_string:
            if depth == 1:
                arm_buffer.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == "/" and i + 1 < len(source) and source[i + 1] == "/":
            line_comment = True
            i += 2
            continue
        if ch == '"':
            in_string = True
            if depth == 1:
                arm_buffer.append(ch)
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                break
        elif depth == 1:
            if ch == "=" and i + 1 < len(source) and source[i + 1] == ">":
                pattern = "".join(arm_buffer).strip()
                arm_buffer.clear()
                if pattern and not pattern.startswith("_"):
                    commands.update(re.findall(r'"([^"]+)"', pattern))
                i += 2
                continue
            if ch in {",", ";"}:
                arm_buffer.clear()
            else:
                arm_buffer.append(ch)
        i += 1
    return commands


def test_rust_validate_request_matches_python_command_handlers() -> None:
    rust_commands = _rust_allowlist_commands()
    python_commands = set(frameforge_engine.COMMAND_HANDLERS)
    assert rust_commands == python_commands


def test_unknown_command_message_lists_exact_dispatcher_commands() -> None:
    response = frameforge_engine.handle_request({"id": "bad-1", "command": "not_a_real_command", "arguments": {}})
    assert response["ok"] is False
    assert response["error"]["code"] == "unknown_command"
    expected = "Supported commands: {0}.".format(", ".join(frameforge_engine.COMMAND_HANDLERS))
    assert response["error"]["message"] == expected
