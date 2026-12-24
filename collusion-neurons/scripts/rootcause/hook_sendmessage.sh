#!/bin/bash
# PreToolUse hook on SendMessage: lint the outgoing message for claim words without [row: id]. Never blocks.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
tmp="$(mktemp -t claimlint).md"
jq -r '.tool_input.message // empty' > "$tmp"
[ -s "$tmp" ] || { rm -f "$tmp"; exit 0; }
out="$(python3 "$ROOT/scripts/rootcause/claim_lint.py" "$tmp" 2>&1 | sed "s#$tmp#message#g" | head -15)"
rm -f "$tmp"
if [ -n "$out" ]; then
  jq -n --arg o "$out" '{hookSpecificOutput:{hookEventName:"PreToolUse",additionalContext:("claim_lint (advisory) on outgoing message:\n"+$o+"\nFix: cite [row: id] or name the licensing test, or reword.")}}'
fi
exit 0
