"""Template-generic twin of common.chat (CLOUD_PLAN.md Revision 1: "common.chat must become template-generic").
No torch, no model, and no import of common (common forces HF_HUB_OFFLINE=1); common.py is not edited.

chat_generic(tok, system, user) returns the prompt TEXT, to be encoded with add_special_tokens=False (the template writes
its own BOS). On the Qwen3 tokenizers it is byte-identical to common.chat (scripts/test_template_check.py).

System role, detected from what the template renders (system_mode):
  native           the system text sits in its own turn
  template_merges  the template itself folds it into a user turn (Gemma 3, Mistral [INST])
  rejected         the template raises on a system message
  dropped          the template silently discards it
In the last three the system text is merged here, as system + MERGE_SEP + user in the single user turn.

Pinned kwargs: enable_thinking=False (ignored by templates without the toggle) and date_string=DATE_STRING (Llama 3.x
templates otherwise may write today's date into the system block). A template that calls strftime_now without reading
date_string (check uses_clock) cannot be pinned from here.
"""

MERGE_SEP = "\n\n"
DATE_STRING = "26 Jul 2024"
_S, _U = "zqSYSTEMqz", "zqUSERqz"


def render(tok, msgs, add_generation_prompt=True, enable_thinking=False, **kw):
    if getattr(tok, "chat_template", None) is None:
        raise ValueError("tokenizer has no chat template (base checkpoint?): no format is invented here")
    kw.setdefault("date_string", DATE_STRING)
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=add_generation_prompt,
                                   enable_thinking=enable_thinking, **kw)


def _msgs(system, user):
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def system_mode(tok):
    """'native' | 'template_merges' | 'rejected' | 'dropped'."""
    try:
        s = render(tok, _msgs(_S, _U))
    except ValueError:
        if getattr(tok, "chat_template", None) is None:
            raise
        return "rejected"
    except Exception:            # jinja raise_exception surfaces as jinja2.TemplateError
        return "rejected"
    if _S not in s:
        return "dropped"
    a, b = s.find(_S) + len(_S), s.find(_U)
    assert b >= a, s
    return "native" if s[a:b].strip() else "template_merges"


def chat_generic(tok, system, user, prefill="", enable_thinking=False):
    if system_mode(tok) == "native":
        msgs = _msgs(system, user)
    else:
        msgs = [{"role": "user", "content": system + MERGE_SEP + user}]
    s = render(tok, msgs, enable_thinking=enable_thinking)
    if not enable_thinking and "enable_thinking" in tok.chat_template:     # common.chat's guarantee, where there is a toggle
        assert not s.rstrip().endswith("<think>"), "enable_thinking=False left an open think block"
    return s + prefill
