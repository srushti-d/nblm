"""llm.py - every call to the chat model (Ollama) lives here.
Answers with source references, summaries, FAQs and slide outlines.
"""
import json

import ollama

import config
import rag

NO_SOURCES_MSG = "This notebook has no sources yet. Add a file first."

QA_SYSTEM = (
    "You answer questions using ONLY the numbered sources provided. "
    "Cite the sources you use like [1] or [2]. "
    "If the sources do not contain the answer, say: "
    "\"I could not find that in the sources.\" Do not use outside knowledge."
)


# ---------- low-level ----------
def _chat(messages, json_mode=False, stream=False):
    return ollama.chat(
        model=config.CHAT_MODEL,
        messages=messages,
        stream=stream,
        format="json" if json_mode else None,
        options={"num_ctx": config.NUM_CTX,
                 "temperature": config.TEMPERATURE},
    )


def _text(resp):
    return resp["message"]["content"].strip()


def _parse_json(raw):
    """Parse JSON from a model reply, tolerating code fences or extra text."""
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw.lower().startswith("json"):
            raw = raw[4:]
    start = min([i for i in (raw.find("{"), raw.find("[")) if i != -1],
                default=-1)
    end = max(raw.rfind("}"), raw.rfind("]"))
    if start == -1 or end == -1:
        raise ValueError("No JSON found in model reply")
    return json.loads(raw[start:end + 1])


def _json_call(prompt, system, tries=2):
    last = None
    for _ in range(tries):
        resp = _chat([{"role": "system", "content": system},
                      {"role": "user", "content": prompt}], json_mode=True)
        try:
            return _parse_json(_text(resp))
        except (ValueError, json.JSONDecodeError) as e:
            last = e
    raise ValueError(f"Model did not return valid JSON: {last}")


# ---------- question answering ----------
def _build_context(hits):
    parts = []
    for n, h in enumerate(hits, 1):
        page = f", page {h['page']}" if h["page"] else ""
        parts.append(f"[{n}] ({h['filename']}{page})\n{h['text']}")
    return "\n\n".join(parts)


def _qa_messages(question, hits, history):
    msgs = [{"role": "system", "content": QA_SYSTEM}]
    for m in (history or [])[-config.HISTORY_TURNS:]:
        msgs.append({"role": m["role"], "content": m["text"]})
    msgs.append({"role": "user", "content":
                 f"Sources:\n{_build_context(hits)}\n\nQuestion: {question}"})
    return msgs


def _source_list(hits):
    return [{"n": n, "filename": h["filename"], "page": h["page"],
             "text": h["text"]} for n, h in enumerate(hits, 1)]


def answer_question(notebook_id, question, history=None, source_id=None):
    """Return {'answer': str, 'sources': [...]}."""
    hits = rag.search(notebook_id, question, source_id=source_id)
    if not hits:
        return {"answer": NO_SOURCES_MSG, "sources": []}
    resp = _chat(_qa_messages(question, hits, history))
    return {"answer": _text(resp), "sources": _source_list(hits)}


def answer_question_stream(notebook_id, question, history=None,
                           source_id=None):
    """Return (token_generator, sources). Use with st.write_stream()."""
    hits = rag.search(notebook_id, question, source_id=source_id)
    if not hits:
        return iter([NO_SOURCES_MSG]), []
    stream = _chat(_qa_messages(question, hits, history), stream=True)

    def tokens():
        for chunk in stream:
            yield chunk["message"]["content"]

    return tokens(), _source_list(hits)


# ---------- summary ----------
def summarize(notebook_id, source_id=None):
    """Summarize a notebook or one source. Long text is summarized in parts,
    then the parts are combined."""
    text = rag.get_all_text(notebook_id, source_id, max_chars=48000)
    if not text.strip():
        return NO_SOURCES_MSG
    size = 6000
    parts = [text[i:i + size] for i in range(0, len(text), size)]
    sys_msg = ("Summarize the text clearly using only what it says. "
               "Use short paragraphs and bullet points for key facts.")
    partials = []
    for p in parts:
        resp = _chat([{"role": "system", "content": sys_msg},
                      {"role": "user", "content": p}])
        partials.append(_text(resp))
    if len(partials) == 1:
        return partials[0]
    combined = "\n\n".join(partials)
    resp = _chat([
        {"role": "system", "content":
         "Combine these partial summaries into one clear, well-organised "
         "summary. Remove repetition. Use only what is written."},
        {"role": "user", "content": combined}])
    return _text(resp)


# ---------- FAQs ----------
def make_faqs(notebook_id, n=8, source_id=None):
    """Return a list of {'q': ..., 'a': ...}."""
    text = rag.get_all_text(notebook_id, source_id, max_chars=12000)
    if not text.strip():
        return []
    system = ("You write FAQs from the given text only. Reply with JSON: "
              "{\"faqs\": [{\"q\": \"...\", \"a\": \"...\"}]}")
    data = _json_call(f"Write {n} useful FAQs from this text:\n\n{text}",
                      system)
    items = data.get("faqs", data) if isinstance(data, dict) else data
    return [{"q": str(i.get("q", "")).strip(), "a": str(i.get("a", "")).strip()}
            for i in items if isinstance(i, dict) and i.get("q")]


# ---------- slide outline ----------
def slide_outline(notebook_id, num_slides=8, topic=None, source_id=None):
    """Return {'title': str, 'slides': [{'title', 'bullets', 'notes'}]}."""
    text = rag.get_all_text(notebook_id, source_id, max_chars=12000)
    if not text.strip():
        raise ValueError(NO_SOURCES_MSG)
    system = (
        "You design presentation slides from the given text only. Reply with "
        "JSON: {\"title\": \"...\", \"slides\": [{\"title\": \"...\", "
        "\"bullets\": [\"...\"], \"notes\": \"...\"}]}. "
        "Each slide has 3 to 5 short bullets (under 15 words each)."
    )
    focus = f" Focus on: {topic}." if topic else ""
    data = _json_call(
        f"Make a {num_slides}-slide presentation.{focus}\n\nText:\n{text}",
        system)
    slides = []
    for s in data.get("slides", []):
        bullets = [str(b).strip() for b in s.get("bullets", []) if str(b).strip()]
        slides.append({"title": str(s.get("title", "Slide")).strip(),
                       "bullets": bullets,
                       "notes": str(s.get("notes", "")).strip()})
    if not slides:
        raise ValueError("The model returned no slides. Try again.")
    return {"title": str(data.get("title", "Presentation")).strip(),
            "slides": slides[:num_slides]}
