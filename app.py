"""app.py - Streamlit screens for the offline notebook app.
Run with:  streamlit run app.py
"""
import re
from datetime import datetime

import ollama
import streamlit as st

import config
import db
import llm
import ppt
import rag

st.set_page_config(page_title="Offline Notebook", page_icon="📓",
                   layout="wide")
db.init_db()

ALL_SOURCES = "All sources"

# ---------- session state ----------
st.session_state.setdefault("up_key", 0)      # resets the file uploader
st.session_state.setdefault("flash", [])      # messages shown after a rerun
st.session_state.setdefault("results", {})    # generated summaries, FAQs, decks


# ---------- helpers ----------
def friendly_error(e):
    msg = str(e)
    low = msg.lower()
    if "connect" in low or "refused" in low or isinstance(e, ConnectionError):
        return ("Could not reach Ollama. Open the Ollama app from the Start "
                "menu, wait a few seconds, and try again.")
    if "not found" in low and "model" in low:
        return (f"A model is missing: {msg}. Run `ollama list` to see what "
                "is installed, and check config.py.")
    return msg


def installed_models():
    """Names of models Ollama has, or None if Ollama can't be reached."""
    try:
        resp = ollama.list()
        names = set()
        for m in resp["models"]:
            name = getattr(m, "model", None) or m.get("model") or m.get("name")
            if name:
                names.add(name)
        return names
    except Exception:
        return None


def has_model(names, wanted):
    return wanted in names or f"{wanted}:latest" in names


def flash(kind, text):
    st.session_state.flash.append((kind, text))


def show_flash():
    for kind, text in st.session_state.flash:
        getattr(st, kind)(text)
    st.session_state.flash = []


def scope_picker(label, sources, key):
    """Returns a source_id, or None for 'All sources'."""
    names = {s["id"]: s["filename"] for s in sources}
    choice = st.selectbox(label, [ALL_SOURCES] + list(names),
                          format_func=lambda x: x if x == ALL_SOURCES
                          else names[x], key=key)
    return None if choice == ALL_SOURCES else choice


def sources_footer(sources):
    seen, parts = set(), []
    for s in sources:
        label = s["filename"] + (f" p.{s['page']}" if s["page"] else "")
        if label not in seen:
            seen.add(label)
            parts.append(label)
    return "_Sources: " + ", ".join(parts) + "_" if parts else ""


def show_source_chunks(sources):
    with st.expander("Show the passages used"):
        for s in sources:
            page = f", page {s['page']}" if s["page"] else ""
            st.markdown(f"**[{s['n']}] {s['filename']}{page}**")
            st.caption(s["text"])


# ---------- sidebar callbacks ----------
def cb_create():
    name = st.session_state.get("new_name", "").strip()
    if name:
        st.session_state.nb_id = db.create_notebook(name)
        st.session_state.new_name = ""


def cb_rename(nb_id):
    new = st.session_state.get("rename_to", "").strip()
    if new:
        db.rename_notebook(nb_id, new)


def cb_delete_notebook(nb_id):
    rag.close_notebook(nb_id)
    db.delete_notebook(nb_id)
    st.session_state.pop("nb_id", None)
    st.session_state.results = {
        k: v for k, v in st.session_state.results.items() if k[0] != nb_id}


def cb_delete_source(nb_id, source_id):
    try:
        rag.remove_source(nb_id, source_id)
    except Exception as e:
        flash("error", f"Could not delete source: {friendly_error(e)}")


def cb_clear_chat(nb_id):
    db.clear_messages(nb_id)


# ---------- sidebar ----------
notebooks = db.list_notebooks()
ids = [n["id"] for n in notebooks]
names = {n["id"]: n["name"] for n in notebooks}

with st.sidebar:
    st.title("📓 Notebooks")
    if ids:
        if st.session_state.get("nb_id") not in ids:
            st.session_state.nb_id = ids[0]
        st.radio("Your notebooks", ids, format_func=lambda i: names[i],
                 key="nb_id", label_visibility="collapsed")
    else:
        st.info("No notebooks yet. Create your first one below.")

    st.text_input("New notebook name", key="new_name")
    st.button("➕ Create notebook", on_click=cb_create,
              use_container_width=True)

    if ids:
        nb_id = st.session_state.nb_id
        with st.expander("Rename or delete this notebook"):
            st.text_input("New name", value=names[nb_id], key="rename_to")
            st.button("Rename", on_click=cb_rename, args=(nb_id,))
            st.divider()
            sure = st.checkbox("Yes, delete this notebook and all its files",
                               key=f"sure_{nb_id}")
            st.button("🗑 Delete notebook", on_click=cb_delete_notebook,
                      args=(nb_id,), disabled=not sure)

    st.divider()
    models = installed_models()
    if models is None:
        st.error("Ollama is not running. Open the Ollama app.")
    else:
        for wanted in (config.CHAT_MODEL, config.EMBED_MODEL):
            if has_model(models, wanted):
                st.caption(f"✅ {wanted}")
            else:
                st.warning(f"Model missing: {wanted}")

# ---------- main area ----------
if not ids:
    st.header("Offline Notebook")
    st.write("Create a notebook in the sidebar, add your files, then ask "
             "questions, get summaries and FAQs, or make slides. "
             "Everything runs on this computer.")
    st.stop()

nb = st.session_state.nb_id
sources = db.list_sources(nb)
st.header(names[nb])
show_flash()

tab_src, tab_chat, tab_sum, tab_slides = st.tabs(
    ["📄 Sources", "💬 Chat", "📝 Summary & FAQ", "📊 Slides"])

# ===== Sources =====
with tab_src:
    files = st.file_uploader(
        "Add files (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True, key=f"up_{st.session_state.up_key}")
    if files and st.button("Add to notebook", type="primary"):
        for f in files:
            with st.spinner(f"Reading and indexing {f.name} ..."):
                sid, path = db.save_source_file(nb, f.name, f.getvalue())
                try:
                    n = rag.index_source(nb, sid, path, f.name)
                    flash("success", f"Added {f.name} ({n} chunks)")
                except Exception as e:
                    try:
                        rag.remove_source(nb, sid)
                    except Exception:
                        db.delete_source(nb, sid)
                    flash("error", f"{f.name}: {friendly_error(e)}")
        st.session_state.up_key += 1
        st.rerun()

    st.subheader(f"Sources ({len(sources)})")
    if not sources:
        st.caption("No sources yet.")
    for s in sources:
        c1, c2, c3 = st.columns([6, 3, 1])
        c1.write(s["filename"])
        c2.caption(f"{s['file_type'].upper()} · {s['chunk_count']} chunks")
        c3.button("🗑", key=f"del_{s['id']}", on_click=cb_delete_source,
                  args=(nb, s["id"]), help="Delete this source")

# ===== Chat =====
with tab_chat:
    if not sources:
        st.info("Add a source first, then ask questions here.")
    else:
        top1, top2 = st.columns([4, 1])
        with top1:
            scope = scope_picker("Ask about", sources, key=f"chat_scope_{nb}")
        top2.write("")
        top2.button("Clear chat", on_click=cb_clear_chat, args=(nb,))

        history = db.list_messages(nb)
        for m in history:
            with st.chat_message(m["role"]):
                st.markdown(m["text"])

        question = st.chat_input("Ask a question about this notebook")
        if question:
            with st.chat_message("user"):
                st.markdown(question)
            try:
                gen, used = llm.answer_question_stream(
                    nb, question, history, scope)
                with st.chat_message("assistant"):
                    answer = st.write_stream(gen)
                    if used:
                        show_source_chunks(used)
            except Exception as e:
                st.error(friendly_error(e))
            else:
                footer = sources_footer(used)
                db.add_message(nb, "user", question)
                db.add_message(nb, "assistant",
                               answer + (f"\n\n{footer}" if footer else ""))

# ===== Summary & FAQ =====
with tab_sum:
    if not sources:
        st.info("Add a source first.")
    else:
        scope = scope_picker("Use", sources, key=f"sum_scope_{nb}")
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Summary")
            if st.button("Summarize", key="btn_sum"):
                with st.spinner("Summarizing (long files take a while) ..."):
                    try:
                        st.session_state.results[(nb, "summary")] = \
                            llm.summarize(nb, scope)
                    except Exception as e:
                        st.error(friendly_error(e))
            text = st.session_state.results.get((nb, "summary"))
            if text:
                st.markdown(text)
                st.download_button("Download summary (.txt)", text,
                                   file_name="summary.txt")

        with col2:
            st.subheader("FAQs")
            n_faq = st.number_input("How many?", 3, 20, 8, key="n_faq")
            if st.button("Make FAQs", key="btn_faq"):
                with st.spinner("Writing FAQs ..."):
                    try:
                        st.session_state.results[(nb, "faqs")] = \
                            llm.make_faqs(nb, int(n_faq), scope)
                    except Exception as e:
                        st.error(friendly_error(e))
            faqs = st.session_state.results.get((nb, "faqs"))
            if faqs:
                for item in faqs:
                    with st.expander(item["q"]):
                        st.write(item["a"])
                as_text = "\n\n".join(
                    f"Q: {i['q']}\nA: {i['a']}" for i in faqs)
                st.download_button("Download FAQs (.txt)", as_text,
                                   file_name="faqs.txt")

# ===== Slides =====
with tab_slides:
    if not sources:
        st.info("Add a source first.")
    else:
        scope = scope_picker("Make slides from", sources,
                             key=f"slide_scope_{nb}")
        num = st.slider("Number of slides", 4, 15, 8)
        topic = st.text_input("Focus on (optional)",
                              placeholder="e.g. key findings")
        if st.button("Create PowerPoint", type="primary"):
            with st.spinner("Designing slides ..."):
                try:
                    outline = llm.slide_outline(nb, num, topic or None, scope)
                    safe = re.sub(r"[^A-Za-z0-9_-]+", "_",
                                  outline["title"])[:40] or "slides"
                    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = ppt.build_pptx(
                        outline, db.slides_dir(nb) / f"{safe}_{stamp}.pptx")
                    st.session_state.results[(nb, "deck")] = (outline, path)
                except Exception as e:
                    st.error(friendly_error(e))

        deck = st.session_state.results.get((nb, "deck"))
        if deck:
            outline, path = deck
            st.success(f"Created {path.name}")
            st.download_button(
                "⬇ Download PowerPoint", path.read_bytes(),
                file_name=path.name,
                mime="application/vnd.openxmlformats-officedocument."
                     "presentationml.presentation")
            st.subheader(outline["title"])
            for i, sl in enumerate(outline["slides"], 1):
                with st.expander(f"{i}. {sl['title']}"):
                    for b in sl["bullets"]:
                        st.markdown(f"- {b}")
                    if sl["notes"]:
                        st.caption(f"Notes: {sl['notes']}")

        old = sorted(db.slides_dir(nb).glob("*.pptx"), reverse=True)
        if old:
            with st.expander(f"Earlier decks ({len(old)})"):
                for f in old:
                    st.download_button(f.name, f.read_bytes(), file_name=f.name,
                                       key=f"old_{f.name}")
