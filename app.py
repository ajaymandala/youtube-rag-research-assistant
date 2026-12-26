from pathlib import Path
import streamlit as st
from rag import *

st.set_page_config(page_title="VideoNotes | Transcript Research",page_icon="🎬",layout="wide")
st.title("VideoNotes")
st.caption("Search video transcripts, inspect evidence and jump to source timestamps.")
if "sources" not in st.session_state:
    st.session_state.sources = {}

def add_source(title, segments, vid=""):
    st.session_state.sources[title] = chunk_segments(segments,title,vid,max_chars=420,overlap=1)

with st.sidebar:
    st.header("Transcript library")
    if st.button("Load sample lessons",use_container_width=True):
        for file in sorted(Path(__file__).parent.glob("sample_*.txt")):
            add_source(file.stem.removeprefix("sample_").replace("_"," ").title(),parse_captions(file.read_text()))
    url = st.text_input("YouTube video URL (optional)")
    title = st.text_input("Transcript title",placeholder="My video")
    uploaded = st.file_uploader("Upload captions (.srt, .vtt, .txt)",type=["srt","vtt","txt"])
    if st.button("Add uploaded captions",use_container_width=True):
        try:
            if not uploaded:
                raise ValueError("Please choose a caption file.")
            vid = video_id(url) if url.strip() else ""
            add_source(title.strip() or uploaded.name,parse_captions(uploaded.getvalue().decode("utf-8-sig")),vid)
            st.success("Transcript indexed.")
        except Exception as exc:
            st.error(str(exc))
    if st.button("Fetch YouTube captions",use_container_width=True):
        try:
            vid, segments = fetch_captions(url)
            if not segments:
                raise ValueError("No usable captions.")
            add_source(title.strip() or vid,segments,vid)
            st.success("Transcript indexed.")
        except Exception:
            st.error("Captions unavailable or blocked. Try uploading an SRT, VTT or timestamped text file.")
    if st.session_state.sources:
        remove = st.selectbox("Remove a transcript",list(st.session_state.sources),index=None)
        if st.button("Remove selected",disabled=not remove):
            st.session_state.sources.pop(remove,None)
            st.rerun()
    st.divider()
    mode = st.radio("Answer mode",["Offline evidence","OpenAI generation"])
    key = st.text_input("API key",type="password") if mode=="OpenAI generation" else None
    model = st.text_input("Model",value="gpt-4o-mini") if key else None
    k = st.slider("Evidence passages",2,6,4)

sources=st.session_state.sources
chunks=[c for values in sources.values() for c in values]
a,b=st.columns(2)
a.metric("Transcripts",len(sources))
b.metric("Indexed passages",len(chunks))
if not chunks:
    st.info("Load sample lessons or add your own captions to get started.")
else:
    selected=st.multiselect("Search transcripts",list(sources),default=list(sources))
    question=st.text_input("Ask a question",placeholder="What causes a low delivery SLA?")
    if st.button("Find answer",type="primary",disabled=not question.strip() or not selected):
        hits=Index([c for t in selected for c in sources[t]]).search(question,k)
        st.subheader("Answer")
        try:
            answer = llm_answer(question,hits,key,model) if mode=="OpenAI generation" else extract_answer(question,hits)
            st.markdown(answer)
        except Exception:
            st.warning("Generation failed. Showing offline transcript evidence instead.")
            st.markdown(extract_answer(question,hits))
        st.subheader("Retrieved evidence")
        if not hits:
            st.caption("No passages met the similarity threshold.")
        for i,(c,score) in enumerate(hits,1):
            with st.expander(f"S{i} · {c.title} · {clock(c.start)} · similarity {score:.2f}",expanded=i==1):
                st.write(c.text)
                if c.url: st.link_button("Open at timestamp",c.url)
                else: st.caption("Practice transcript — no external video linked.")
