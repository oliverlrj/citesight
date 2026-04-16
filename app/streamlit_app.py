import os
import streamlit as st
from dotenv import load_dotenv
from citesight.pipeline import CiteSightPipeline

load_dotenv()

st.set_page_config(page_title="CiteSight", page_icon="🔬", layout="wide")
st.title("🔬 CiteSight — Scientific Information Retrieval")
st.caption("Grounded answers with verified citations. Every claim traced to its source.")

@st.cache_resource
def get_pipeline() -> CiteSightPipeline:
    api_key = os.environ.get("GEMINI_API_KEY", "")
    return CiteSightPipeline(gemini_api_key=api_key)

pipeline = get_pipeline()

# Sidebar — Paper Management
with st.sidebar:
    st.header("📚 Paper Index")
    indexed = pipeline.list_papers()
    if indexed:
        st.write(f"**{len(indexed)} paper(s) indexed:**")
        for p in indexed:
            st.caption(p)
    else:
        st.info("No papers indexed yet.")

    st.divider()
    st.subheader("Add Papers")

    arxiv_id_input = st.text_input("ArXiv ID (e.g. 2005.11401)")
    if st.button("Index by ID") and arxiv_id_input:
        with st.spinner(f"Indexing {arxiv_id_input}..."):
            titles = pipeline.ingest_paper_by_id(arxiv_id_input.strip())
        st.success(f"Indexed: {', '.join(titles)}")
        st.rerun()

    topic_input = st.text_input("Search & index by topic")
    if st.button("Search & Index") and topic_input:
        with st.spinner(f"Fetching papers on '{topic_input}'..."):
            titles = pipeline.ingest_query_papers(topic_input, max_papers=3)
        st.success(f"Indexed {len(titles)} new paper(s).")
        st.rerun()

# Main — Query
st.divider()
query = st.text_input(
    "Ask a research question:",
    placeholder="e.g. How does RAG reduce hallucination in language models?"
)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_answer(query: str):
    return pipeline.answer(query)

if st.button("Ask CiteSight", type="primary") and query:
    try:
        with st.spinner("Retrieving, generating, and verifying citations..."):
            result = cached_answer(query)
    except Exception as e:
        msg = str(e)
        if "429" in msg or "ResourceExhausted" in msg or "quota" in msg.lower():
            st.error(
                "Gemini API daily quota exhausted. "
                "The free tier resets at midnight Pacific time. "
                "Try again tomorrow or add billing to your Google AI project."
            )
        else:
            st.error(f"Error: {e}")
        st.stop()

    st.subheader("Summary")
    st.write(result.summary)
    st.caption(f"⏱ {result.elapsed_seconds}s | {len(result.verified_claims)} claims verified")

    st.divider()
    st.subheader("Verified Claims")

    if not result.verified_claims:
        st.warning("No claims generated. Try indexing more papers first.")
    else:
        for vc in result.verified_claims:
            score = result.confidence_scores.get(vc.claim.chunk_id, 0.0)
            verdict_color = {
                "SUPPORTED": "🟢",
                "PARTIAL": "🟡",
                "UNSUPPORTED": "🔴"
            }.get(vc.verdict, "⚪")

            with st.container(border=True):
                col1, col2 = st.columns([4, 1])
                with col1:
                    st.markdown(f"**{vc.claim.claim_text}**")
                with col2:
                    st.markdown(f"{verdict_color} **{vc.verdict}**")
                    st.progress(score, text=f"Confidence: {score:.0%}")

                st.caption(f"_{vc.rationale}_")

                with st.expander("📄 Source"):
                    st.markdown(
                        f"**{vc.claim.paper_title}**  \n"
                        f"*{', '.join(vc.claim.authors)}*  \n"
                        f"Section: `{vc.claim.section}`"
                    )
                    if vc.claim.doi:
                        st.markdown(f"DOI: `{vc.claim.doi}`")
                    st.markdown(f"[View on ArXiv]({vc.claim.arxiv_url})")
                    st.divider()
                    st.markdown("*Quoted text:*")
                    st.info(f'"{vc.claim.quoted_chunk}"')
