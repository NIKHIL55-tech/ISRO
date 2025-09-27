# streamlit_app.py

import streamlit as st
import requests

st.title("🚀 MOSDAC AI HelpBot")
st.markdown("Ask any question related to MOSDAC satellite data!")

user_query = st.text_input("Enter your question")

if st.button("Ask"):
    if user_query.strip():
        with st.spinner("Thinking..."):
            try:
                # First try the /answer endpoint for RAG + LLM
                resp = requests.post(
                    "http://localhost:8000/answer",
                    json={"query": user_query, "top_k": 5}
                )
                data = resp.json()
                if resp.ok and isinstance(data, dict) and data.get("answer"):
                    st.markdown("### Answer")
                    st.write(data["answer"])

                    # Show citations/sources if available
                    sources = data.get("sources", [])
                    if sources:
                        st.markdown("### Sources")
                        for i, src in enumerate(sources, 1):
                            st.write(f"{i}. {src}")

                    # Optionally show top results
                    if data.get("search", {}).get("results"):
                        with st.expander("View retrieved passages"):
                            for r in data["search"]["results"]:
                                st.write(r.get("text", ""))
                                st.caption(f"Score: {r.get('score', 0):.3f}")
                else:
                    # Fallback to /search if /answer fails
                    sresp = requests.post(
                        "http://localhost:8000/search",
                        json={"query": user_query, "top_k": 5}
                    )
                    sdata = sresp.json()
                    st.markdown("### Top Results (Fallback)")
                    if sresp.ok and isinstance(sdata, dict) and sdata.get("results"):
                        for r in sdata["results"]:
                            st.write(r.get("text", ""))
                            st.caption(f"Score: {r.get('score', 0):.3f}")
                    else:
                        st.warning("No results found.")
            except Exception as e:
                st.error(f"Error: {e}")
