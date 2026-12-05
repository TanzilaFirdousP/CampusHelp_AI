
import streamlit as st
import requests

# FastAPI backend address
API_URL = "http://localhost:8000/ask"

# Page configuration
st.set_page_config(
    page_title="CampusHelp AI",
    page_icon="🎓",
    layout="centered"
)

# Title and description
st.title("🎓 CampusHelp AI")
st.write(
    "Your campus handbook assistant. "
    "Ask questions and get answers grounded in the handbook."
)

st.divider()

# Search mode selection
search_modes = {
    "No RAG (Vanilla LLM)": "none",
    "Keyword Search": "keyword",
    "Semantic Search": "semantic",
    "Hybrid Search": "hybrid"
}

selected_mode = st.selectbox(
    "Choose Search Mode",
    options=list(search_modes.keys())
)

# Question input
question = st.text_area(
    "Ask your question",
    placeholder="e.g. What is the minimum attendance required?",
    height=100
)

# Ask button
if st.button("Ask", type="primary"):
    if not question.strip():
        st.warning("Please enter a question.")

    else:
        payload = {
            "query": question,
            "search_mode": search_modes[selected_mode]
        }

        try:
            with st.spinner("Thinking..."):
                response = requests.post(
                    API_URL,
                    json=payload,
                    timeout=120
                )

            response.raise_for_status()
            data = response.json()

            # Display answer
            st.subheader("Answer")
            st.markdown(data["answer"])

            # Display retrieved sources
            with st.expander("View Retrieved Sources"):
                sources = data.get("sources", [])

                if sources:
                    for source in sources:
                        st.markdown(f"**{source['id']}**")
                        st.write(source["text"])
                        st.divider()
                else:
                    st.info("No sources were retrieved for this question.")

        except requests.exceptions.ConnectionError:
            st.error(
                "Could not connect to the backend. "
                "Make sure FastAPI is running."
            )

        except requests.exceptions.Timeout:
            st.error("The request took too long. Please try again.")

        except requests.exceptions.HTTPError as e:
            st.error(f"Backend returned an error: {e}")

        except Exception as e:
            st.error(f"Something went wrong: {e}")
