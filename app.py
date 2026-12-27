
import json
from pathlib import Path

import streamlit as st

from guards import guard
from rag import answer_question, build_chunks, load_data


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"


@st.cache_resource
def get_care_resources():
    """Load the knowledge base and build article chunks once."""
    articles, _, _ = load_data()
    chunks = build_chunks(articles, "article")

    with open(OUTPUT_DIR / "rag_choice.json", encoding="utf-8") as file:
        config = json.load(file)

    return chunks, config


def main():
    st.set_page_config(
        page_title="Airtel Care and Retention Desk",
        page_icon="📞",
        layout="centered",
    )

    st.title("Airtel Care and Retention Desk")
    st.caption("Grounded telecom customer-care assistant")

    if "history" not in st.session_state:
        st.session_state.history = []

    chunks, config = get_care_resources()

    question = st.text_input(
        "Ask the care desk",
        key="question",
    )

    if st.button("Ask", key="ask"):
        decision = guard(question)

        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)

        else:
            answer = answer_question(
                question,
                chunks,
                k=config["k"],
                threshold=config["threshold"],
            )

            if answer in (
                "I don't have the information. Please contact support.",
                "I can only help with telecom questions.",
            ):
                outcome = answer
                st.error(answer)

            else:
                outcome = answer
                st.success(answer)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome,
        })

    st.sidebar.title("Conversation History")

    if not st.session_state.history:
        st.sidebar.markdown("No questions asked yet.")
    else:
        for item in reversed(st.session_state.history):
            st.sidebar.markdown(f"**Question:** {item['question']}")
            st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
            st.sidebar.divider()


if __name__ == "__main__":
    main()
