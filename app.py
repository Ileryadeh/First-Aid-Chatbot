"""Streamlit UI for the first aid chatbot."""

import streamlit as st

st.set_page_config(page_title="First Aid Chatbot")
st.title("First Aid Chatbot")
st.caption("General first aid information only, not medical advice. In an emergency call 911 or 143.")

question = st.text_input("Ask a first aid question")
if question:
    st.info("Pipeline not implemented yet.")
