# Streamlit RAG Test Quick Reference

This file is added to provide predictable test content for your RAG assistant.

## Core command

Run a Streamlit app from terminal:

`streamlit run app.py`

## Chat UI elements

- `st.chat_message(role)` creates a chat message container.
- `st.chat_input(prompt)` adds a bottom chat input box.

## Session state

- Use `st.session_state` to persist data across reruns.
- Example use cases: chat history, selected options, cached results.

## Multipage apps

- Put additional pages inside a `pages/` directory.
- Streamlit automatically creates navigation for page files.

## Caching

- `st.cache_data` is useful for caching data transformations and query results.
- `st.cache_resource` is useful for caching long-lived resources (for example, model or DB clients).
