import streamlit as st
from openai import OpenAI

st.set_page_config(page_title="MLOps GenAI Chatbot", page_icon="🤖")
st.title("🤖 Локальный ИИ-ассистент инженерной команды")

client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="ollama")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Введите ваш запрос для ИИ-ассистента..."):
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        try:
            stream = client.chat.completions.create(
                model="mlops-bot",
                messages=st.session_state.messages,
                stream=True,
            )
            response_text = st.write_stream(stream)
        except Exception as error:
            st.session_state.messages.pop()
            st.error(f"Ошибка при получении ответа от Ollama: {error}")
            st.stop()

    st.session_state.messages.append({"role": "assistant", "content": response_text})
