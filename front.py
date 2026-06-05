import streamlit as st
import requests

api_url = "http://127.0.0.1:8000/predict"


st.title("IMDB text model")
st.write("Введите текст")


user_input = st.text_area("Введите текст:")


if st.button("Классифицировать"):
    if user_input.strip():
        response = requests.post(api_url, json={"word": user_input})
        if response.status_code == 200:
            data = response.json()
            if data["class"] == "positive":
                st.success(f"class: {data['class']}")
            else:
                st.error(f"class: {data['class']}")
            st.markdown(f" Переведённый текст: {data['translated']}")
        else:
            st.error("Ошибка подключения к API серверу")
    else:
        st.warning("введите текст")


