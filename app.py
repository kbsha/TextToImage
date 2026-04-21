import streamlit as st
import os
from huggingface_hub import InferenceClient

# -----------------------------
# PAGE SETUP
# -----------------------------
st.set_page_config(page_title="Text to Image AI", layout="centered")
st.title("🎨 Text → Image Generator (Pro)")

# -----------------------------
# LOAD TOKEN
# -----------------------------
HF_TOKEN = os.getenv("HF_TOKEN") or st.secrets.get("HF_TOKEN")

if not HF_TOKEN:
    st.error("❌ HF_TOKEN is missing. Add it in Secrets.")
    st.stop()

# -----------------------------
# HUGGING FACE CLIENT
# -----------------------------
client = InferenceClient(
    provider="nscale",
    api_key=HF_TOKEN,
)

# -----------------------------
# UI INPUT
# -----------------------------
prompt = st.text_input("Enter your prompt (e.g. astronaut riding a horse)")

# -----------------------------
# GENERATE IMAGE
# -----------------------------
if st.button("Generate Image"):
    if not prompt:
        st.warning("Please enter a prompt")
    else:
        with st.spinner("Generating image... ⏳"):
            try:
                image = client.text_to_image(
                    prompt,
                    model="stabilityai/stable-diffusion-xl-base-1.0",
                )

                st.image(image, caption=prompt)
                st.success("Done 🎉")

            except Exception as e:
                st.error("Error generating image:")
                st.write(str(e))