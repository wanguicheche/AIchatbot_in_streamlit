import streamlit as st
from transformers import pipeline

# ---------------------------
# Streamlit App Configuration
# ---------------------------
st.set_page_config(page_title="Chatbot", page_icon="🤖")

st.title("🤖 Chatbot")
st.caption("Ask me anything about software engineering!")

# ---------------------------
# Model Loader
# ---------------------------
@st.cache_resource
def load_text_generation_model():
    # Use a dialogue-tuned model instead of plain GPT-2
    text_generator = pipeline("text-generation", model="microsoft/DialoGPT-medium")
    text_generator.tokenizer.pad_token = text_generator.tokenizer.eos_token
    return text_generator

# ---------------------------
# System Instructions
# ---------------------------
SYSTEM_INSTRUCTIONS = (
    "You are a helpful assistant for software engineering.\n"
    "Answer concisely and to the point.\n"
    "Use markdown to format your answers.\n"
    "Use block text as well.\n"
)

# ---------------------------
# Build conversation prompt
# ---------------------------
def build_conversation_prompt(chat_history, user_question):
    """
    Builds a cleaner, more natural prompt for DialoGPT.
    """
    formatted_conversation = []
    for previous_question, previous_answer in chat_history:
        formatted_conversation.append(f"User: {previous_question}\nBot: {previous_answer}")
    formatted_conversation.append(f"User: {user_question}\nBot:")
    return "\n".join(formatted_conversation)

# ---------------------------
# Sidebar Controls
# ---------------------------
with st.sidebar:
    st.header("⚙️ Model Configuration")
    max_new_tokens = st.slider("Max New Tokens", min_value=10, max_value=500, value=100, step=10)
    temperature = st.slider("Temperature", min_value=0.1, max_value=1.0, value=0.7, step=0.1)
    if st.button("🧹 Clear Conversation"):
        st.session_state['chat_history'] = []
        st.success("Conversation cleared!")

# ---------------------------
# Initialize Chat History
# ---------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------
# Display Chat History
# ---------------------------
for user_message, ai_reply in st.session_state.chat_history:
    st.chat_message("user").markdown(user_message)
    st.chat_message("assistant").markdown(ai_reply)

# ---------------------------
# User Input
# ---------------------------
user_input = st.chat_input("Ask me anything about software engineering!")

if user_input:
    st.chat_message("user").markdown(user_input)
    with st.spinner("Thinking..."):
        prompt_text = build_conversation_prompt(st.session_state.chat_history, user_input)

        generation_output = text_generator(
            prompt_text,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=text_generator.tokenizer.eos_token_id,
            eos_token_id=text_generator.tokenizer.eos_token_id
        )[0]["generated_text"]

        # Extract model response
        if "Assistant:" in generation_output:
            ai_response = generation_output.split("Assistant:")[-1].strip()
        else:
            ai_response = generation_output.strip()

    st.chat_message("assistant").markdown(ai_response)
    st.session_state.chat_history.append((user_input, ai_response))
