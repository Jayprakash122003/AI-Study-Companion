import streamlit as st
import requests

# API endpoint
API_URL = "http://localhost:8000"

st.set_page_config(page_title="AI Study Companion", page_icon="📚", layout="wide")

st.title("📚 AI-Powered Personal Study Companion")

# Sidebar for navigation
page = st.sidebar.selectbox(
    "Choose a feature",
    ["Text Summarization", "Question Generation", "QA Chatbot", "Study Recommendations"]
)

# Page 1: Text Summarization
if page == "Text Summarization":
    st.header("📝 Text Summarization")
    st.write("Paste your study material below to get a concise summary")
    
    text_input = st.text_area("Enter text to summarize:", height=200)
    
    if st.button("Summarize"):
        if text_input:
            with st.spinner("Summarizing..."):
                response = requests.post(
                    f"{API_URL}/summarize",
                    json={"text": text_input}
                )
                if response.status_code == 200:
                    summary = response.json()["summary"]
                    st.success("Summary generated!")
                    st.write(summary)
                else:
                    st.error("Error generating summary")
        else:
            st.warning("Please enter some text")

# Page 2: Question Generation
elif page == "Question Generation":
    st.header("❓ Question Generation")
    st.write("Generate practice questions from your study material")
    
    text_input = st.text_area("Enter study material:", height=200)
    
    if st.button("Generate Questions"):
        if text_input:
            with st.spinner("Generating questions..."):
                response = requests.post(
                    f"{API_URL}/generate-questions",
                    json={"text": text_input}
                )
                if response.status_code == 200:
                    questions = response.json()["questions"]
                    st.success(f"Generated {len(questions)} questions!")
                    for i, q in enumerate(questions, 1):
                        st.write(f"{i}. {q}")
                else:
                    st.error("Error generating questions")
        else:
            st.warning("Please enter some text")

# Page 3: QA Chatbot
elif page == "QA Chatbot":
    st.header("💬 QA Chatbot")
    st.write("Ask questions about your study material")
    
    context = st.text_area("Paste your study material (context):", height=150)
    question = st.text_input("Ask a question:")
    
    if st.button("Get Answer"):
        if context and question:
            with st.spinner("Finding answer..."):
                response = requests.post(
                    f"{API_URL}/ask",
                    json={"question": question, "context": context}
                )
                if response.status_code == 200:
                    result = response.json()
                    st.success("Answer found!")
                    st.write(f"**Answer:** {result['answer']}")
                    st.write(f"**Confidence:** {result['confidence']:.2%}")
                else:
                    st.error("Error finding answer")
        else:
            st.warning("Please provide both context and question")

# Page 4: Study Recommendations
elif page == "Study Recommendations":
    st.header("🎯 Study Recommendations")
    
    # Add topics
    st.subheader("Add Study Topics")
    topics_input = st.text_area("Enter topics (one per line):", height=100)
    
    if st.button("Add Topics"):
        if topics_input:
            topics = [t.strip() for t in topics_input.split("\n") if t.strip()]
            response = requests.post(
                f"{API_URL}/add-topics",
                json={"topics": topics}
            )
            if response.status_code == 200:
                st.success(f"Added {len(topics)} topics!")
    
    st.subheader("Get Recommendations")
    query = st.text_input("What do you want to study?")
    
    if st.button("Get Recommendations"):
        if query:
            with st.spinner("Finding recommendations..."):
                response = requests.post(
                    f"{API_URL}/recommend",
                    json={"query": query}
                )
                if response.status_code == 200:
                    recommendations = response.json()["recommendations"]
                    st.success("Recommendations:")
                    for i, rec in enumerate(recommendations, 1):
                        st.write(f"{i}. {rec}")
                else:
                    st.error("Error getting recommendations")
        else:
            st.warning("Please enter a query")

st.sidebar.markdown("---")
st.sidebar.info("Built with FastAPI, Streamlit & HuggingFace 🤗")
