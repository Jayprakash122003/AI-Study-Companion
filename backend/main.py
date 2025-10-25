from fastapi import FastAPI, UploadFile, File
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from summarizer import TextSummarizer
from question_generator import QuestionGenerator
from qa_chatbot import QAChatbot
from recommender import StudyRecommender

app = FastAPI(title="AI Study Companion API")

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize all models
print("Initializing AI models...")
summarizer = TextSummarizer()
question_gen = QuestionGenerator()
qa_bot = QAChatbot()
recommender = StudyRecommender()
print("All models ready!")

# Request models
class TextInput(BaseModel):
    text: str

class QuestionInput(BaseModel):
    question: str
    context: str

class TopicsInput(BaseModel):
    topics: list[str]

class RecommendInput(BaseModel):
    query: str

@app.get("/")
def home():
    return {"message": "AI Study Companion API is running!"}

@app.post("/summarize")
def summarize(input: TextInput):
    summary = summarizer.summarize_text(input.text)
    return {"summary": summary}

@app.post("/generate-questions")
def generate_questions(input: TextInput):
    questions = question_gen.generate_questions(input.text)
    return {"questions": questions}

@app.post("/ask")
def ask_question(input: QuestionInput):
    answer = qa_bot.answer_question(input.question, input.context)
    return answer

@app.post("/add-topics")
def add_topics(input: TopicsInput):
    recommender.add_topics(input.topics)
    return {"message": f"Added {len(input.topics)} topics"}

@app.post("/recommend")
def get_recommendations(input: RecommendInput):
    recommendations = recommender.get_recommendations(input.query)
    return {"recommendations": recommendations}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
