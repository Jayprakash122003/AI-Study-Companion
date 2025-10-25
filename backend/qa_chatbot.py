from transformers import pipeline

class QAChatbot:
    def __init__(self):
        print("Loading QA model...")
        self.qa_pipeline = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
        print("QA model loaded!")
    
    def answer_question(self, question, context):
        """Answer question based on provided context"""
        result = self.qa_pipeline(question=question, context=context)
        return {
            "answer": result['answer'],
            "confidence": result['score']
        }
