from transformers import pipeline

class TextSummarizer:
    def __init__(self):
        print("Loading summarization model...")
        self.summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
        print("Summarization model loaded!")
    
    def summarize_text(self, text, max_length=150, min_length=50):
        """Summarize long text into shorter version"""
        if len(text.split()) < 50:
            return text
        
        summary = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        return summary[0]['summary_text']
