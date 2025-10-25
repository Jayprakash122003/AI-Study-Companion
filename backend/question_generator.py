from transformers import T5ForConditionalGeneration, T5Tokenizer

class QuestionGenerator:
    def __init__(self):
        print("Loading question generation model...")
        try:
            # Using a reliable T5 model specifically trained for question generation
            model_name = "mrm8488/t5-base-finetuned-question-generation-ap"
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            print("Question generation model loaded!")
        except Exception as e:
            print(f"Error loading primary model: {e}")
            print("Loading fallback model...")
            # Fallback to base T5 model
            self.model = T5ForConditionalGeneration.from_pretrained("t5-small")
            self.tokenizer = T5Tokenizer.from_pretrained("t5-small")
            print("Fallback model loaded!")
    
    def generate_questions(self, text, num_questions=5):
        """Generate questions from text"""
        try:
            questions = []
            
            # Split text into meaningful chunks
            sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 30]
            
            if not sentences:
                return [
                    "What is the main topic of this text?",
                    "Can you explain the key concepts?",
                    "What are the important details mentioned?",
                    "How would you summarize this information?",
                    "What conclusions can be drawn from this text?"
                ]
            
            # Generate questions from different parts of the text
            for i, sentence in enumerate(sentences[:num_questions]):
                # Format: "generate question: <text>"
                input_text = f"generate question: {sentence}"
                
                # Tokenize
                input_ids = self.tokenizer.encode(
                    input_text, 
                    return_tensors="pt",
                    max_length=512,
                    truncation=True
                )
                
                # Generate
                outputs = self.model.generate(
                    input_ids,
                    max_length=64,
                    num_beams=4,
                    early_stopping=True,
                    no_repeat_ngram_size=2
                )
                
                # Decode
                question = self.tokenizer.decode(
                    outputs[0],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True
                )
                
                # Add question mark if missing
                if question and not question.endswith('?'):
                    question += '?'
                
                if question:
                    questions.append(question)
            
            # If no questions were generated, return defaults
            if len(questions) == 0:
                questions = [
                    "What is the main topic discussed in this text?",
                    "Can you explain the key concepts presented?",
                    "What are the most important details mentioned?",
                    "How would you summarize this information?",
                    "What can we learn from this text?"
                ]
            
            # Return exactly num_questions
            return questions[:num_questions]
            
        except Exception as e:
            print(f"Error generating questions: {e}")
            # Return fallback questions on error
            return [
                "What is the main topic of this text?",
                "Can you explain the key concepts?",
                "What are the important details?",
                "How would you summarize this?",
                "What are the key takeaways?"
            ][:num_questions]
