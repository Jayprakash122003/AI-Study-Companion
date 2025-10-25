from sentence_transformers import SentenceTransformer
import numpy as np

class StudyRecommender:
    def __init__(self):
        print("Loading recommendation model...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.topics = []
        self.topic_embeddings = []
        print("Recommendation model loaded!")
    
    def add_topics(self, topics_list):
        """Add study topics to recommendation system"""
        self.topics = topics_list
        self.topic_embeddings = self.model.encode(topics_list)
    
    def get_recommendations(self, user_query, top_k=3):
        """Get top recommendations based on user query"""
        if not self.topics:
            return ["No topics available yet"]
        
        query_embedding = self.model.encode([user_query])
        similarities = np.dot(query_embedding, self.topic_embeddings.T)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        return [self.topics[i] for i in top_indices]
