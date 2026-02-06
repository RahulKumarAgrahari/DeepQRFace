import numpy as np

class ChaoticCancelableTransform:
    def __init__(self, secret_key):
        """
        secret_key: user-specific key (e.g., PIN or password)
        """
        self.secret_key = secret_key
        # Derive chaotic parameters from key
        self.r = 3.8 + (hash(secret_key) % 100) / 500  # [3.8, 4.0]
        self.x0 = (hash(secret_key + "init") % 1000) / 1000  # [0, 1]
    
    def generate_chaotic_sequence(self, length=256):
        """Generate chaotic sequence for transformation"""
        sequence = []
        x = self.x0
        for _ in range(length):
            x = self.r * x * (1 - x)  # Logistic map
            sequence.append(x)
        return np.array(sequence)
    
    def transform(self, embedding):
        """
        embedding: FaceNet output [256-D]
        Returns: Cancelable template [256-D]
        """
        # Generate chaotic sequence
        chaos_seq = self.generate_chaotic_sequence(len(embedding))
        
        # Method 1: Element-wise multiplication
        template = embedding * chaos_seq
        
        # Method 2: Chaotic permutation + scaling
        # indices = np.argsort(chaos_seq)
        # template = embedding[indices] * chaos_seq
        
        # Normalize
        template = template / np.linalg.norm(template)
        
        return template
    
    def verify(self, query_embedding, stored_template):
        """
        Verify without inverting transformation
        """
        query_template = self.transform(query_embedding)
        similarity = np.dot(query_template, stored_template)
        return similarity

# Usage
secret_key = "user_password_123"
transformer = ChaoticCancelableTransform(secret_key)

# Enrollment
face_embedding = facenet_model(face_image)  # [256-D]
cancelable_template = transformer.transform(face_embedding)

# Authentication
query_embedding = facenet_model(query_image)
score = transformer.verify(query_embedding, cancelable_template)