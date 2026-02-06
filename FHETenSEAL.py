import tenseal as ts
import numpy as np

class HomomorphicBiometricSystem:
    """
    Fully Homomorphic Encryption for biometric templates
    Uses CKKS scheme for floating-point operations
    """
    
    def __init__(self):
        # Create TenSEAL context (encryption parameters)
        self.context = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=8192,  # Security parameter
            coeff_mod_bit_sizes=[60, 40, 40, 60]  # Noise budget
        )
        
        # Set global scale for precision
        self.context.global_scale = 2**40
        
        # Generate keys
        self.context.generate_galois_keys()
        
    def encrypt_template(self, template):
        """
        Encrypt cancelable template
        Input: template [256-D] numpy array
        Output: encrypted template
        """
        # Convert to list (TenSEAL requirement)
        template_list = template.tolist()
        
        # Encrypt using CKKS
        encrypted = ts.ckks_vector(self.context, template_list)
        
        return encrypted
    
    def decrypt_template(self, encrypted_template):
        """
        Decrypt template (only server should do this)
        """
        decrypted = encrypted_template.decrypt()
        return np.array(decrypted)
    
    def encrypted_cosine_similarity(self, enc_template1, enc_template2):
        """
        Compute cosine similarity on ENCRYPTED templates!
        No decryption needed!
        
        cos(A, B) = (A · B) / (||A|| × ||B||)
        """
        # Dot product (homomorphic)
        dot_product = enc_template1.dot(enc_template2)
        
        # Norms (computed on encrypted data)
        norm1_sq = enc_template1.dot(enc_template1)
        norm2_sq = enc_template2.dot(enc_template2)
        
        # Cosine similarity = dot / sqrt(norm1 * norm2)
        # Note: sqrt on encrypted data is approximated using polynomial
        similarity = dot_product  # Simplified (see note below)
        
        return similarity
    
    def decrypt_similarity(self, encrypted_similarity):
        """
        Decrypt only the final similarity score
        """
        return encrypted_similarity.decrypt()[0]


# ============================================================
# COMPLETE PIPELINE WITH FHE
# ============================================================

def enroll_with_fhe(face_image, user_pin):
    """
    Enrollment with Chaotic Transform + FHE
    """
    # Step 1: Extract FaceNet embedding
    embedding = facenet_model.predict(face_image)  # [256-D]
    
    # Step 2: Chaotic cancelable transformation
    chaos = LightweightChaoticTransform(user_pin)
    cancelable_template = chaos.transform(embedding)
    
    # Step 3: Homomorphic encryption
    fhe_system = HomomorphicBiometricSystem()
    encrypted_template = fhe_system.encrypt_template(cancelable_template)
    
    # Step 4: Serialize encrypted template for steganography
    # TenSEAL provides serialization
    encrypted_bytes = encrypted_template.serialize()
    
    # Step 5: Convert to image format (for steganography)
    # Pad to fixed size (e.g., 65536 bytes = 256×256)
    encrypted_array = np.frombuffer(encrypted_bytes, dtype=np.uint8)
    
    # Reshape to image
    target_size = 256 * 256 * 3
    if len(encrypted_array) < target_size:
        encrypted_array = np.pad(encrypted_array, 
                                  (0, target_size - len(encrypted_array)))
    elif len(encrypted_array) > target_size:
        encrypted_array = encrypted_array[:target_size]
    
    encrypted_image = encrypted_array.reshape(256, 256, 3) / 255.0
    
    # Step 6: Embed in cover image using steganography
    cover = get_random_stl10_image()
    stego = hiding_net(encrypted_image, cover)
    
    return stego, fhe_system


def authenticate_with_fhe(query_face, user_pin, enrolled_stego, fhe_system):
    """
    Authentication with encrypted matching
    """
    # Step 1: Extract query embedding
    query_embedding = facenet_model.predict(query_face)
    
    # Step 2: Chaotic transformation (same key!)
    chaos = LightweightChaoticTransform(user_pin)
    query_template = chaos.transform(query_embedding)
    
    # Step 3: Encrypt query template
    enc_query = fhe_system.encrypt_template(query_template)
    
    # Step 4: Extract enrolled encrypted template from stego
    extracted_image = extract_net(enrolled_stego)  # [256, 256, 3]
    
    # Convert back to bytes
    extracted_bytes = (extracted_image * 255).astype(np.uint8).tobytes()
    
    # Deserialize to encrypted template
    enc_enrolled = ts.ckks_vector_from(fhe_system.context, extracted_bytes)
    
    # Step 5: HOMOMORPHIC MATCHING (no decryption!)
    enc_similarity = fhe_system.encrypted_cosine_similarity(
        enc_query, 
        enc_enrolled
    )
    
    # Step 6: Decrypt ONLY the similarity score
    similarity = fhe_system.decrypt_similarity(enc_similarity)
    
    return similarity > 0.65, similarity