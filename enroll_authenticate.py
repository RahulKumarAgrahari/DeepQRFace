# ENROLLMENT PHASE
def enroll_user(face_image):
    embedding = facenet_extract(face_image)
    template = cancelable_transform(embedding, user_key)
    
    # Use random STL10 image for high quality
    cover = random_stl10_image()
    stego = hiding_net(template, cover)
    
    save_to_database(user_id, stego)  # High quality storage

# AUTHENTICATION PHASE  
def authenticate_user(face_image, scanned_otp):
    # Generate fresh QR code
    server_otp = generate_otp()
    qr_image = create_qr_code(server_otp)
    
    # Verify OTP match
    if scanned_otp != server_otp:
        return "Invalid OTP"
    
    if is_expired(server_otp):
        return "OTP Expired"
    
    # Extract template using QR as cover
    embedding = facenet_extract(face_image)
    template = cancelable_transform(embedding, user_key)
    stego_auth = hiding_net(template, qr_image)
    
    # Match against enrolled template
    enrolled_stego = load_from_database(user_id)
    
    feature_auth = extract_net(stego_auth)
    feature_enrolled = extract_net(enrolled_stego)
    
    similarity = cosine_similarity(feature_auth, feature_enrolled)
    
    return similarity > threshold