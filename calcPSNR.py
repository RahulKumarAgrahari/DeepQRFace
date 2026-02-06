import numpy as np

def calculate_psnr(original, compressed):
    mse = np.mean((original - compressed) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 10 * np.log10((max_pixel ** 2) / mse)
    return psnr

# Example
cover = np.random.rand(256, 256, 3) * 255
stego = cover + np.random.randn(256, 256, 3) * 5  # small noise
psnr_value = calculate_psnr(cover, stego)
print(f"PSNR: {psnr_value:.2f} dB")
```

---

## Complete Flow Example
```
# USER ENROLLMENT:
# Face.jpg → FaceNet → [256-D] → Transform with Key → Cancelable Template
#            → HidingNet(Template, random_STL10_image.jpg) 
#            → Stego_enrolled.png → Database

# USER AUTHENTICATION:
# 1. Server: OTP="492817" → QR_code.png
# 2. User scans QR, extracts "492817"
# 3. User's Face → Cancelable Template 
#    → HidingNet(Template, QR_code.png) → Stego_auth.png
# 4. Send (Stego_auth.png, "492817") to server
# 5. Server validates:
#    ✓ OTP matches and not expired?
#    ✓ ExtractNet(Stego_auth.png) ≈ ExtractNet(Stego_enrolled.png)?
#    → Grant/Deny Access