import qrcode

# Server generates OTP
otp = generate_random_otp()  # e.g., "748392"

# Create QR code image
qr = qrcode.make(otp)
qr_image = np.array(qr.convert('RGB'))  # 256x256x3

# Use QR as cover image
stego_image = hiding_net(cancelable_template, qr_image)