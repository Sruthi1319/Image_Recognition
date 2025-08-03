import cv2
import os
import numpy as np

# Load the Haar cascade
face_cascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

def get_face_encoding(image_path):
    image = cv2.imread(image_path)
    if image is None:
        print(f"⚠️ Cannot read image: {image_path}")
        return None, None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    if len(faces) == 0:
        print(f"😕 No face detected in {image_path}")
        return None, image
    (x, y, w, h) = faces[0]
    face_roi = gray[y:y+h, x:x+w]
    encoding = cv2.resize(face_roi, (100, 100)).flatten()
    return encoding, image

# Load known faces
known_encodings = []
known_names = []
known_images = []

known_dir = "known_faces"
for filename in os.listdir(known_dir):
    if filename.endswith((".jpg", ".png")):
        path = os.path.join(known_dir, filename)
        encoding, image = get_face_encoding(path)
        if encoding is not None:
            known_encodings.append(encoding)
            known_names.append(os.path.splitext(filename)[0])
            known_images.append(image)

# Compare all test images
test_dir = "test_faces"
for test_file in os.listdir(test_dir):
    if test_file.endswith((".jpg", ".png")):
        test_path = os.path.join(test_dir, test_file)
        test_encoding, test_image = get_face_encoding(test_path)
        if test_encoding is None:
            continue

        print(f"\n🔍 Testing {test_file}")
        match_found = False
        for known_encoding, name, known_image in zip(known_encodings, known_names, known_images):
            distance = np.linalg.norm(known_encoding - test_encoding)
            print(f"Comparing with {name}: Distance = {distance:.2f}")
            if distance < 10:  # adjust threshold as needed
                print(f"✅ Matched with {name}")

                # Resize images to same height
                h = 300
                test_resized = cv2.resize(test_image, (int(test_image.shape[1] * h / test_image.shape[0]), h))
                known_resized = cv2.resize(known_image, (int(known_image.shape[1] * h / known_image.shape[0]), h))

                # Combine side by side
                combined = cv2.hconcat([test_resized, known_resized])
                cv2.imshow(f"Matched: Test vs {name}", combined)
                cv2.waitKey(0)
                cv2.destroyAllWindows()
                
                match_found = True
                break

        if not match_found:
            print("❌ No match found")
            h = 300
            test_resized = cv2.resize(test_image, (int(test_image.shape[1] * h / test_image.shape[0]), h))
            cv2.imshow("No Match - Test Image", test_resized)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
