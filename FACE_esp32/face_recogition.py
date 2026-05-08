import face_recognition
import cv2
import numpy as np
import os
from time import sleep
import six.moves.urllib as urllib
import pandas as pd
import serial

# Initialize serial communication (adjust COM5 and baudrate as per your setup)
ser = serial.Serial('COM10', baudrate=9600, timeout=0.3)

# URL for the camera stream
cam = 'http://192.168.203.177/cam-hi.jpg'

import random
randomNumber = random.randint(1000, 9999)
z = randomNumber

# Load and encode the known faces
print("Data Train_1")
A_image = face_recognition.load_image_file("aravind.jpeg")
A_face_encoding = face_recognition.face_encodings(A_image)[0]
print("Data Train_2")

B_image = face_recognition.load_image_file("vicky.jpeg")
B_face_encoding = face_recognition.face_encodings(B_image)[0]

print("Data Train Completed")

# Create arrays of known face encodings and their names
known_face_encodings = [
    A_face_encoding,
    B_face_encoding
]

known_face_names = [
    "Aravind",  # Changed for clarity
    "Vicky"
]

# Initialize some variables
face_locations = []
face_encodings = []
face_names = []
process_this_frame = True

count = 1

while True:
    # Capture frame from camera stream
    img_resp = urllib.request.urlopen(cam)
    img_arr = np.array(bytearray(img_resp.read()), dtype=np.uint8)

    # Decode the image from the stream
    frame = cv2.imdecode(img_arr, -1)

    # Resize frame for faster face recognition processing
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)

    # Convert from BGR to RGB (required by face_recognition)
    rgb_small_frame = small_frame[:, :, ::-1]

    # Process every alternate frame for efficiency
    if process_this_frame:
        # Find all face locations and face encodings in the frame
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        face_names = []
        for face_encoding in face_encodings:
            # Check if the detected face matches any known face
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5)
            name = "Unknown"

            # Use the face with the smallest distance to the known faces
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            best_match_index = np.argmin(face_distances)

            if face_distances[best_match_index] < 0.5:
                name = known_face_names[best_match_index]

            face_names.append(name)

    process_this_frame = not process_this_frame

    # Display the results
    for (top, right, bottom, left), name in zip(face_locations, face_names):
        # Scale back up the face locations since the frame was resized
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        # Draw a box around the face
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)

        # Draw a label with a name below the face
        cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
        font = cv2.FONT_HERSHEY_DUPLEX
        cv2.putText(frame, name, (left + 6, bottom - 6), font, 1.0, (255, 255, 255), 1)

        # Print the detected person's name or 'Unknown'
        if name == "Aravind":
            print("Aravind")
        elif name == "Vicky":
            print("Vicky")
        else:
            print("Unknown")

        # Save the frame with the recognized face
        cv2.imwrite(f"capture_{count}.jpg", frame)
        count += 1

    # Display the processed video frame
    cv2.imshow('Video', frame)

    # Break the loop if 'q' is pressed
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release handle to the webcam and close all OpenCV windows
cv2.destroyAllWindows()
