import cv2
from deepface import DeepFace  

face_cascade = cv2.CascadeClassifier(r'C:\Users\shima\Desktop\new\haarcascade_frontalface_default.xml') 

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Could not open video stream.")
    exit()

print("Webcam stream started. Press 'q' to exit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        try:
            face_img = frame[y:y+h, x:x+w]
            
            
            
            result = DeepFace.analyze(face_img, actions=['emotion'], enforce_detection=False)
            
            
            emotion = result[0]['dominant_emotion']
            
            
            cv2.putText(frame, emotion, (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            
        except Exception as e:
            
            cv2.putText(frame, "Face Error", (x, y - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


    cv2.imshow('Real-Time Emotion Detector', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()