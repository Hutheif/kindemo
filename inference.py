import cv2
from ultralytics import YOLO

# 1. Load YOLOv8 Nano (Smallest/Fastest for Edge Hardware)
# The script will download 'yolov8n.pt' automatically on first run
model = YOLO('yolov8n.pt') 

# 2. Source: Use 'market.mp4' or 0 for Webcam
#video_source = "market.mp4"
# To switch to your webcam, you only need to change one character in your code. 
video_source = 0  # 0 is the universal index for your built-in webcam
cap = cv2.VideoCapture(video_source)

print("---Kingolik_AI_Demo ---")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    # 3. Perform Inference (Detection)
    # We only care about 'person' (Class 0)
    results = model.predict(frame, classes=[0], conf=0.4, verbose=False)

    # 4. Extract Metadata (This is the "Data-as-a-Service" part)
    impressions = len(results[0].boxes)
    
    # 5. Visual Overlays for the Pitch Video
    annotated_frame = results[0].plot()
    cv2.putText(annotated_frame, f"LIVE IMPRESSIONS: {impressions}", (40, 50), 
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
    
    # Show the "Privacy-First" Metadata Log in Terminal
    print(f"[METADATA] Timestamp: Active | Count: {impressions} | Privacy: 100% Anonymous")

    cv2.imshow("King'olik: Edge-AI Audience Intelligence", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()