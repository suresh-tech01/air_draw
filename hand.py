import numpy as np
import cv2
from collections import deque
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7)
mp_drawing = mp.solutions.drawing_utils

# Create a window for color selection
cv2.namedWindow("Color detectors")
cv2.resizeWindow("Color detectors", 360, 240)
cv2.createTrackbar("Upper Hue", "Color detectors", 153, 180, lambda x: None)
cv2.createTrackbar("Upper Saturation", "Color detectors", 255, 255, lambda x: None)
cv2.createTrackbar("Upper Value", "Color detectors", 255, 255, lambda x: None)
cv2.createTrackbar("Lower Hue", "Color detectors", 99, 180, lambda x: None)
cv2.createTrackbar("Lower Saturation", "Color detectors", 141, 255, lambda x: None)
cv2.createTrackbar("Lower Value", "Color detectors", 73, 255, lambda x: None)

# Create deque arrays for different color points
bpoints, gpoints, rpoints, ypoints = [deque(maxlen=1024) for _ in range(4)]
blue_index = green_index = red_index = yellow_index = 0

# Colors for painting
colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (0, 255, 255)]  # B, G, R, Y
colorIndex = 0

# Create a white canvas for painting
paintWindow = np.ones((471, 636, 3), dtype=np.uint8) * 255

# Capture video
cap = cv2.VideoCapture(0)

# Variables for hand drawing
is_drawing = False
prev_point = None

while True:
    ret, frame = cap.read() 
    
    if not ret:
        break  # Exit if frame not captured properly

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Create color selection buttons
    buttons = [("CLEAR ALL", (49, 33)), ("BLUE", (185, 33)), ("GREEN", (298, 33)), 
               ("RED", (420, 33)), ("YELLOW", (520, 33))]
    for i, (text, pos) in enumerate(buttons):
        cv2.rectangle(frame, (40 + i * 120, 1), (140 + i * 120, 65), 
                      colors[i - 1] if i > 0 else (122, 122, 122), -1)
        cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 
                   (255, 255, 255), 2, cv2.LINE_AA)

    # Process hand landmarks
    results = hands.process(rgb_frame)
    center = None
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw hand landmarks (optional)
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            
            # Get index finger tip position
            index_tip = hand_landmarks.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP]
            thumb_tip = hand_landmarks.landmark[mp_hands.HandLandmark.THUMB_TIP]
            
            height, width = frame.shape[:2]
            center = (int(index_tip.x * width), int(index_tip.y * height))
            
            # Check if thumb and index finger are close (pinch gesture)
            distance = ((thumb_tip.x - index_tip.x)**2 + 
                       (thumb_tip.y - index_tip.y)**2)**0.5
            
            # Check if clicked a button
            if center and center[1] <= 65:
                if 40 <= center[0] <= 140:  # Clear All
                    bpoints, gpoints, rpoints, ypoints = [deque(maxlen=1024) for _ in range(4)]
                    blue_index = green_index = red_index = yellow_index = 0
                    paintWindow[67:, :, :] = 255  # Clear canvas
                elif 160 <= center[0] <= 255:
                    colorIndex = 0  # Blue
                elif 275 <= center[0] <= 370:
                    colorIndex = 1  # Green
                elif 390 <= center[0] <= 485:
                    colorIndex = 2  # Red
                elif 505 <= center[0] <= 600:
                    colorIndex = 3  # Yellow
            
            # Drawing logic
            elif distance < 0.05:  # Pinch threshold
                if colorIndex == 0:
                    if blue_index >= len(bpoints):
                        bpoints.append(deque(maxlen=1024))
                    bpoints[blue_index].appendleft(center)
                elif colorIndex == 1:
                    if green_index >= len(gpoints):
                        gpoints.append(deque(maxlen=1024))
                    gpoints[green_index].appendleft(center)
                elif colorIndex == 2:
                    if red_index >= len(rpoints):
                        rpoints.append(deque(maxlen=1024))
                    rpoints[red_index].appendleft(center)
                elif colorIndex == 3:
                    if yellow_index >= len(ypoints):
                        ypoints.append(deque(maxlen=1024))
                    ypoints[yellow_index].appendleft(center)
            else:
                # When fingers are not pinched, move to next stroke
                bpoints.append(deque(maxlen=512))
                gpoints.append(deque(maxlen=512))
                rpoints.append(deque(maxlen=512)) 
                ypoints.append(deque(maxlen=512))
                blue_index += 1
                green_index += 1
                red_index += 1
                yellow_index += 1

    # Draw lines
    for i, points in enumerate([bpoints, gpoints, rpoints, ypoints]):
        for j in range(len(points)):
            for k in range(1, len(points[j])):
                if points[j][k - 1] and points[j][k]:
                    cv2.line(frame, points[j][k - 1], points[j][k], colors[i], 5)
                    cv2.line(paintWindow, points[j][k - 1], points[j][k], colors[i], 5)
   
    cv2.imshow("Tracking", frame)
    cv2.imshow("Paint", paintWindow)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):  # Quit the program
        break
    elif key == ord("c"):  # Clear the canvas when 'c' is pressed
        bpoints, gpoints, rpoints, ypoints = [deque(maxlen=1024) for _ in range(4)]
        blue_index = green_index = red_index = yellow_index = 0
        paintWindow[67:, :, :] = 255  # Reset the paint window

cap.release()
cv2.destroyAllWindows()