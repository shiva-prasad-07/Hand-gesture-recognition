import cv2
import mediapipe as mp

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

mp_draw = mp.solutions.drawing_utils

# Start webcam
cap = cv2.VideoCapture(0)

# Set camera resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Create a resizable window
cv2.namedWindow(
    "Hand Gesture Recognition",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Hand Gesture Recognition",
    1000,
    700
)

while True:

    success, img = cap.read()

    if not success:
        print("Camera could not be opened")
        break

    # Mirror the camera
    img = cv2.flip(img, 1)

    # Convert BGR image to RGB
    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # Detect the hand
    results = hands.process(img_rgb)

    message = ""

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw hand points and lines
            mp_draw.draw_landmarks(
                img,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Get hand landmark positions
            landmarks = hand_landmarks.landmark

            # Check whether fingers are open
            index_open = (
                landmarks[8].y <
                landmarks[6].y
            )

            middle_open = (
                landmarks[12].y <
                landmarks[10].y
            )

            ring_open = (
                landmarks[16].y <
                landmarks[14].y
            )

            pinky_open = (
                landmarks[20].y <
                landmarks[18].y
            )

            # Check whether thumb points upward
            thumb_up = (
                landmarks[4].y <
                landmarks[3].y
                and
                landmarks[4].y <
                landmarks[2].y
            )

            # Open palm
            if (
                index_open
                and middle_open
                and ring_open
                and pinky_open
            ):
                message = "HELLO"

            # Only index finger
            elif (
                index_open
                and not middle_open
                and not ring_open
                and not pinky_open
            ):
                message = "OPTION SELECTED"

            # Thumbs up
            elif (
                thumb_up
                and not index_open
                and not middle_open
                and not ring_open
                and not pinky_open
            ):
                message = "APPROVED"

    # Display recognized gesture
    cv2.putText(
        img,
        message,
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.2,
        (0, 255, 0),
        3
    )

    # Display instruction
    cv2.putText(
        img,
        "Press Q to Exit",
        (30, img.shape[0] - 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )

    # Show camera
    cv2.imshow(
        "Hand Gesture Recognition",
        img
    )

    # Press Q to close
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Close camera and windows
cap.release()
hands.close()
cv2.destroyAllWindows()