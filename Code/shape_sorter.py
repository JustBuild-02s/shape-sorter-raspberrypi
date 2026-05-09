import cv2
import numpy as np
import pigpio
import time
import threading

# ──────────── CONFIG ────────────
CAMERA_ID      = 0
FRAME_WIDTH    = 640
FRAME_HEIGHT   = 480
SHOW_PREVIEW   = True   # False for headless operation

# GPIO pin for servo
SERVO_GATE     = 24

# Servo pulse widths (adjust if needed)
GATE_CLOSED    = 1500
GATE_OPEN      = 2200
GATE_HOLD_TIME = 2.0

# Detection settings
MIN_AREA       = 2000
CANNY_LOW      = 50
CANNY_HIGH     = 150
COOLDOWN       = 3.0

# ──────────── SERVO CONTROL ────────────
pi_gpio = pigpio.pi()

gate_lock = threading.Lock()
last_trigger_time = 0


def actuate_gate(pin, label):
    global last_trigger_time

    with gate_lock:
        now = time.time()

        if now - last_trigger_time < COOLDOWN:
            return

        last_trigger_time = now

    print(f"[SORT] {label} detected → opening flap")

    pi_gpio.set_servo_pulsewidth(pin, GATE_OPEN)

    time.sleep(GATE_HOLD_TIME)

    pi_gpio.set_servo_pulsewidth(pin, GATE_CLOSED)

    time.sleep(0.3)

    # Stop servo signal
    pi_gpio.set_servo_pulsewidth(pin, 0)


def trigger_gate(pin, label):
    t = threading.Thread(
        target=actuate_gate,
        args=(pin, label),
        daemon=True
    )
    t.start()


# ──────────── SHAPE DETECTION ────────────
def detect_shape(contour):

    peri = cv2.arcLength(contour, True)

    if peri == 0:
        return "unknown"

    approx = cv2.approxPolyDP(contour, 0.04 * peri, True)

    area = cv2.contourArea(contour)

    if area < MIN_AREA:
        return "unknown"

    # Detect square or rectangle
    if len(approx) == 4:

        x, y, w, h = cv2.boundingRect(approx)

        aspect_ratio = float(w) / h

        # Square
        if 0.95 <= aspect_ratio <= 1.05:
            return "square"

        # Rectangle
        else:
            return "rectangle"

    # Detect circle
    elif len(approx) > 6:
        return "circle"

    return "unknown"


def define_roi(frame):

    h, w = frame.shape[:2]

    margin_x = w // 4
    margin_y = h // 4

    return (
        margin_x,
        margin_y,
        w - margin_x,
        h - margin_y
    )


# ──────────── MAIN LOOP ────────────
def main():

    cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_V4L2)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open camera")
        return

    # Initialize servo
    pi_gpio.set_servo_pulsewidth(SERVO_GATE, GATE_CLOSED)

    time.sleep(0.5)

    pi_gpio.set_servo_pulsewidth(SERVO_GATE, 0)

    print("[INFO] Shape sorter running")
    print("[INFO] Square + Rectangle → flap opens")
    print("[INFO] Circle → no action")

    while True:

        ret, frame = cap.read()

        if not ret:
            print("[ERROR] Camera frame not received")
            break

        roi = define_roi(frame)

        roi_frame = frame[
            roi[1]:roi[3],
            roi[0]:roi[2]
        ]

        # Preprocessing
        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)

        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        edges = cv2.Canny(
            blurred,
            CANNY_LOW,
            CANNY_HIGH
        )

        kernel = np.ones((3, 3), np.uint8)

        edges = cv2.dilate(
            edges,
            kernel,
            iterations=1
        )

        contours, _ = cv2.findContours(
            edges,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        best_shape = "unknown"
        best_contour = None
        best_area = 0

        # Find biggest valid object
        for cnt in contours:

            area = cv2.contourArea(cnt)

            if area > best_area:

                shape = detect_shape(cnt)

                if shape != "unknown":

                    best_shape = shape
                    best_contour = cnt
                    best_area = area

        # ───── ACTIONS ─────

        # Open flap for square
        if best_shape == "square":

            trigger_gate(
                SERVO_GATE,
                "SQUARE"
            )

        # Open flap for rectangle
        elif best_shape == "rectangle":

            trigger_gate(
                SERVO_GATE,
                "RECTANGLE"
            )

        # Do nothing for circle
        elif best_shape == "circle":

            print("[INFO] Circle detected → falling normally")

        # ───── PREVIEW ─────
        if SHOW_PREVIEW and best_contour is not None:

            x, y, w, h = cv2.boundingRect(best_contour)

            # Green for square
            if best_shape == "square":
                color = (0, 255, 0)

            # Blue for rectangle
            elif best_shape == "rectangle":
                color = (255, 0, 0)

            # Red for circle
            else:
                color = (0, 0, 255)

            cv2.rectangle(
                roi_frame,
                (x, y),
                (x + w, y + h),
                color,
                2
            )

            cv2.putText(
                roi_frame,
                best_shape.upper(),
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        if SHOW_PREVIEW:

            # Draw ROI
            cv2.rectangle(
                frame,
                (roi[0], roi[1]),
                (roi[2], roi[3]),
                (0, 255, 255),
                2
            )

            cv2.imshow(
                "Shape Sorter",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    # ──────────── CLEANUP ────────────
    cap.release()

    if SHOW_PREVIEW:
        cv2.destroyAllWindows()

    pi_gpio.set_servo_pulsewidth(SERVO_GATE, 0)

    pi_gpio.stop()

    print("[INFO] Shutdown complete")


if __name__ == "__main__":
    main()
