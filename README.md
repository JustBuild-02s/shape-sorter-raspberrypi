# AI Based Shape Sorting System using Raspberry Pi
| Raspberry Pi 4 | Main controller |
| USB Webcam | Captures objects |
| Servo Motor | Controls sorting flap |
| Power Supply | Powers Raspberry Pi |
| Jumper Wires | GPIO connections |
| Sorting Mechanism | Directs object flow |

---

# Software & Libraries Used

| Software / Library | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing & detection |
| NumPy | Mathematical operations |
| pigpio | Servo motor control |

---

# Working Principle

1. Webcam continuously captures live video.
2. Frames are processed using OpenCV.
3. Contours are detected from the image.
4. Shape is classified as:
   - Square
   - Rectangle
   - Circle
5. If square or rectangle is detected:
   - Servo motor opens the flap.
6. If circle is detected:
   - No action occurs.
   - Object falls normally.
