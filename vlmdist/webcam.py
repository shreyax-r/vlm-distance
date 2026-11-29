"""Demo-only: take one photo from the laptop's webcam and save it as a JPEG. Needs OpenCV (pip install opencv-python).
If OpenCV or the camera is not available it says what to do instead and returns None; nothing else depends on it."""
import os
import time


def grab(index=0, out_dir="demo_out"):
    try:
        import cv2
    except ImportError:
        print("Webcam capture needs OpenCV:  pip install opencv-python\n"
              "or take the photo with the Windows Camera app and run the demo with --image <file>.")
        return None
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        print(f"Could not open camera {index}. Check Settings > Privacy > Camera, close other apps using it, "
              "or try --webcam 1. Or use the Windows Camera app and --image <file>.")
        return None
    frame, shown = None, True
    try:
        for _ in range(15):               # let the camera's auto-exposure settle before the preview
            cap.read()
        t0 = time.time()
        print("Camera preview: press SPACE to take the photo, ESC to cancel (auto-capture after 20 s if there is no preview window).")
        while True:
            ok, f = cap.read()
            if not ok:
                continue
            frame = f
            if shown:
                try:
                    cv2.imshow("demo camera - SPACE = capture, ESC = cancel", f)
                    k = cv2.waitKey(30) & 0xFF
                    if k == 27:
                        frame = None
                        break
                    if k == 32:
                        break
                except cv2.error:
                    shown = False          # OpenCV without a window system: capture automatically
            elif time.time() - t0 > 3:
                break
            if time.time() - t0 > 20:
                break
        if frame is not None and shown:
            for _ in range(2):            # one more read so the saved frame is the one after the key press
                ok, f = cap.read()
                frame = f if ok else frame
    finally:
        cap.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass
    if frame is None:
        print("No photo taken.")
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, time.strftime("webcam_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(path, frame)
    print("saved", path)
    return path
