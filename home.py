import streamlit as st
import cv2
import numpy as np

st.set_page_config(page_title="Magical Cloak", layout="wide")
st.title(":rainbow[Magical Cloak]")

# --- Define HSV color ranges ---
COLOR_RANGES = {
    "red":   ([0, 120, 70], [10, 255, 255]),
    "red2":  ([170, 120, 70], [180, 255, 255]),   # For red wrap-around
    "green": ([36, 100, 100], [86, 255, 255]),
    "blue":  ([94, 80, 2], [126, 255, 255]),
    "yellow":([15, 100, 100], [35, 255, 255]),
    "orange":([10, 100, 20], [25, 255, 255]),
    "purple":([129, 50, 70], [158, 255, 255]),
    "pink":  ([160, 100, 100], [170, 255, 255]),
    "cyan":  ([85, 100, 100], [95, 255, 255])
}
# ---First Frame ---
PREV_FRAME =None
# --- Sidebar controls ---
with st.sidebar:
    st.header("⚙️ Controls")
    selected_color = st.selectbox("Select a color to detect:", list(COLOR_RANGES.keys()))
    
start_camera = st.toggle("📸 Start Camera")
# --- Main content ---
col1, col2 = st.columns(2)
frame_placeholder = col1.empty()
frame_count = 0
if start_camera:
    cap = cv2.VideoCapture(1)
    # Main loop
    while start_camera and cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            st.warning("Failed to read frame")
            break

        frame = cv2.flip(frame, 1)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        if frame_count <10:
            frame_count +=1
            continue
        if PREV_FRAME is None:
            PREV_FRAME = frame
            continue
        # Get HSV range
        lower = np.array(COLOR_RANGES[selected_color][0], dtype=np.uint8)
        upper = np.array(COLOR_RANGES[selected_color][1], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower, upper)

        # Handle dual red range
        if selected_color == "red":
            lower2 = np.array(COLOR_RANGES["red2"][0])
            upper2 = np.array(COLOR_RANGES["red2"][1])
            mask2 = cv2.inRange(hsv, lower2, upper2)
            mask = cv2.bitwise_or(mask, mask2)
            
        mask = cv2.morphologyEx(mask,cv2.MORPH_OPEN,(3,3),iterations=3)    
        mask = cv2.morphologyEx(mask,cv2.MORPH_DILATE,(3,3),iterations=2)
        mask = cv2.GaussianBlur(mask,(3,3),10)
        mask_inv = cv2.bitwise_not(mask)
        
        result1 = cv2.bitwise_and(PREV_FRAME, PREV_FRAME, mask=mask)
        result2 = cv2.bitwise_and(frame,frame,mask=mask_inv)
        final_result = cv2.addWeighted(result1,1,result2,1,0)

        # Display results
        frame_placeholder.image(cv2.cvtColor(final_result, cv2.COLOR_BGR2RGB), channels="RGB", caption="Live Feed")
    cap.release()
    st.success("Camera stopped.")



    
    
        