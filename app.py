"""
Streamlit Web Interface for Vehicle Counter
Digital Image Processing Project
"""

import streamlit as st
import cv2
import numpy as np
import tempfile
import os
from pathlib import Path
from vehicle_counter import VehicleCounter
import time

# Page configuration
st.set_page_config(
    page_title="Vehicle Counter - DIP Project",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

def main():
    # Header
    st.markdown('<div class="main-header">🚗 Vehicle Counter</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Digital Image Processing Project - Bidirectional Traffic Analysis</div>', unsafe_allow_html=True)

    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")

        st.subheader("📹 Video Upload")
        uploaded_file = st.file_uploader(
            "Upload traffic video",
            type=['mp4', 'avi', 'mov', 'mkv'],
            help="Upload a video file of traffic from a static camera"
        )

        st.divider()

        st.subheader("🎛️ Detection Parameters")

        st.markdown("**Minimum Detection Box Size**")

        # Width control
        st.markdown("**Width (pixels)**")
        col1, col2 = st.columns([3, 1])
        with col1:
            min_width = st.slider(
                "Width slider",
                min_value=10,
                max_value=200,
                value=30,
                step=5,
                help="Minimum width of vehicle bounding box",
                label_visibility="collapsed"
            )
        with col2:
            min_width = st.number_input(
                "Width value",
                min_value=10,
                max_value=500,
                value=min_width,
                step=5,
                label_visibility="collapsed"
            )

        # Height control
        st.markdown("**Height (pixels)**")
        col1, col2 = st.columns([3, 1])
        with col1:
            min_height = st.slider(
                "Height slider",
                min_value=10,
                max_value=200,
                value=30,
                step=5,
                help="Minimum height of vehicle bounding box",
                label_visibility="collapsed"
            )
        with col2:
            min_height = st.number_input(
                "Height value",
                min_value=10,
                max_value=500,
                value=min_height,
                step=5,
                label_visibility="collapsed"
            )

        # Calculate area for backwards compatibility
        min_contour_area = min_width * min_height
        st.caption(f" Detection box: **{min_width}×{min_height}px** = **{min_contour_area}px²**")
        st.caption(" Tip: Adjust to match typical vehicle size in your video")

        counting_line_position = st.slider(
            "Counting Line Position (%)",
            min_value=10,
            max_value=90,
            value=50,
            step=5,
            help="Position of the counting line as percentage of frame height"
        )

        st.divider()

        st.subheader(" Display Options")

        show_realtime = st.checkbox(
            "Show Real-time Detection",
            value=True,
            help="Display live video feed during processing (may slow down processing slightly)"
        )

        st.divider()

        st.subheader("📊 DIP Concepts Used")
        with st.expander("View Techniques"):
            st.markdown("""
            **Motion Analysis:**
            - ✅ Background Subtraction (MOG2/GMM)
            - ✅ Adaptive background modeling

            **Image Enhancement:**
            - ✅ Gaussian Blur (noise reduction)
            - ✅ Binary Image Processing
            - ✅ Thresholding operations

            **Edge Detection:**
            - ✅ Canny Edge Detection
            - ✅ Gradient-based edge finding

            **Morphological Operations:**
            - ✅ Erosion & Dilation
            - ✅ Opening (noise removal)
            - ✅ Closing (hole filling)
            - ✅ Structuring elements

            **Feature Extraction:**
            - ✅ Contour Detection
            - ✅ Connected Component Analysis
            - ✅ Region Properties (area, bbox)
            - ✅ Centroid Calculation (moments)
            - ✅ Bounding box extraction
            """)

    # Main content
    if uploaded_file is None:
        # Welcome screen
        st.info(" Upload a video file from the sidebar to get started!")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("###  Step 1: Upload")
            st.write("Upload your traffic video using the sidebar")

        with col2:
            st.markdown("###  Step 2: Configure")
            st.write("Adjust detection parameters if needed")

        with col3:
            st.markdown("###  Step 3: Process")
            st.write("Click 'Start Processing' to analyze")

        st.divider()

        st.markdown("###  What to Look For in Videos:")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("** IDEAL:**")
            st.markdown("""
            - Static/fixed camera
            - Overhead or side-angle view
            - Clear daylight footage
            - Moderate traffic flow
            - MP4 or AVI format
            """)

        with col2:
            st.markdown("** AVOID:**")
            st.markdown("""
            - Moving/handheld camera
            - Night footage
            - Heavy rain or fog
            - Drone footage
            - Time-lapse videos
            """)

        st.divider()

        st.markdown("###  Recommended Video Sources:")
        st.markdown("""
        1. **AI City Challenge**: https://www.aicitychallenge.org/2024-data-and-tools/
        2. **Pexels**: https://www.pexels.com/search/videos/traffic/
        3. **Pixabay**: https://pixabay.com/videos/search/traffic/
        """)

    else:
        # Video uploaded
        st.success(f"Video uploaded: {uploaded_file.name}")

        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.mp4') as tmp_file:
            tmp_file.write(uploaded_file.read())
            video_path = tmp_file.name

        # Get video info
        cap = cv2.VideoCapture(video_path)
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0
        cap.release()

        # Display video info
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Resolution", f"{frame_width}x{frame_height}")
        col2.metric("FPS", fps)
        col3.metric("Duration", f"{duration:.1f}s")
        col4.metric("Frames", total_frames)

        # Calculate counting line Y position
        counting_line_y = int((counting_line_position / 100) * frame_height)

        st.divider()

        # Preview first frame with counting line
        st.subheader("Video Preview")
        cap = cv2.VideoCapture(video_path)
        ret, first_frame = cap.read()
        cap.release()

        if ret:
            # Draw counting line on preview
            preview_frame = first_frame.copy()
            cv2.line(preview_frame, (0, counting_line_y),
                    (frame_width, counting_line_y), (0, 0, 255), 3)
            cv2.putText(preview_frame, "COUNTING LINE",
                       (10, counting_line_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Draw visual representation of minimum detection box with custom width/height
            import math

            # Position in top-right corner
            box_x = frame_width - min_width - 30
            box_y = 30

            # Draw semi-transparent background for better visibility
            overlay = preview_frame.copy()
            cv2.rectangle(overlay, (box_x - 15, box_y - 15),
                         (box_x + min_width + 15, box_y + min_height + 70),
                         (0, 0, 0), -1)
            preview_frame = cv2.addWeighted(preview_frame, 0.7, overlay, 0.3, 0)

            # Draw the minimum size box with custom dimensions
            cv2.rectangle(preview_frame, (box_x, box_y),
                         (box_x + min_width, box_y + min_height),
                         (0, 255, 255), 3)  # Yellow box

            # Add label
            cv2.putText(preview_frame, "MIN DETECTION BOX",
                       (box_x - 5, box_y - 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(preview_frame, f"W: {min_width}px  H: {min_height}px",
                       (box_x - 5, box_y + min_height + 25),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            cv2.putText(preview_frame, f"Area: {min_contour_area}px²",
                       (box_x - 5, box_y + min_height + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

            # Convert BGR to RGB for display
            preview_frame_rgb = cv2.cvtColor(preview_frame, cv2.COLOR_BGR2RGB)
            st.image(preview_frame_rgb, caption=f"🔴 Red Line = Counting boundary at {counting_line_position}% | 🟡 Yellow Box = Min detection size: {min_width}×{min_height}px ({min_contour_area}px²)", use_container_width=True)

        st.divider()

        # Process button
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            process_button = st.button("Start Processing", type="primary", use_container_width=True)

        if process_button:
            # Create output file path
            output_path = tempfile.NamedTemporaryFile(delete=False, suffix='.mp4').name

            # Progress tracking
            st.subheader("Processing Video...")

            progress_bar = st.progress(0)
            status_text = st.empty()
            metrics_placeholder = st.empty()

            # Real-time video display placeholders (only if enabled)
            video_placeholder = None
            mask_placeholder = None
            canny_placeholder = None

            if show_realtime:
                st.subheader("📹 Live Detection - DIP Techniques in Action")
                st.info("""
                👀 **Watch the vehicles being detected in real-time!**
                - 🟡 **Yellow** = Vehicle detected and tracking (hasn't crossed line yet)
                - 🟢 **Green** = Vehicle counted going DOWN (crossed line from top to bottom)
                - 🔵 **Blue** = Vehicle counted going UP (crossed line from bottom to top)

                *Note: Vehicles turn from yellow to green/blue when they cross the red counting line*
                """)
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.markdown("**Processed Frame**")
                    st.caption("Final output with detections")
                    video_placeholder = st.empty()
                with col2:
                    st.markdown("**Foreground Mask**")
                    st.caption("Background Subtraction (MOG2)")
                    mask_placeholder = st.empty()
                with col3:
                    st.markdown("**Canny Edge Detection**")
                    st.caption("Edge detection using gradients")
                    canny_placeholder = st.empty()

            try:
                # Create counter instance
                counter = VehicleCounter(
                    video_path=video_path,
                    counting_line_y=counting_line_y,
                    min_contour_area=min_contour_area,
                    min_width=min_width,
                    min_height=min_height
                )

                # Setup video writer
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                writer = cv2.VideoWriter(output_path, fourcc, fps,
                                        (frame_width, frame_height))

                # Process video
                frame_count = 0
                start_time = time.time()

                while True:
                    ret, frame = counter.cap.read()
                    if not ret:
                        break

                    frame_count += 1

                    # Process frame (now returns Canny edges too!)
                    processed_frame, fg_mask, canny_edges = counter.process_frame(frame)
                    writer.write(processed_frame)

                    # Update display every 5 frames for smoother real-time view
                    if show_realtime and frame_count % 5 == 0:
                        # Convert BGR to RGB for display
                        display_frame = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)

                        # Resize if too large for display
                        max_width = 800
                        if frame_width > max_width:
                            scale = max_width / frame_width
                            new_width = max_width
                            new_height = int(frame_height * scale)
                            display_frame = cv2.resize(display_frame, (new_width, new_height))
                            display_mask = cv2.resize(fg_mask, (new_width, new_height))
                            display_canny = cv2.resize(canny_edges, (new_width, new_height))
                        else:
                            display_mask = fg_mask
                            display_canny = canny_edges

                        # Convert grayscale images to RGB for display
                        mask_rgb = cv2.cvtColor(display_mask, cv2.COLOR_GRAY2RGB)
                        canny_rgb = cv2.cvtColor(display_canny, cv2.COLOR_GRAY2RGB)

                        # Update video placeholders
                        video_placeholder.image(display_frame, use_container_width=True)
                        mask_placeholder.image(mask_rgb, use_container_width=True)
                        canny_placeholder.image(canny_rgb, use_container_width=True)

                    # Update progress every 10 frames
                    if frame_count % 10 == 0:
                        progress = frame_count / total_frames
                        progress_bar.progress(progress)

                        elapsed_time = time.time() - start_time
                        fps_processing = frame_count / elapsed_time if elapsed_time > 0 else 0
                        eta = (total_frames - frame_count) / fps_processing if fps_processing > 0 else 0

                        status_text.text(f"Processing frame {frame_count}/{total_frames} | "
                                       f"Speed: {fps_processing:.1f} fps | "
                                       f"ETA: {eta:.1f}s")

                        # Show live metrics
                        with metrics_placeholder.container():
                            col1, col2, col3 = st.columns(3)
                            col1.metric("DOWN", counter.count_down)
                            col2.metric("UP", counter.count_up)
                            col3.metric("TOTAL", counter.count_down + counter.count_up)

                # Cleanup
                counter.cap.release()
                writer.release()

                progress_bar.progress(1.0)
                status_text.text("✅ Processing complete!")

                # Final results
                st.success("Video processing completed successfully!")

                st.subheader("Final Results")

                col1, col2, col3, col4 = st.columns(4)
                col1.metric("Frames Processed", frame_count)
                col2.metric("Vehicles DOWN ", counter.count_down)
                col3.metric("Vehicles UP ", counter.count_up)
                col4.metric("Total Vehicles", counter.count_down + counter.count_up)

                # Download button
                st.divider()
                st.subheader("Download Results")

                with open(output_path, 'rb') as f:
                    video_bytes = f.read()
                    st.download_button(
                        label="Download Processed Video",
                        data=video_bytes,
                        file_name=f"vehicle_count_{uploaded_file.name}",
                        mime="video/mp4",
                        type="primary",
                        use_container_width=True
                    )

                # Display color coding info
                st.info("""
                **Color Coding in Output Video:**
                - 🟢 GREEN boxes = Vehicles counted going DOWN
                - 🔵 BLUE boxes = Vehicles counted going UP
                - 🟡 YELLOW boxes = Vehicles being tracked (not yet counted)
                - 🔴 RED line = Counting boundary
                """)

                # Cleanup temp files
                try:
                    os.unlink(video_path)
                    os.unlink(output_path)
                except:
                    pass

            except Exception as e:
                st.error(f" Error during processing: {str(e)}")
                st.exception(e)

if __name__ == "__main__":
    main()
