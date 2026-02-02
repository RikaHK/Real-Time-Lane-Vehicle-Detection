"""
Vehicle Counter using Digital Image Processing
Uses Background Subtraction, Morphological Operations, and Contour Detection
"""

import cv2
import numpy as np
from collections import defaultdict


class VehicleCounter:
    def __init__(self, video_path, counting_line_y=None, min_contour_area=500, min_width=None, min_height=None):
        """
        Initialize the Vehicle Counter

        Args:
            video_path: Path to the input video file
            counting_line_y: Y-coordinate of the counting line (None = middle of frame)
            min_contour_area: Minimum contour area to filter noise
            min_width: Minimum width of bounding box (optional, overrides area-based filtering)
            min_height: Minimum height of bounding box (optional, overrides area-based filtering)
        """
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise ValueError(f"Error: Could not open video file: {video_path}")

        # Get video properties
        self.frame_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.frame_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))

        # Set counting line (horizontal line across the frame)
        if counting_line_y is None:
            self.counting_line_y = self.frame_height // 2
        else:
            self.counting_line_y = counting_line_y

        # Filtering parameters
        self.min_contour_area = min_contour_area
        self.min_width = min_width
        self.min_height = min_height
        self.use_box_filter = (min_width is not None and min_height is not None)

        # Initialize Background Subtractor (MOG2)
        # MOG2 uses Gaussian Mixture Models for background/foreground segmentation
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500,        # Number of frames for history
            varThreshold=16,    # Threshold for background/foreground decision
            detectShadows=True  # Detect and mark shadows
        )

        # Vehicle tracking variables - BIDIRECTIONAL COUNTING
        self.count_down = 0         # Vehicles moving downward (top to bottom)
        self.count_up = 0           # Vehicles moving upward (bottom to top)
        self.tracked_vehicles = {}  # Store tracked vehicle centroids
        self.counted_ids_down = set()  # IDs of vehicles counted going down
        self.counted_ids_up = set()    # IDs of vehicles counted going up
        self.next_vehicle_id = 0
        self.max_distance = 50      # Maximum distance to consider same vehicle

        # Morphological kernel for noise reduction
        # Elliptical kernel works well for vehicle shapes
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def get_centroid(self, contour):
        """
        Calculate the centroid (center point) of a contour
        Uses image moments - a fundamental DIP concept
        """
        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])
            cy = int(M["m01"] / M["m00"])
            return (cx, cy)
        return None

    def match_vehicle(self, centroid):
        """
        Simple tracking: Match current centroid to previously tracked vehicles
        Returns vehicle ID if matched, else creates new ID
        """
        min_dist = float('inf')
        matched_id = None

        # Find closest previous vehicle
        for vid, prev_centroid in self.tracked_vehicles.items():
            dist = np.sqrt((centroid[0] - prev_centroid[0])**2 +
                          (centroid[1] - prev_centroid[1])**2)
            if dist < min_dist and dist < self.max_distance:
                min_dist = dist
                matched_id = vid

        # If no match found, create new vehicle ID
        if matched_id is None:
            matched_id = self.next_vehicle_id
            self.next_vehicle_id += 1

        return matched_id

    def process_frame(self, frame):
        """
        Process a single frame through the DIP pipeline
        """
        # --- STEP 1: Background Subtraction ---
        # Apply MOG2 to get foreground mask (binary image)
        fg_mask = self.bg_subtractor.apply(frame)

        # Remove shadows (they are marked as 127 in MOG2)
        # This is a thresholding operation - basic DIP
        _, fg_mask = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)

        # --- STEP 2: Morphological Operations (Noise Reduction) ---
        # Opening = Erosion followed by Dilation
        # Removes salt-and-pepper noise while preserving object shapes
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self.kernel)

        # Additional Closing to fill holes inside detected objects
        # Closing = Dilation followed by Erosion
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self.kernel)

        # --- STEP 2.5: Canny Edge Detection (Advanced DIP Technique) ---
        # Apply Gaussian blur first to reduce noise (important for Canny)
        blurred = cv2.GaussianBlur(fg_mask, (5, 5), 1.4)

        # Canny Edge Detection - detects edges using gradient analysis
        # Parameters: image, low_threshold, high_threshold
        # Recommended ratio is 1:2 or 1:3 for low:high thresholds
        canny_edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

        # Optionally: Combine Canny edges with foreground mask for enhanced detection
        # This gives us both motion and edge information
        enhanced_mask = cv2.bitwise_or(fg_mask, canny_edges)

        # --- STEP 3: Contour Detection (Connected Component Analysis) ---
        # Use the original fg_mask for contour detection (or enhanced_mask for edge-enhanced detection)
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Store current frame's vehicle centroids
        current_vehicles = {}

        # --- STEP 4: Filter and Process Contours ---
        for contour in contours:
            # Get bounding rectangle for dimension-based filtering
            x, y, w, h = cv2.boundingRect(contour)

            # Filter based on bounding box dimensions or area
            if self.use_box_filter:
                # Use width and height filtering (more precise)
                if w < self.min_width or h < self.min_height:
                    continue
            else:
                # Use area-based filtering (backwards compatibility)
                area = cv2.contourArea(contour)
                if area < self.min_contour_area:
                    continue

            # Get centroid of the vehicle
            centroid = self.get_centroid(contour)
            if centroid is None:
                continue

            # --- STEP 5: Vehicle Tracking ---
            vehicle_id = self.match_vehicle(centroid)
            current_vehicles[vehicle_id] = centroid

            # --- STEP 6: Bidirectional Counting Logic ---
            # Check if vehicle crossed the counting line in either direction
            # Only count if the vehicle was tracked in the previous frame (to ensure proper crossing detection)
            if vehicle_id in self.tracked_vehicles:
                prev_y = self.tracked_vehicles[vehicle_id][1]
                curr_y = centroid[1]

                # Vehicle crossed line moving DOWN on screen (Y increasing = top to bottom)
                # Image coordinates: Y=0 at top, Y increases downward
                # Moving DOWN = Y increasing (prev_y < curr_y)
                if prev_y < self.counting_line_y <= curr_y:
                    if vehicle_id not in self.counted_ids_down and vehicle_id not in self.counted_ids_up:
                        self.count_down += 1
                        self.counted_ids_down.add(vehicle_id)

                # Vehicle crossed line moving UP on screen (Y decreasing = bottom to top)
                # Moving UP = Y decreasing (prev_y > curr_y)
                elif prev_y > self.counting_line_y >= curr_y:
                    if vehicle_id not in self.counted_ids_up and vehicle_id not in self.counted_ids_down:
                        self.count_up += 1
                        self.counted_ids_up.add(vehicle_id)

            # --- STEP 7: Visualization with Direction Colors ---
            # Draw bounding rectangle around vehicle with color coding:
            # Green = Counted going DOWN, Blue = Counted going UP, Yellow = Not yet counted
            # (x, y, w, h already calculated above for filtering)

            if vehicle_id in self.counted_ids_down:
                color = (0, 255, 0)      # Green for downward
                direction = "DOWN"
            elif vehicle_id in self.counted_ids_up:
                color = (255, 0, 0)      # Blue for upward
                direction = "UP"
            else:
                color = (0, 255, 255)    # Yellow for not counted
                direction = ""

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

            # Draw centroid
            cv2.circle(frame, centroid, 5, (255, 0, 0), -1)

            # Draw vehicle ID and direction
            label = f"ID:{vehicle_id} {direction}" if direction else f"ID:{vehicle_id}"
            cv2.putText(frame, label, (x, y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Update tracked vehicles for next frame
        self.tracked_vehicles = current_vehicles

        # Draw counting line
        cv2.line(frame, (0, self.counting_line_y),
                (self.frame_width, self.counting_line_y), (0, 0, 255), 3)

        # Display bidirectional vehicle counts
        total_count = self.count_down + self.count_up
        cv2.putText(frame, f"DOWN: {self.count_down} | UP: {self.count_up} | TOTAL: {total_count}",
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)

        # Add legend for colors
        cv2.putText(frame, "GREEN=Down  BLUE=Up  YELLOW=Tracking",
                   (10, self.frame_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return frame, fg_mask, canny_edges

    def run(self, output_path=None, display=True):
        """
        Run the vehicle counter on the video

        Args:
            output_path: Path to save output video (None = don't save)
            display: Whether to display live processing
        """
        # Setup video writer if saving output
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, self.fps,
                                    (self.frame_width, self.frame_height))

        print("Starting BIDIRECTIONAL vehicle counter...")
        print(f"Video: {self.frame_width}x{self.frame_height} @ {self.fps} FPS")
        print(f"Counting line at Y = {self.counting_line_y}")
        print("Counting vehicles in BOTH directions (UP and DOWN)")
        print("Press 'q' to quit\n")

        frame_count = 0

        while True:
            ret, frame = self.cap.read()

            if not ret:
                print("End of video or cannot read frame")
                break

            frame_count += 1

            # Process the frame
            processed_frame, fg_mask = self.process_frame(frame)

            # Save to output video
            if writer:
                writer.write(processed_frame)

            # Display live
            if display:
                # Resize for display if too large
                display_frame = processed_frame.copy()
                if self.frame_width > 1280:
                    scale = 1280 / self.frame_width
                    new_width = 1280
                    new_height = int(self.frame_height * scale)
                    display_frame = cv2.resize(display_frame, (new_width, new_height))

                cv2.imshow("Vehicle Counter", display_frame)
                cv2.imshow("Foreground Mask", cv2.resize(fg_mask,
                          (display_frame.shape[1]//2, display_frame.shape[0]//2)))

                # Wait 1ms and check for 'q' key
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    print("User interrupted")
                    break

            # Print progress every 30 frames
            if frame_count % 30 == 0:
                total = self.count_down + self.count_up
                print(f"Processed {frame_count} frames | Down: {self.count_down} | Up: {self.count_up} | Total: {total}")

        # Cleanup
        self.cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"\n{'='*50}")
        print(f"Processing Complete!")
        print(f"Total Frames Processed: {frame_count}")
        print(f"Vehicles Going DOWN (↓): {self.count_down}")
        print(f"Vehicles Going UP (↑): {self.count_up}")
        print(f"Total Vehicles Counted: {self.count_down + self.count_up}")
        if output_path:
            print(f"Output saved to: {output_path}")
        print(f"{'='*50}")


def main():
    """
    Main function to run the vehicle counter
    """
    # Configuration
    VIDEO_PATH = "traffic_video.mp4"  # Change this to your video path
    OUTPUT_PATH = "output_vehicle_count.mp4"
    COUNTING_LINE_Y = None  # None = middle of frame, or specify pixel value
    MIN_CONTOUR_AREA = 800  # Adjust based on your video (larger = fewer false detections)

    try:
        # Create vehicle counter instance
        counter = VehicleCounter(
            video_path=VIDEO_PATH,
            counting_line_y=COUNTING_LINE_Y,
            min_contour_area=MIN_CONTOUR_AREA
        )

        # Run the counter
        counter.run(output_path=OUTPUT_PATH, display=True)

    except FileNotFoundError:
        print(f"Error: Video file '{VIDEO_PATH}' not found!")
        print("Please download a traffic video and update VIDEO_PATH in the script.")
    except Exception as e:
        print(f"Error: {e}")


if __name__ == "__main__":
    main()
