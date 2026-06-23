import cv2
import numpy as np

def initialize_detector():
    # Initialize the HOG descriptor/person detector
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
    return hog

def count_people_in_image(image_path, hog):
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not read image at {image_path}")
        return 0
    
    # Resize for better detection (maintain aspect ratio)
    height, width = image.shape[:2]
    new_width = 800  # Target width for processing
    scaling_factor = new_width / width
    new_height = int(height * scaling_factor)
    image = cv2.resize(image, (new_width, new_height))
    
    # Convert to grayscale for better detection in some cases
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Detect people in the image with optimized parameters
    (rects, weights) = hog.detectMultiScale(gray, 
                                          winStride=(4, 4),
                                          padding=(16, 16),
                                          scale=1.03)  # More sensitive
    
    # Draw rectangles around detected people
    for (x, y, w, h) in rects:
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 255, 0), 2)
    
    # Display the count on the image
    count = len(rects)
    cv2.putText(image, f"People Count: {count}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    
    # Show the output image
    cv2.imshow("People Detection", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    
    return count

def count_people_in_video(video_path, hog):
    # Open the video file or webcam
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video source {video_path}")
        return
    
    while True:
        # Read a frame from the video
        ret, frame = cap.read()
        if not ret:
            break
        
        # Resize frame for faster processing (maintain aspect ratio)
        frame = cv2.resize(frame, (800, int(frame.shape[0] * (800/frame.shape[1]))))
        
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect people with video-optimized parameters
        (rects, weights) = hog.detectMultiScale(gray,
                                              winStride=(4, 4),
                                              padding=(16, 16),
                                              scale=1.05)
        
        # Draw rectangles around detected people
        for (x, y, w, h) in rects:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Display the count on the frame
        count = len(rects)
        cv2.putText(frame, f"People Count: {count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        
        # Display the resulting frame
        cv2.imshow('People Detection', frame)
        
        # Press 'q' to exit
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release the video capture object and close windows
    cap.release()
    cv2.destroyAllWindows()

def main():
    # Initialize the detector
    hog = initialize_detector()
    
    print("Crowd Counting System")
    print("1. Count people in an image")
    print("2. Count people in a video")
    print("3. Real-time counting from webcam")
    
    choice = input("Enter your choice (1-3): ")
    
    if choice == '1':
        image_path = input("Enter image path (e.g., crowd.jpg): ").strip()
        count = count_people_in_image(image_path, hog)
        print(f"Total people counted: {count}")
    elif choice == '2':
        video_path = input("Enter video path (e.g., crowd.mp4): ").strip()
        count_people_in_video(video_path, hog)
    elif choice == '3':
        print("Starting webcam... Press 'q' to quit")
        count_people_in_video(0, hog)  # 0 for webcam
    else:
        print("Invalid choice")

if __name__ == "__main__":
    main()