import cv2
from pathlib import Path

# Locate the image
image_path = Path(__file__).resolve().parent.parent / "dataset" / "original" / "sample.jpg"

# Load the image
image = cv2.imread(str(image_path))

if image is None:
    print("Error: Unable to load image.")
else:
    print("Image loaded successfully!")
    print("Image dimensions:", image.shape)

    # Display the image
    cv2.imshow("Original Image", image)

    cv2.waitKey(0)
    cv2.destroyAllWindows()