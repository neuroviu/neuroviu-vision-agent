import cv2
import numpy as np
from pathlib import Path

input_path = Path("test_images/participant.jpg")

image = cv2.imread(str(input_path))

if image is None:
    raise FileNotFoundError(f"Could not load {input_path}")

height, width = image.shape[:2]

# Make a wider white canvas so we can deliberately
# position the participant left or right.
canvas_width = width * 2


def make_positioned_image(position):
    canvas = np.full(
        (height, canvas_width, 3),
        255,
        dtype=np.uint8
    )

    if position == "left":
        x_offset = 0
    elif position == "right":
        x_offset = canvas_width - width
    else:
        x_offset = (canvas_width - width) // 2

    canvas[:, x_offset:x_offset + width] = image

    return canvas


left_image = make_positioned_image("left")
right_image = make_positioned_image("right")

cv2.imwrite("test_images/participant_left.jpg", left_image)
cv2.imwrite("test_images/participant_right.jpg", right_image)

print("Created:")
print("test_images/participant_left.jpg")
print("test_images/participant_right.jpg")

# Create a no-face test image
blank_image = np.full(
    (600, 800, 3),
    255,
    dtype=np.uint8,
)

cv2.imwrite(
    "test_images/no_face.jpg",
    blank_image,
)

print("Created test_images/no_face.jpg")