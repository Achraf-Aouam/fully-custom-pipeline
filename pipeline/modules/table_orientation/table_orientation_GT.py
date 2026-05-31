from PIL import Image

# Load the image
image = Image.open("image.png")

# Apply 2-degree rotation
rotated_image = image.rotate(3)

# Save the result
rotated_image.save("rotated_image.png")


"""
this gave me the correct result , visually the table looks correct 
"""
