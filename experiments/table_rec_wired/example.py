from recognizer import WiredTableRecognizer


recognizer = WiredTableRecognizer()

html = recognizer.apply("image.png")

print(html)
