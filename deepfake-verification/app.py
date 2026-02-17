from flask import Flask, render_template, request
from utils.predict import predict_image
import os

app = Flask(__name__)

@app.route("/", methods=["GET","POST"])
def home():
    result = None

    if request.method == "POST":
        file = request.files["file"]
        path = os.path.join("static", "upload.jpg")
        file.save(path)

        result = predict_image(path)

    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
