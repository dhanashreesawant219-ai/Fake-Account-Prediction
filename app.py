from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model
model = pickle.load(open("model/model.pkl", "rb"))

# Load scaler
scaler = pickle.load(open("model/scalar.pkl", "rb"))


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        profile_pic = float(request.form["profile_pic"])
        ratio_numlen_username = float(request.form["ratio_numlen_username"])
        len_fullname = float(request.form["len_fullname"])
        ratio_numlen_fullname = float(request.form["ratio_numlen_fullname"])
        sim_name_username = float(request.form["sim_name_username"])
        len_desc = float(request.form["len_desc"])
        extern_url = float(request.form["extern_url"])
        private = float(request.form["private"])
        num_posts = float(request.form["num_posts"])
        num_followers = float(request.form["num_followers"])
        num_following = float(request.form["num_following"])

        features = np.array([[profile_pic,
                              ratio_numlen_username,
                              len_fullname,
                              ratio_numlen_fullname,
                              sim_name_username,
                              len_desc,
                              extern_url,
                              private,
                              num_posts,
                              num_followers,
                              num_following]])

        # Normalize input
        features = scaler.transform(features)

        prediction = model.predict(features)

        if prediction == 0:
            result = "Real Account"
        else:
            result = "Fake Account"

        return render_template("index.html", prediction_text=result)

    except Exception as e:
        return render_template("index.html",
                               prediction_text=f"Error: {str(e)}")


if __name__ == "__main__":
    app.run(debug=True)