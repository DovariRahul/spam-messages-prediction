from flask import Flask, render_template, request
import joblib
import traceback

app = Flask(__name__)

# Load the trained model pipeline
MODEL_PATH = "spam_classifier.pkl"
model = joblib.load(MODEL_PATH)


def predict_message(message: str):
    """
    Predict whether a message is spam or ham and return
    the label and confidence score.
    """
    if not message or not message.strip():
        raise ValueError("Message is empty.")

    # The model is a Pipeline (tfidf + classifier)
    pred_label = model.predict([message])[0]
    proba = model.predict_proba([message])[0]

    # proba is an array like [P(ham), P(spam)] (order depends on classes_)
    classes = list(model.classes_)  # e.g. ['ham', 'spam']
    # Get index of predicted class
    pred_index = classes.index(pred_label)
    confidence = proba[pred_index]

    return pred_label, float(confidence)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error_message = None
    input_text = ""

    if request.method == "POST":
        try:
            input_text = request.form.get("message", "")

            # Basic validation
            if not input_text or not input_text.strip():
                raise ValueError("Please enter a non-empty message.")

            label, conf = predict_message(input_text)

            # Format friendly outputs
            prediction = "Spam" if label.lower() == "spam" else "Ham (Not Spam)"
            confidence = f"{conf * 100:.2f}%"

        except Exception as e:
            error_message = f"Error: {str(e)}"
            # Optional: log the full traceback for debugging
            print(traceback.format_exc())

    return render_template(
        "index.html",
        prediction=prediction,
        confidence=confidence,
        error_message=error_message,
        input_text=input_text,
    )


if __name__ == "__main__":
    # For dev only; use a proper WSGI server (gunicorn, uWSGI) in production
    app.run(debug=True)
