def generate_text_explanation(pred, confidence):

    if confidence < 0.60:
        return "AI confidence is low. Media cannot be reliably classified."

    if pred == 1:
        return ("Manipulation artifacts detected. "
                "Abnormal blending and texture inconsistencies found.")

    return ("No manipulation patterns detected. "
            "Facial textures and lighting appear consistent.")
