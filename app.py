import gradio as gr
from transformers import pipeline

classifieur = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

def classifier_image(image):
    resultats = classifieur(image)
    return {
        element["label"]: float(element["score"])
        for element in resultats[:5]
    }

demo = gr.Interface(
    fn=classifier_image,
    inputs=gr.Image(type="pil", label="Charger une image"),
    outputs=gr.Label(num_top_classes=5),
    title="Classification d'images",
    description="Predictions generees par un modele pre-entraine"
)

demo.launch()