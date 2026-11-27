import gradio as gr
from transformers import pipeline

# Charger le modèle
analyseur = pipeline(
    "text-classification",
    model="cardiffnlp/twitter-roberta-base-sentiment-latest"
)

# Fonction d'analyse des sentiments
def analyser_sentiment(texte):
    resultats = analyseur(texte, top_k=None)

    return {
        element["label"]: float(element["score"])
        for element in resultats
    }

# Creer l'interface
demo = gr.Interface(
    fn=analyser_sentiment,
    inputs=gr.Textbox(label="Entrez votre texte"),
    outputs=gr.Label(num_top_classes=3),
    title="Analyse des sentiments",
    description="Classification d'un texte : positif, negatif ou neutre"
)

# Lancer l'application
demo.launch()