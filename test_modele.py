from transformers import pipeline

classifieur = pipeline(
    "image-classification",
    model="google/vit-base-patch16-224"
)

print("Modèle chargé avec succès !")