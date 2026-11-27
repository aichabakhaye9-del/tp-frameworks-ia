import numpy as np
import pandas as pd

valeurs = np.array([12, 15, 18, 20])
print("Moyenne :", valeurs.mean())

table = pd.DataFrame({
    "semaine": [1, 2, 3, 4],
    "mesure": valeurs
})
print(table)