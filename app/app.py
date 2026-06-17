import streamlit as st
import joblib
from pathlib import Path
import re
from unidecode import unidecode

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "modele_diagnostic.pkl"

st.set_page_config(
    page_title="Diagnostic Médical IA",
    page_icon="🩺",
    layout="centered"
)

@st.cache_resource
def charger_modele():
    return joblib.load(MODEL_PATH)

def nettoyer_texte(texte):
    if texte is None:
        return ""
    texte = str(texte).lower()
    texte = unidecode(texte)
    texte = texte.strip()
    texte = re.sub(r"\s+", " ", texte)
    return texte

dictionnaire_medical = [
    "fievre", "frisson", "frissons", "douleur", "douleurs",
    "abdominale", "abdomen", "ventre", "pelvienne", "toux",
    "cephalee", "fatigue", "vomissement", "diarrhee",
    "brulure", "brulures", "urinaire", "urines", "saignement",
    "hemorragie", "genital", "vaginal", "paludisme", "malaria",
    "anemie", "infection", "respiratoire", "bronchite", "rhinite",
    "hypertension", "hta", "vertige", "dyspnee", "plaie",
    "dermatose", "teigne", "prurit", "gastrite", "gastro",
    "salmonellose"
]

def extraire_entites_medicales(texte):
    texte = nettoyer_texte(texte)
    entites = []

    for terme in dictionnaire_medical:
        pattern = r"\b" + re.escape(terme) + r"\b"
        if re.search(pattern, texte):
            entites.append(terme)

    return " ".join(sorted(set(entites)))

st.title("Application de Diagnostic Médical IA")

st.write("Cette application propose un diagnostic probable à partir des informations du patient.")

st.warning("Cette application est expérimentale et ne remplace pas l'avis d'un médecin.")

if not MODEL_PATH.exists():
    st.error("Le modèle n'existe pas encore. Exécute d'abord le notebook 06_modelisation.ipynb.")
    st.stop()

modele = charger_modele()

age = st.number_input("Âge du patient", min_value=0, max_value=120, value=25)

sexe = st.selectbox("Sexe", ["f", "m"])

etat_civil = st.selectbox(
    "État civil",
    ["celibataire", "marie", "divorce", "veuf"]
)

temperature = st.number_input("Température", min_value=34.0, max_value=43.0, value=36.5)

spo2 = st.number_input("SpO2", min_value=70.0, max_value=100.0, value=98.0)

poids = st.number_input("Poids", min_value=2.0, max_value=250.0, value=60.0)

pouls = st.number_input("Pouls", min_value=30.0, max_value=220.0, value=80.0)

motif = st.text_area(
    "Motif de consultation",
    placeholder="Exemple : fièvre, douleurs abdominales, fatigue..."
)

histoire = st.text_area(
    "Histoire de la maladie",
    placeholder="Exemple : symptômes présents depuis 3 jours..."
)

etat_general = st.selectbox("État général", ["conserve", "altere"])

capacite = st.selectbox("Capacité physique", ["top", "moyen", "bas"])

if st.button("Prédire le diagnostic"):
    texte_medical = f"{motif} {histoire}"
    entites_medicales = extraire_entites_medicales(texte_medical)

    texte_patient = f"""
    age : {age}
    sexe : {sexe}
    etat civil : {etat_civil}
    temperature : {temperature}
    spo2 : {spo2}
    poids : {poids}
    pouls : {pouls}
    motif consultation : {motif}
    histoire maladie : {histoire}
    etat general : {etat_general}
    capacite physique : {capacite}
    entites medicales : {entites_medicales}
    """

    prediction = modele.predict([texte_patient])[0]

    st.success(f"Diagnostic probable : {prediction}")

    st.write("Entités médicales détectées :")
    st.info(entites_medicales if entites_medicales else "Aucune entité médicale détectée")