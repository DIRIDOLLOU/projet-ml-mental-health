import matplotlib
matplotlib.use('inline')
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\data\processed\dataset_propre.csv')

print(df.shape)#(1430, 43)
print(df.dtypes)

#--------------------------------------
# variable cible
#---------------------------------------

target_col = 'Have you ever sought treatment for a mental health issue from a mental health professional?'
#Avez-vous déjà consulté un professionnel de la santé mentale pour un problème de santé mentale ?

print(df[target_col].value_counts())
#1    837 (oui)
#0    593 (non)

freq = df[target_col].value_counts()
freq.index = ['Oui (a cherché traitement)', 'Non']
freq.plot(kind='bar', color=['green', 'red'])
plt.title("Distribution de la variable cible : Treatment")
plt.ylabel("Nombre de personnes")
plt.xticks(rotation=0)
plt.show()

# ------------------------------------
# distribution de toutes les features pour voir comment il ce comporte 
# ------------------------------------

features = df.drop(columns=[target_col])
features.hist(figsize=(30, 25))
plt.tight_layout()
plt.show()
#le graphique est inutilisable donc on le decompose 

cols = features.columns.tolist()
groupes = [cols[i:i+9] for i in range(0, len(cols), 9)]

for i, groupe in enumerate(groupes):
    features[groupe].hist(figsize=(20, 12))
    plt.suptitle(f'Distribution des features - Groupe {i+1}', y=1.02)
    plt.tight_layout()
    plt.show()


# --------------------------
# distribution du genre
# --------------------------

df['What is your gender?'].value_counts().plot(kind='bar')
plt.title('Distribution du genre')
plt.xlabel('Genre (0=Female, 1=Male, 2=Other)')
plt.ylabel('Nombre de répondants')
plt.show()

print(df['What is your gender?'].value_counts())

# -------------------------
# distribution de l'age
# -------------------------

df['What is your age?'].plot.box()
plt.title('Boite à moustaches - Age')
plt.show()

# ---------------------------
# matrice de corrélation
# ---------------------------

plt.figure(figsize=(20, 15))
sns.heatmap(df.corr(), annot=False, cmap='coolwarm')
plt.title('Matrice de corrélation')
plt.show()

# ------------------------------------------------------
# corrélation de chaque feature avec la variable cible
# ------------------------------------------------------

# corr calulue la corélation entre tous les feature 
# .sort_values pour avoir de plus coréler au moins 
corr_target = df.corr()[target_col].drop(target_col).sort_values(ascending=False)
print(corr_target)


# --------------------------------------------
# sélection des features : corrélation > 0.05
# --------------------------------------------

# abs pour mettre tous en possitif 

features_selectionnees = corr_target[abs(corr_target) > 0.05] 
print("Features retenues :", len(features_selectionnees))
print(features_selectionnees)
#Features retenues : 25
# -------------------------------------------
# suppression des colonnes data leakage
# --------------------------------------------
#entre 0.34 et 0.73
cols_leakage = [
    'Have you been diagnosed with a mental health condition by a medical professional?',
    'Have you had a mental health disorder in the past?',
    'If you have a mental health issue, do you feel that it interferes with your work when being treated effectively?',
    'If you have a mental health issue, do you feel that it interferes with your work when NOT being treated effectively?',
    'Do you currently have a mental health disorder?'
]

features_finales = features_selectionnees.drop(index=cols_leakage)
print("Features finales retenues :", len(features_finales))
print(features_finales.index.tolist())
# Features finales retenues : 20
# ------------------------------------------------------------
# Analyse des features les plus importantes vs target
#--------------------------------------------------------------

# historique familial et treatment
sns.countplot(x='Do you have a family history of mental illness?',
              hue=target_col,
              data=df)
plt.title('Historique familial vs Consultation')
plt.xlabel('Historique familial (0=Non, 1=Oui, 2=Je ne sais pas)')
plt.ylabel('Nombre de personnes')
plt.legend(title='A consulté (0=Non, 1=Oui)')
plt.show()

# genre  et treatment
sns.countplot(x='What is your gender?',
              hue=target_col,
              data=df)
plt.title('Genre vs Consultation')
plt.xlabel('Genre (0=Female, 1=Male, 2=Other)')
plt.ylabel('Nombre de personnes')
plt.legend(title='A consulté (0=Non, 1=Oui)')
plt.show()


# --------------------------------------------------
# sauvegarde du dataset final pour la modélisation
# --------------------------------------------------

cols_finales = features_finales.index.tolist()
cols_finales.append(target_col)

df_final = df[cols_finales]

print(df_final.shape)
df_final.to_csv(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\data\processed\dataset_final.csv', index=False)
