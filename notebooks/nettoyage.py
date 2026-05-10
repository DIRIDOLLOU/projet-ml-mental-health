import pandas as pd
df = pd.read_csv(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\data\raw\mental-heath-in-tech-2016_20161114.csv')

print(df.isnull().sum())#valeurs manquantes par colonne

print(df.info())#str, float, int64 par colones 

print(df.dtypes)

print(df.shape)#(1433, 63)

print(df.head())

#on suprrime  les colones avec plus de 50% de valeur manquante 
seuil = 0.50
pct_nan = df.isnull().mean()
cols_a_supprimer = pct_nan[pct_nan > seuil].index.tolist() #ca vas stockes toute les colones qui sont pas utilisables

df = df.drop(columns=cols_a_supprimer) #.drop qui va enlever les colones qui >50%

print(df.shape) # on en a suprrimer 13 (1433, 50)

#on vas remplacer les NAN par la moyenne dans les colones int64, float64
cols_num = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
for i in cols_num:
    df[i] = df[i].fillna(df[i].mean())# fillna remplie les valeur manquant donc NAN et mean ducoup fais leur moyenne
    

print(df.select_dtypes(include=['int64', 'float64']).isnull().sum())
#Is your employer primarily a tech company/organization? 287
#il y a 287 NAN donc on vas devoir la traiter 

print(df['Is your employer primarily a tech company/organization?'].value_counts())
#Is your employer primarily a tech company/organization?
#1.0    883
#0.0    263

#on remplace les 287 NAN par des 1 
cols_binaires = ['Is your employer primarily a tech company/organization?']
for i in cols_binaires:
    df[i] = df[i].fillna(df[i].mode()[0]) #on prend la premiere ligne donc un 1 
    
print(df.select_dtypes(include=['int64', 'float64']).isnull().sum())


# traite la donner pour voir si on peut l'utiliser donc differencié (les Réponses à choix) et (Texte libre)
for col in df.select_dtypes(include='object').columns:
    print(col, '→', df[col].nunique(), 'valeurs uniques')

#on a donc des valeur avec beaucoup de valeurs uniques mais on vas esseay d'engarde un max 
#comme le gender donc peut traiter 

def standardiser_genre(g):
    
    if pd.isna(g): #isna renvoie un true pour le mettre en Other 
        return 'Other'
    
    g = str(g).lower().strip() # pour prendre que les string, les mettre en minuscule et les enlever les espaces 
    if g in ['male', 'm', 'man', 'men', 'cis male', 'cis man', 'male (cis)', 'maile', 'mal', 'make']:
        return 'Male'
    
    elif g in ['female', 'f', 'woman', 'women', 'cis female', 'femail', 'femake', 'girl']:
        return 'Female'
    
    else:
        return 'Other'

df['What is your gender?'] = df['What is your gender?'].apply(standardiser_genre) #applique la fonction pour chaque ligne 

print(df['What is your gender?'].value_counts())



# Supprimer les colonnes texte libre inutilisables
cols_a_supprimer = [
    'Why or why not?',
    'Why or why not?.1',
    'Which of the following best describes your work position?',
    'What US state or territory do you live in?',
    'What US state or territory do you work in?',
    'What country do you live in?',
    'What country do you work in?'
]

df = df.drop(columns=cols_a_supprimer)
print(df.shape)

#on regarde combien il y a de NAN dans dans les colones str
print(df.select_dtypes(include='object').isnull().sum())

cols_object = df.select_dtypes(include='object').columns
for col in cols_object:
    df[col] = df[col].fillna(df[col].mode()[0])

print(df.select_dtypes(include='object').isnull().sum())


#dans le rapport il faut dire quelle sont les colones qu'on a supprimer et pourquoi en conclusion de la partie netoyage 

# Nettoyage de l'age - supprimer les valeurs aberrantes
print("Age avant nettoyage :")
print(df['What is your age?'].describe())

# On garde uniquement les ages entre 15 et 75 ans
df = df[(df['What is your age?'] >= 15) & (df['What is your age?'] <= 75)]

print("Age après nettoyage :")
print(df['What is your age?'].describe())
print("Lignes restantes :", df.shape)

#on utiliser le labelencoder pour remplacer les str par des int pour traiter la base 
from sklearn.preprocessing import LabelEncoder
import json, os

def categorical_features(df):
    object_columns = df.select_dtypes(include='object').columns
    label_encoder = LabelEncoder()
    mappings = {}  # on sauvegarde les mappings pour le formulaire HTML
    for col in object_columns:
        label_encoder.fit(df[col])
        mappings[col] = {str(v): int(i) for i, v in enumerate(label_encoder.classes_)}
        df[col] = label_encoder.transform(df[col])
    
    # Export des mappings (utile pour le formulaire HTML)
    mappings_path = r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\src\label_mappings.json'
    os.makedirs(os.path.dirname(mappings_path), exist_ok=True)
    with open(mappings_path, 'w', encoding='utf-8') as f:
        json.dump(mappings, f, indent=2, ensure_ascii=False)
    print("label_mappings.json sauvegarde dans src/")
    
    return df

df = categorical_features(df)
print(df.dtypes)
print("NaN restants :", df.isnull().sum().sum())

df.to_csv(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\data\processed\dataset_propre.csv', index=False)


# part la suite il faut faire un optimisation avec des hyperparamettre pour suprimé les colones (les fitcheers)

