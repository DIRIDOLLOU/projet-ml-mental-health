import pandas as pd
import numpy as np

df = pd.read_csv(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\data\processed\dataset_final.csv')

target = 'Have you ever sought treatment for a mental health issue from a mental health professional?'
#Avez-vous déjà consulté un professionnel de la santé mentale pour un problème de santé mentale ?

X = df.drop(target, axis=1)
y = df[target]

print(X.shape)
print(y.shape)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(X_train.shape)
print(X_test.shape)
#--------------------------------------
#DecisionTreeClassifier
#--------------------------------------
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
steps = [('scaler', StandardScaler()), ('model', DecisionTreeClassifier())]
#on stardadise les donner pour qu'ils soie tous sur la meme tranche 

p1 = Pipeline(steps) #on fais une pipeline pour ordonner les etapes pour faire tous au fure et a messure

p1.fit(X_train, y_train)# le .fit vas permettre de d'entrainer le model donc en stardardisant et apres en fessant le decisiontree
pred = p1.predict(X_test)

print(pred)

from sklearn.metrics import recall_score, precision_score, f1_score

print("Recall :", recall_score(y_test, pred))# 71% qui on vraiment consulté un professionnel
print("Precision :", precision_score(y_test, pred))# "a consulté un professinnel", il a raison 68% du temps
print("F1 :", f1_score(y_test, pred)) #moyenne entre Recall et Precision


### optimisation des hyperparamètres###
from sklearn.model_selection import GridSearchCV#teste toute les parametre possible pour garde la meilleur 
import numpy as np

parameters = {"model__min_samples_leaf": np.arange(1, 4), #nombre minimum de personnes dans une feuille de l'arbre
              "model__max_depth": [10, 15, 20]}# la profondeur maximale de l'arbre 

grid = GridSearchCV(p1, param_grid=parameters, cv=5)#validation croisé
grid.fit(X_train, y_train)

print(grid.best_params_)
print(grid.best_score_)

#on utiliser les meilleur parametre pour notre decisiontreeClassifier 
dt = DecisionTreeClassifier(
    min_samples_leaf = grid.best_params_['model__min_samples_leaf'], 
    max_depth = grid.best_params_['model__max_depth']
)
dt.fit(X_train, y_train)
pred_dt = dt.predict(X_test)

print("Recall :", recall_score(y_test, pred_dt))
print("Precision :", precision_score(y_test, pred_dt))
print("F1 :", f1_score(y_test, pred_dt))


#---------------------------------------------------
#RandomForestClassifier
#---------------------------------------------------
from sklearn.ensemble import RandomForestClassifier

steps_rf = [('scaler', StandardScaler()), ('model', RandomForestClassifier())]
p2 = Pipeline(steps_rf)

p2.fit(X_train, y_train)
pred_rf = p2.predict(X_test)

print("Recall :", recall_score(y_test, pred_rf))
print("Precision :", precision_score(y_test, pred_rf))
print("F1 :", f1_score(y_test, pred_rf))

parameters_rf = {
    "model__n_estimators": [50, 100, 200],
    "model__max_depth": [10, 15, 20],
    "model__min_samples_leaf": np.arange(1, 4)
}

grid_rf = GridSearchCV(p2, param_grid=parameters_rf, cv=5)
grid_rf.fit(X_train, y_train)

print(grid_rf.best_params_)
print(grid_rf.best_score_)

rf_final = RandomForestClassifier(
    n_estimators=grid_rf.best_params_['model__n_estimators'],
    max_depth=grid_rf.best_params_['model__max_depth'],
    min_samples_leaf=grid_rf.best_params_['model__min_samples_leaf']
)

rf_final.fit(X_train, y_train)
pred_rf_final = rf_final.predict(X_test)

print("Recall :", recall_score(y_test, pred_rf_final))
print("Precision :", precision_score(y_test, pred_rf_final))
print("F1 :", f1_score(y_test, pred_rf_final))

#---------------------------------------------------
#LogisticRegression
#---------------------------------------------------

from sklearn.linear_model import LogisticRegression

steps_lr = [('scaler', StandardScaler()), ('model', LogisticRegression(max_iter=1000))]
p3 = Pipeline(steps_lr)

p3.fit(X_train, y_train)
pred_lr = p3.predict(X_test)

print("Recall :", recall_score(y_test, pred_lr))
print("Precision :", precision_score(y_test, pred_lr))
print("F1 :", f1_score(y_test, pred_lr))

parameters_lr = {
    "model__C": [0.001, 0.01, 0.1, 1, 10, 100]
}

grid_lr = GridSearchCV(p3, param_grid=parameters_lr, cv=5)
grid_lr.fit(X_train, y_train)

print(grid_lr.best_params_)
print(grid_lr.best_score_)

lr_final = LogisticRegression(
    C=grid_lr.best_params_['model__C'],
    max_iter=1000
)

lr_final.fit(X_train, y_train)
pred_lr_final = lr_final.predict(X_test)

print("Recall :", recall_score(y_test, pred_lr_final))
print("Precision :", precision_score(y_test, pred_lr_final))
print("F1 :", f1_score(y_test, pred_lr_final))

#---------------------------------------------------
#KNeighborsClassifier
#---------------------------------------------------

from sklearn.neighbors import KNeighborsClassifier

steps_knn = [('scaler', StandardScaler()), ('model', KNeighborsClassifier())]
p4 = Pipeline(steps_knn)

p4.fit(X_train, y_train)
pred_knn = p4.predict(X_test)

print("Recall :", recall_score(y_test, pred_knn))
print("Precision :", precision_score(y_test, pred_knn))
print("F1 :", f1_score(y_test, pred_knn))

parameters_knn = {
    "model__n_neighbors": np.arange(3, 15),
    "model__weights": ['uniform', 'distance']
}

grid_knn = GridSearchCV(p4, param_grid=parameters_knn, cv=5)
grid_knn.fit(X_train, y_train)

print(grid_knn.best_params_)
print(grid_knn.best_score_)

knn_final = KNeighborsClassifier(
    n_neighbors=grid_knn.best_params_['model__n_neighbors'],
    weights=grid_knn.best_params_['model__weights']
)

knn_final.fit(X_train, y_train)
pred_knn_final = knn_final.predict(X_test)

print("Recall :", recall_score(y_test, pred_knn_final))
print("Precision :", precision_score(y_test, pred_knn_final))
print("F1 :", f1_score(y_test, pred_knn_final))
#-------------------------
#Méthode ensemblistes
#-------------------------
#VotingClassifier
#-------------------------

from sklearn.ensemble import VotingClassifier

voting = VotingClassifier(estimators=[
    ('dt', DecisionTreeClassifier()),
    ('rf', RandomForestClassifier()),
    ('lr', LogisticRegression(max_iter=1000))
], voting='soft')

voting.fit(X_train, y_train)
pred_voting = voting.predict(X_test)

print("Recall :", recall_score(y_test, pred_voting))
print("Precision :", precision_score(y_test, pred_voting))
print("F1 :", f1_score(y_test, pred_voting))

#-------------------
#AdaBoostClassifier
#-------------------

from sklearn.ensemble import AdaBoostClassifier

ada = AdaBoostClassifier(n_estimators=100, random_state=42)

ada.fit(X_train, y_train)
pred_ada = ada.predict(X_test)

print("Recall :", recall_score(y_test, pred_ada))
print("Precision :", precision_score(y_test, pred_ada))
print("F1 :", f1_score(y_test, pred_ada))

from sklearn.model_selection import GridSearchCV

steps_ada = [('scaler', StandardScaler()), ('model', AdaBoostClassifier(random_state=42))]
p_ada = Pipeline(steps_ada)

parameters_ada = {
    "model__n_estimators": [50, 100, 200],
    "model__learning_rate": [0.01, 0.1, 1.0]
}

grid_ada = GridSearchCV(p_ada, param_grid=parameters_ada, cv=5)
grid_ada.fit(X_train, y_train)

print(grid_ada.best_params_)
print(grid_ada.best_score_)

ada_final = AdaBoostClassifier(
    n_estimators=grid_ada.best_params_['model__n_estimators'],
    learning_rate=grid_ada.best_params_['model__learning_rate'],
    random_state=42
)

ada_final.fit(X_train, y_train)
pred_ada_final = ada_final.predict(X_test)

print("Recall :", recall_score(y_test, pred_ada_final))
print("Precision :", precision_score(y_test, pred_ada_final))
print("F1 :", f1_score(y_test, pred_ada_final))
#--------------------------------------
#courbe ROC
#--------------------------------------
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

pred_proba_rf = p2.predict_proba(X_test)

fpr0_rf, tpr0_rf, _ = roc_curve(y_test == 0, pred_proba_rf[:, 0])
fpr1_rf, tpr1_rf, _ = roc_curve(y_test == 1, pred_proba_rf[:, 1])

plt.figure()
plt.plot(fpr0_rf, tpr0_rf, label="class0")
plt.plot(fpr1_rf, tpr1_rf, label="class1")
plt.plot([0, 1], [0, 1], color='black', linestyle='--')
plt.xlabel("Proportion mal classée")
plt.ylabel("Proportion bien classée")
plt.title('Courbe ROC - Random Forest')
plt.legend(loc="lower right")
plt.show()

import joblib, os

os.makedirs(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\models', exist_ok=True)
joblib.dump(p2, r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\models\rf_model.joblib')


import json

os.makedirs(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\src', exist_ok=True)

model_info = {
    'feature_names': X.columns.tolist(),
    'defaults': {col: float(X_train[col].mode()[0]) for col in X.columns}
}
with open(r'C:\Users\teodi\Documents\ESME\cours inge 2\machine learning\projet ML fini\src\model_info.json', 'w') as f:
    json.dump(model_info, f, indent=2)
print("model_info.json sauvegardé !")