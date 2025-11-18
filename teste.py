import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import classification_report, accuracy_score

# Modelos
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier

# Ignorar avisos
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
simplefilter("ignore", category=ConvergenceWarning)
simplefilter("ignore", category=UserWarning)


def carregar_e_preparar_dados():
    print("--- 1. carregando e pre-processando dados ---")
    
    file_path = 'shopping_trends.csv' 
    
    # verifica se o arquivo original existe no PC
    if not os.path.exists(file_path):
        print(f" O arquivo '{file_path}' não foi encontrado na pasta.")
        print("coloque o arquivo 'shopping_trends.csv' na mesma pasta deste script.")
        return None, None
        
    df = pd.read_csv(file_path)

    cols_to_drop = ['Customer ID'] 
    if 'Customer ID' in df.columns:
        df = df.drop(cols_to_drop, axis=1)

    # discretização
    if 'Age' in df.columns:
        df['Age_Group'] = pd.cut(df['Age'], bins=[0, 30, 50, 100], labels=['Jovem', 'Adulto', 'Idoso'])
    
    if 'Purchase Amount (USD)' in df.columns:
        df['Spend_Level'] = pd.cut(df['Purchase Amount (USD)'], bins=3, labels=['Baixo', 'Medio', 'Alto'])
    
    if 'Review Rating' in df.columns:
        df['Rating_Level'] = pd.cut(df['Review Rating'], bins=[0, 3.0, 4.0, 5.0], labels=['Baixa', 'Media', 'Alta'])

    if 'Previous Purchases' in df.columns:
        df['Loyalty_Level'] = pd.cut(df['Previous Purchases'], bins=3, labels=['Novato', 'Recorrente', 'Fiel'])

    # remover as colunas numéricas originais
    cols_numericas = ['Age', 'Purchase Amount (USD)', 'Review Rating', 'Previous Purchases']
    cols_presentes = [c for c in cols_numericas if c in df.columns]
    X_clean = df.drop(cols_presentes + ['Subscription Status'], axis=1)
    
    y_raw = df['Subscription Status']
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    
    return X_clean, y

def preparar_dados_para_modelos(X_clean, y):
    print("--- 2. Preparando dado ---")

    arquivo_ohe = 'shopping_processado_OHE.csv'
    arquivo_le = 'shopping_processado_LE.csv'

    y_df = pd.DataFrame(y, columns=['Subscription Status'])

    if not os.path.exists(arquivo_ohe):
        print(f"gerando e salvando '{arquivo_ohe}'...")
        X_ohe = pd.get_dummies(X_clean, drop_first=True)
        df_ohe_final = pd.concat([y_df, X_ohe], axis=1)
        df_ohe_final.to_csv(arquivo_ohe, index=False)
    else:
        print(f"carregando '{arquivo_ohe}' existente...")
        df_ohe_final = pd.read_csv(arquivo_ohe)

    X_ohe = df_ohe_final.drop('Subscription Status', axis=1)

    if not os.path.exists(arquivo_le):
        print(f"gerando e salvando '{arquivo_le}'...")
        oe = OrdinalEncoder()
        X_clean_str = X_clean.astype(str) 
        X_le_array = oe.fit_transform(X_clean_str)
        X_le = pd.DataFrame(X_le_array, columns=X_clean.columns)
        df_le_final = pd.concat([y_df, X_le], axis=1)
        df_le_final.to_csv(arquivo_le, index=False)
    else:
        print(f"carregando '{arquivo_le}' existente...")
        df_le_final = pd.read_csv(arquivo_le)

    X_le = df_le_final.drop('Subscription Status', axis=1)
    
    print("dados prontos e salvos/carregados.\n")
    return X_ohe, X_le

def treinar_e_avaliar_modelos(X_ohe, X_le, y):
    print("--- 3. treinando e avaliando modelos ---")
    
    # Divisão 80/20
    X_train_ohe, X_test_ohe, y_train, y_test = train_test_split(X_ohe, y, test_size=0.2, random_state=42, stratify=y)
    X_train_le, X_test_le, _, _ = train_test_split(X_le, y, test_size=0.2, random_state=42, stratify=y)

    print("\n--- Árvore de Decisão ---")
    dt_clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
    dt_clf.fit(X_train_ohe, y_train)
    y_pred_dt = dt_clf.predict(X_test_ohe)
    print("Relatório de Classificação (Teste 80/20):")
    print(classification_report(y_test, y_pred_dt, target_names=['Sem Assinatura (0)', 'Com Assinatura (1)']))
    cv_scores_dt = cross_val_score(dt_clf, X_ohe, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_dt.mean():.4f}")

    print("\n--- k-Nearest Neighbors ---")
    knn_clf = KNeighborsClassifier(n_neighbors=5, metric='hamming')
    knn_clf.fit(X_train_le, y_train) 
    y_pred_knn = knn_clf.predict(X_test_le)
    print("Relatório de Classificação (Teste 80/20):")
    print(classification_report(y_test, y_pred_knn, target_names=['Sem Assinatura (0)', 'Com Assinatura (1)']))
    cv_scores_knn = cross_val_score(knn_clf, X_le, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_knn.mean():.4f}")

    print("\n--- Naive Bayes ---")
    cnb_clf = CategoricalNB() 
    cnb_clf.fit(X_train_le, y_train) 
    y_pred_cnb = cnb_clf.predict(X_test_le)
    print("Relatório de Classificação (Teste 80/20):")
    print(classification_report(y_test, y_pred_cnb, target_names=['Sem Assinatura (0)', 'Com Assinatura (1)']))
    cv_scores_cnb = cross_val_score(cnb_clf, X_le, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {np.nanmean(cv_scores_cnb):.4f}")

    print("\n--- Perceptron Multicamadas (MLP) ---")
    mlp_clf = MLPClassifier(random_state=42, max_iter=1000, hidden_layer_sizes=(100,))
    mlp_clf.fit(X_train_ohe, y_train)
    y_pred_mlp = mlp_clf.predict(X_test_ohe)
    print("Relatório de Classificação (Teste 80/20):")
    print(classification_report(y_test, y_pred_mlp, target_names=['Sem Assinatura (0)', 'Com Assinatura (1)']))
    cv_scores_mlp = cross_val_score(mlp_clf, X_ohe, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_mlp.mean():.4f}")


def main():
    X_clean, y_full = carregar_e_preparar_dados()
    
    if X_clean is not None:
        X_ohe, X_le = preparar_dados_para_modelos(X_clean, y_full)
        
        # Treina e avalia
        treinar_e_avaliar_modelos(X_ohe, X_le, y_full)
    
    print("\n--- fim ---")

if __name__ == "__main__":
    main()