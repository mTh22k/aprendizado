import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import classification_report, accuracy_score

# Modelos
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import CategoricalNB
from sklearn.neural_network import MLPClassifier

# Ignorar avisos de convergência do MLP para manter o output limpo
from warnings import simplefilter
from sklearn.exceptions import ConvergenceWarning
# UserWarning é um built-in do Python, não precisa ser importado do sklearn
simplefilter("ignore", category=ConvergenceWarning)
simplefilter("ignore", category=UserWarning) # Deixamos isso para suprimir o aviso


def carregar_e_limpar_dados():
    """Carrega os dados e aplica a limpeza inicial."""
    print("--- 1. Carregando e Limpando Dados ---")
    file_path = 'mushrooms.csv'
    df = pd.read_csv(file_path)

    # Substituir '?' por NaN
    df.replace('?', np.nan, inplace=True)

    # Separar features (X) e target (y)
    y_raw = df['class']
    X_raw = df.drop('class', axis=1)

    # Limpeza (remover colunas da análise anterior)
    X_clean = X_raw.drop(['stalk-root', 'veil-type'], axis=1)
    
    # Codificar o target (y)
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"Mapeamento da classe: {list(le.classes_)} -> {le.transform(le.classes_)}")
    print("Limpeza concluída.\n")
    return X_clean, y

def preparar_pipelines_de_dados(X_clean, y):
    """Cria os dois pipelines de pré-processamento (OHE e LE)."""
    print("--- 2. Preparando Pipelines de Pré-processamento ---")

    # Dataset 1: X_ohe (One-Hot Encoding)
    X_ohe = pd.get_dummies(X_clean, drop_first=True)
    print(f"Shape do X_ohe (para Decision Tree, MLP): {X_ohe.shape}")

    # Dataset 2: X_le (Label Encoding / Ordinal)
    oe = OrdinalEncoder()
    X_le = oe.fit_transform(X_clean)
    print(f"Shape do X_le (para k-NN, Naive Bayes): {X_le.shape}")
    
    # --- Divisão Treino/Teste para AMBOS os datasets ---
    test_size = 0.2
    random_state = 42

    X_train_ohe, X_test_ohe, y_train, y_test = train_test_split(
        X_ohe, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_train_le, X_test_le, y_train_le, y_test_le = train_test_split(
        X_le, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print("Pipelines prontos.\n")
    
    # Retorna todos os dados
    return (X_train_ohe, X_test_ohe, X_train_le, X_test_le, 
            y_train, y_test, X_ohe, X_le, y)


def treinar_e_avaliar_modelos(X_train_ohe, X_test_ohe, X_train_le, X_test_le, y_train, y_test, X_ohe, X_le, y):
    """Treina e avalia todos os 4 modelos da lista."""
    print("--- 3. Treinando e Avaliando Modelos ---")

    # --- Modelo 1: Árvore de Decisão (Decision Tree) ---
    print("\n--- Modelo 1: Árvore de Decisão (criterion='entropy') ---")
    dt_clf = DecisionTreeClassifier(criterion='entropy', random_state=42)
    dt_clf.fit(X_train_ohe, y_train)
    y_pred_dt = dt_clf.predict(X_test_ohe)
    print("Relatório de Classificação (Conjunto de Teste 80/20):")
    print(classification_report(y_test, y_pred_dt, target_names=['Comestível (0)', 'Venenoso (1)']))
    cv_scores_dt = cross_val_score(dt_clf, X_ohe, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_dt.mean():.4f}")

    # --- Modelo 2: k-Nearest Neighbors (k-NN) ---
    print("\n--- Modelo 2: k-Nearest Neighbors (k=5, metric='hamming') ---")
    knn_clf = KNeighborsClassifier(n_neighbors=5, metric='hamming')
    knn_clf.fit(X_train_le, y_train)
    y_pred_knn = knn_clf.predict(X_test_le)
    print("Relatório de Classificação (Conjunto de Teste 80/20):")
    print(classification_report(y_test, y_pred_knn, target_names=['Comestível (0)', 'Venenoso (1)']))
    cv_scores_knn = cross_val_score(knn_clf, X_le, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_knn.mean():.4f}")

    # --- Modelo 3: Naive Bayes (CategoricalNB) ---
    print("\n--- Modelo 3: Naive Bayes (CategoricalNB) ---")
    
    ### ALTERAÇÃO ###
    # Voltamos ao código original, sem o 'categories='
    cnb_clf = CategoricalNB() 
    
    cnb_clf.fit(X_train_le, y_train)
    y_pred_cnb = cnb_clf.predict(X_test_le)
    print("Relatório de Classificação (Conjunto de Teste 80/20):")
    print(classification_report(y_test, y_pred_cnb, target_names=['Comestível (0)', 'Venenoso (1)']))
    
    # O aviso (Warning) pode aparecer aqui, o que é esperado
    cv_scores_cnb = cross_val_score(cnb_clf, X_le, y, cv=5)
    
    ### ALTERAÇÃO ###
    # Usamos np.nanmean para calcular a média, ignorando os 'nan' dos folds que falharam
    print(f"Acurácia Média na Validação Cruzada (5-folds): {np.nanmean(cv_scores_cnb):.4f}")

    # --- Modelo 4: Perceptron Multicamadas (MLP) ---
    print("\n--- Modelo 4: Perceptron Multicamadas (MLP) ---")
    mlp_clf = MLPClassifier(random_state=42, max_iter=500, hidden_layer_sizes=(100,))
    mlp_clf.fit(X_train_ohe, y_train)
    y_pred_mlp = mlp_clf.predict(X_test_ohe)
    print("Relatório de Classificação (Conjunto de Teste 80/20):")
    print(classification_report(y_test, y_pred_mlp, target_names=['Comestível (0)', 'Venenoso (1)']))
    cv_scores_mlp = cross_val_score(mlp_clf, X_ohe, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (5-folds): {cv_scores_mlp.mean():.4f}")
    print("\nTreinamento e Avaliação concluídos.\n")


def executar_selecao_de_atributos(X_ohe, y):
    """Executa o tópico bônus de Seleção de Atributos."""
    print("--- 4. (Opcional) Seleção de Atributos (Wrapper / Forward Selection) ---")
    print("Tentando encontrar as 10 melhores features das 91 (OHE)...")
    
    dt_wrapper = DecisionTreeClassifier(criterion='entropy', random_state=42)
    
    sfs = SequentialFeatureSelector(
        dt_wrapper, 
        n_features_to_select=10, 
        direction='forward', 
        cv=3,
        n_jobs=-1
    )
    
    print("Iniciando SequentialFeatureSelector (Forward)... Isso pode demorar.")
    sfs.fit(X_ohe, y)
    
    selected_features = X_ohe.columns[sfs.get_support()]
    print(f"\nAs 10 features selecionadas foram: {list(selected_features)}")
    
    X_ohe_selecionado = sfs.transform(X_ohe)
    
    print("Avaliando modelo (Decision Tree) APENAS com as 10 features selecionadas:")
    cv_scores_sfs = cross_val_score(dt_wrapper, X_ohe_selecionado, y, cv=5)
    print(f"Acurácia Média na Validação Cruzada (apenas 10 features): {cv_scores_sfs.mean():.4f}")


# --- Função Principal para Executar o Script ---
def main():
    # Etapa 1
    X_clean, y = carregar_e_limpar_dados()
    
    # Etapa 2
    (X_train_ohe, X_test_ohe, X_train_le, X_test_le, 
     y_train, y_test, X_ohe, X_le, y_full) = preparar_pipelines_de_dados(X_clean, y)
    
    # Etapa 3
    treinar_e_avaliar_modelos(
        X_train_ohe, X_test_ohe, X_train_le, X_test_le, 
        y_train, y_test, X_ohe, X_le, y_full
    )
    
    # Etapa 4 (Opcional)
    # executar_selecao_de_atributos(X_ohe, y_full)
    
    print("\n--- Fim do Script ---")

# Executa a função principal quando o script é rodado
if __name__ == "__main__":
    main()