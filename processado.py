import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

# --- 1. Carregar e Limpar Dados (Reexecutar o processo) ---
file_path = 'mushrooms.csv'
df = pd.read_csv(file_path)

# Substituir '?' por NaN
df.replace('?', np.nan, inplace=True)

# Separar features (X) e target (y)
y_raw = df['class']
X_raw = df.drop('class', axis=1)

# Limpeza (remover colunas da análise anterior)
X_clean = X_raw.drop(['stalk-root', 'veil-type'], axis=1)
    
# --- 2. Codificar o target (y) ---
le = LabelEncoder()
y = le.fit_transform(y_raw)
y_df = pd.DataFrame(y, columns=['class'])
# (y_df é 0 para 'e', 1 para 'p')

# --- 3. Criar o Dataset X_ohe (One-Hot Encoding) ---
# Esta é a tradução que usamos para a Árvore de Decisão e MLP
# Usamos o get_dummies, que expande as colunas
X_ohe_df = pd.get_dummies(X_clean, drop_first=True)

print(f"Dataset OHE (para MLP) criado com {X_ohe_df.shape[1]} colunas de features.")

# --- 4. Juntar Features (X_ohe) e Target (y) ---
# Concatenar o target (y) no início e as 91 features (X_ohe) depois
df_processado_ohe = pd.concat([y_df, X_ohe_df], axis=1)

# --- 5. Salvar em CSV ---
output_filename = 'mushrooms_processado_OHE.csv'
df_processado_ohe.to_csv(output_filename, index=False)

print(f"CSV pré-processado (One-Hot Encoded) salvo como: {output_filename}")
print("Primeiras 5 linhas do novo CSV (mostrando apenas algumas colunas):")
print(df_processado_ohe.head())