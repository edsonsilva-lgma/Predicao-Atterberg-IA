# ==============================================================================
# PROJETO: Predição de Limites de Atterberg e Granulometria com IA
# DISCIPLINA: EQM2118 – Modelagem Matemática com Aplicação de IA
# AUTORES: Edson de Oliveira Silva e Lucas Daltro Miguez
# ==============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score, KFold, cross_val_predict, train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.svm import SVR
from sklearn.dummy import DummyRegressor
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             r2_score, mean_absolute_error)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Configurações de visualização
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ==============================================================================
# 1. CARREGAMENTO E TRATAMENTO DOS DADOS
# ==============================================================================
def load_and_preprocess_data(filepath):
    """Carrega e trata os dados, criando as features necessárias."""
    df = pd.read_excel(filepath, sheet_name="Dados Completos")
    
    # Preencher valores ausentes de Gs com a mediana
    df['gs'] = df['gs'].fillna(df['gs'].median())
    
    # Criar target de classificação (1 = Plástico, 0 = Não Plástico)
    df['plastico'] = df['wl (%)'].notna().astype(int)
    
    # Preencher frações granulométricas ausentes com ZERO (ausência = 0%)
    colunas_granulo = ['pedreg (%)', 'areia (%)', 'silte (%)', 'argila (%)']
    for col in colunas_granulo:
        df[col] = df[col].fillna(0)
    
    # Engenharia de Atributos: Razão Silte/Argila
    df['rel_silte_argila'] = df['silte (%)'] / (df['argila (%)'] + 0.001)
    
    return df

# ==============================================================================
# 2. CLASSIFICAÇÃO (Plástico vs Não Plástico)
# ==============================================================================
def train_classification_model(df):
    """Treina e avalia os modelos de classificação."""
    features = ['pedreg (%)', 'areia (%)', 'silte (%)', 'argila (%)', 'rel_silte_argila']
    X = df[features]
    y = df['plastico']
    
    modelos = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42),
        'Regressão Logística': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=42))
    }
    
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    resultados = {}
    
    print("\n" + "="*50 + "\nCLASSIFICAÇÃO (K=5)\n" + "="*50)
    for nome, modelo in modelos.items():
        y_pred = cross_val_predict(modelo, X, y, cv=cv)
        acc = accuracy_score(y, y_pred)
        resultados[nome] = {'acuracia': acc, 'predicoes': y_pred}
        print(f"• {nome}: Acurácia = {acc:.3f} ({acc*100:.1f}%)")
    
    return resultados, X, y

# ==============================================================================
# 3. MODELO DIRETO (Granulometria → Limites)
# ==============================================================================
def train_direct_model(df):
    """Treina e avalia o modelo direto para prever wL e wP."""
    df_plast = df[df['plastico'] == 1].copy()
    features = ['pedreg (%)', 'areia (%)', 'silte (%)', 'argila (%)', 'rel_silte_argila']
    X_reg = df_plast[features]
    y_wl = df_plast['wl (%)']
    y_wp = df_plast['wp (%)']
    
    modelos = {
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42),
        'Regressão Linear': LinearRegression()
    }
    
    def avaliar_regressao(modelo, X, y, cv=5):
        kf = KFold(n_splits=cv, shuffle=True, random_state=42)
        r2 = cross_val_score(modelo, X, y, cv=kf, scoring='r2')
        mae = -cross_val_score(modelo, X, y, cv=kf, scoring='neg_mean_absolute_error')
        return {'R2': (r2.mean(), r2.std()), 'MAE': (mae.mean(), mae.std())}
    
    print("\n" + "="*50 + "\nMODELO DIRETO (K=5)\n" + "="*50)
    for target_nome, y_target in [('wL', y_wl), ('wP', y_wp)]:
        print(f"\n{target_nome}:")
        for nome, modelo in modelos.items():
            res = avaliar_regressao(modelo, X_reg, y_target)
            print(f"  • {nome}: R² = {res['R2'][0]:.3f} ± {res['R2'][1]:.3f} | MAE = {res['MAE'][0]:.2f}%")
    
    return X_reg, y_wl, y_wp

# ==============================================================================
# 4. MODELO INVERSO (Limites → Areia e Argila)
# ==============================================================================
def train_inverse_model(df):
    """Treina e avalia o modelo inverso para prever areia e argila."""
    df_plast = df[df['plastico'] == 1].copy()
    X_inv = df_plast[['wl (%)', 'wp (%)']]
    Y_inv = df_plast[['areia (%)', 'argila (%)']]
    
    modelos = {
        'Random Forest': RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42),
        'Regressão Linear': LinearRegression()
    }
    
    def avaliar_regressao(modelo, X, y, cv=5):
        kf = KFold(n_splits=cv, shuffle=True, random_state=42)
        r2 = cross_val_score(modelo, X, y, cv=kf, scoring='r2')
        mae = -cross_val_score(modelo, X, y, cv=kf, scoring='neg_mean_absolute_error')
        return {'R2': (r2.mean(), r2.std()), 'MAE': (mae.mean(), mae.std())}
    
    print("\n" + "="*50 + "\nMODELO INVERSO (K=5)\n" + "="*50)
    for target in Y_inv.columns:
        print(f"\n{target}:")
        for nome, modelo in modelos.items():
            res = avaliar_regressao(modelo, X_inv, Y_inv[target])
            print(f"  • {nome}: R² = {res['R2'][0]:.3f} ± {res['R2'][1]:.3f} | MAE = {res['MAE'][0]:.2f}%")
    
    return X_inv, Y_inv

# ==============================================================================
# 5. TESTE CEGO 70/30 E ANÁLISE DE OUTLIERS
# ==============================================================================
def blind_test_and_outliers(X_reg, y_wl):
    """Realiza o teste cego 70/30 e identifica as amostras com maiores erros."""
    X_train, X_test, y_train, y_test = train_test_split(X_reg, y_wl, test_size=0.30, random_state=42)
    
    modelo = RandomForestRegressor(n_estimators=100, max_depth=5, min_samples_leaf=3, random_state=42)
    modelo.fit(X_train, y_train)
    y_pred = modelo.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print("\n" + "="*50 + "\nTESTE CEGO 70/30 (wL)\n" + "="*50)
    print(f"• R² = {r2:.3f}")
    print(f"• MAE = {mae:.2f}%")
    
    # Análise de outliers (maiores erros)
    erros = np.abs(y_test - y_pred)
    df_erros = X_test.copy()
    df_erros['wL_Real'] = y_test
    df_erros['wL_Predito'] = y_pred
    df_erros['Erro'] = erros
    
    top_erros = df_erros.sort_values('Erro', ascending=False).head(5)
    print("\nAmostras com maiores erros de predição:")
    print(top_erros[['wL_Real', 'wL_Predito', 'Erro']])
    
    return r2, mae

# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL
# ==============================================================================
if __name__ == "__main__":
    # Caminho do arquivo (ajustar conforme o ambiente)
    filepath = "data/LL_LP_Caracteriz_dados_2026_2_rev2A.xlsx"
    
    print("Iniciando o pipeline de Machine Learning...")
    df = load_and_preprocess_data(filepath)
    print(f"Dados carregados: {df.shape[0]} amostras")
    
    # Executar as etapas
    resultados_class, X, y = train_classification_model(df)
    X_reg, y_wl, y_wp = train_direct_model(df)
    X_inv, Y_inv = train_inverse_model(df)
    r2_cego, mae_cego = blind_test_and_outliers(X_reg, y_wl)
    
    print("\nPipeline concluído com sucesso.")