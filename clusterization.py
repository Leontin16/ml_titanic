import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

# 1. Загрузка данных (используем твой обработанный файл)
df = pd.read_csv('titanic_processed.csv')

# Отделяем целевую метку для сравнения, но НЕ используем её в обучении
y_true = df['Survived']
X = df.drop('Survived', axis=1)

# 2. Масштабирование (Критически важно для KMeans и PCA)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Понижение размерности с помощью PCA для визуализации (до 2D)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Создадим DataFrame для визуализации
pca_df = pd.DataFrame(data=X_pca, columns=['PC1', 'PC2'])
pca_df['Survived'] = y_true

# 4. Кластеризация тремя методами

# Метод 1: KMeans (ставим n=2, так как у нас 2 класса выживания)
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
pca_df['KMeans_Labels'] = kmeans.fit_predict(X_scaled)

# Метод 2: DBSCAN
# Подбираем eps и min_samples. Для Титаника часто 0.5-1.5
dbscan = DBSCAN(eps=1.5, min_samples=5)
pca_df['DBSCAN_Labels'] = dbscan.fit_predict(X_scaled)

# Метод 3: Агломеративная кластеризация (Иерархическая)
agglo = AgglomerativeClustering(n_clusters=2)
pca_df['Agglo_Labels'] = agglo.fit_predict(X_scaled)

# 5. Визуализация результатов
fig, axes = plt.subplots(2, 2, figsize=(15, 12))
fig.suptitle('Сравнение методов кластеризации (PCA Projection)', fontsize=16)

# Истинные метки
sns.scatterplot(x='PC1', y='PC2', hue='Survived', data=pca_df, ax=axes[0, 0], palette='viridis')
axes[0, 0].set_title('Истинные метки (Survived)')

# KMeans
sns.scatterplot(x='PC1', y='PC2', hue='KMeans_Labels', data=pca_df, ax=axes[0, 1], palette='tab10')
axes[0, 1].set_title('K-Means Clustering')

# DBSCAN
sns.scatterplot(x='PC1', y='PC2', hue='DBSCAN_Labels', data=pca_df, ax=axes[1, 0], palette='tab10')
axes[1, 0].set_title('DBSCAN Clustering')

# Agglomerative
sns.scatterplot(x='PC1', y='PC2', hue='Agglo_Labels', data=pca_df, ax=axes[1, 1], palette='tab10')
axes[1, 1].set_title('Agglomerative Clustering')

plt.tight_layout(rect=[0, 0.03, 1, 0.95])
plt.show()

# 6. Сравнение с истинными метками (Метрики)
print("--- Метрики сравнения кластеров с реальностью ---")

def calculate_metrics(name, labels_true, labels_pred):
    # Убираем шум для DBSCAN (-1) при расчете некоторых метрик, если нужно, 
    # но ARI/NMI справляются и так.
    ari = adjusted_rand_score(labels_true, labels_pred)
    nmi = normalized_mutual_info_score(labels_true, labels_pred)
    print(f"{name}:")
    print(f"  Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"  Normalized Mutual Info (NMI): {nmi:.4f}\n")

calculate_metrics("K-Means", y_true, pca_df['KMeans_Labels'])
calculate_metrics("DBSCAN", y_true, pca_df['DBSCAN_Labels'])
calculate_metrics("Agglomerative", y_true, pca_df['Agglo_Labels'])