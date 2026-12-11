"""AŞAMA 4 — Sınıflandırma.

CSV okunur, ``--feature-set`` (rgb|hsv|lab|hsv+lab|all) ile öznitelik grubu seçilir.
Kural tabanlı baseline + SVM, kNN, RF, LR; StandardScaler + Pipeline,
``group_id`` ile gruplu ve stratified split, 5-fold StratifiedGroupKFold CV ve GridSearchCV.
"""
