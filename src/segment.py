"""AŞAMA 2 — Muzu arka plandan ayırma (ikili maske).

Varsayılan yöntem HSV üzerindedir ve tüm deneylerde aynı parametrelerle çalışır:
(S kanalına Otsu VE hue aralığı) VEYA ``V < DARK_V_MAX``, opening/closing, delik
doldurma, en büyük bağlı bileşen. V koşulu, doygunluğu düşük siyahlaşmış muzlar içindir.
Öğrenen yöntem (K-means, GrabCut vb.) kullanılmaz.
"""
