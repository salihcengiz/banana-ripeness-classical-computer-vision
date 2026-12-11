"""Görüntü okuma/yazma ve veri setini sınıf klasörlerinden listeleme.

Görüntüler OpenCV ile BGR olarak okunur. Klasör adları ``config.CLASS_MAP``
üzerinden proje sınıflarına eşlenir; ``None`` eşlenen klasörler ve
``config.EXCLUDED_FILES`` içindeki dosyalar atlanır. Uzantı kontrolü büyük/küçük harfe
duyarsızdır (``.jpg``, ``.JPG``, ``.jpeg``).

Her görüntüye bir ``group_id`` verilir: küçültülmüş görüntüler arası RMSE'si
``NEAR_DUP_RMSE_MAX`` altında kalan yakın kopyalar aynı gruptadır (veri sızıntısı önlemi).
"""
