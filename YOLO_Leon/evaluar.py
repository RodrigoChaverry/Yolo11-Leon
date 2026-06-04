from ultralytics import YOLO

model = YOLO("best.pt") # para cargar el modelo

print("Iniciando evaluación general del modelo...")
metricas = model.val(data=" D:/IA_DATOS/INT ARTIFICIAL/YOLO/lion.v1i.yolov11/data.yaml")

print("\n--- Calificaciones Finales del Modelo ---")
print(f"mAP50: {metricas.box.map50:.4f}")
print(f"Precisión: {metricas.box.p[0]:.4f}")
print(f"Recall: {metricas.box.r[0]:.4f}")