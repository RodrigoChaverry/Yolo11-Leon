from ultralytics import YOLO

print("Cargando el modelo leon")
model = YOLO("best.pt") 

print("Analizando la imagen")
resultados = model.predict(source="leon2.jpg", save=True)

print("\n--- Detalles Avanzados de la Detección ---")
for resultado in resultados:
    tiempo_ms = resultado.speed['inference'] # para extraer el tiempo de inferencia
    print(f" Tiempo de procesamiento: {tiempo_ms:.2f} ms")
    
    cajas = resultado.boxes # para extraer los datos de las cajas detectadas
    
    if len(cajas) == 0:
        print("No se encontraron objetos en la imagen.")
        
    for i, caja in enumerate(cajas):
        confianza = float(caja.conf[0]) * 100  # para el nivel de confianza del 0 al 100%
        
        clase_id = int(caja.cls[0]) # para obtener el nombre de la clase (ej. 'lion')
        nombre_clase = model.names[clase_id]
        
        coords = [int(p) for p in caja.xyxy[0].tolist()] # para las coordenadas de la caja izquierda, arriba, derecha, abajo
        
        print(f"Detección #{i+1}:")
        print(f"  - Objeto: {nombre_clase}")
        print(f"  - Confianza: {confianza:.2f}%")
        print(f"  - Ubicación en píxeles: {coords}")