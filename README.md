# FencingLy · Entrenamiento y análisis de vídeo

Procesa fragmentos de florete, revisa las acciones con el vídeo original y consulta perfiles por tirador, rival, torneo y modalidad.

## Primera campaña en Google Colab

1. Abre [FencingLy en Colab](https://colab.research.google.com/github/EXCALOFRIO/FENCINGLY_PROYECTO/blob/main/FencingLy_Colab.ipynb). También puedes descargar [el cuaderno](FencingLy_Colab.ipynb) e importarlo con **Archivo → Subir cuaderno**.
2. Elige **Entorno de ejecución → Cambiar tipo de entorno → T4 GPU**. Si solo tienes CPU, elige `auto` en `DISPOSITIVO`.
3. Pulsa **Ejecutar todas** y autoriza Drive. La primera ejecución descarga una revisión concreta del proyecto y los modelos de detección, entrena la referencia de punto con datos históricos y procesa tres vídeos de demostración.
4. Abre el informe descargado en **Campañas**. Para reproducir un clip, elige su MP4 en `Mi unidad/FencingLy/campanas/primera/videos`. El visor verifica la huella del archivo. [Visor y aplicación](https://github.com/EXCALOFRIO/FENCINGLY_AI_FRONT#abrir-una-campa%C3%B1a-de-colab)

| Quiero | Qué cambio en el cuaderno |
| --- | --- |
| Usar mi propio vídeo | Guardo el MP4 corto en `Mi unidad/FencingLy` y escribo el nombre con extensión en `VIDEO_PROPIO`. Se identifica por contenido y se revisa sin etiquetas del catálogo. |
| Reanudar | Mantengo `CAMPANA` y vuelvo a ejecutar. Para pausar, creo un archivo vacío `PARAR` en la carpeta de la campaña. Lo retiro para continuar. |
| Ver los perfiles disponibles | Elijo `FUENTE = catalogo` en la última celda. Para las mediciones anteriores uso `historico`. Para los vídeos procesados uso `campana`. |
| Analizar una selección | Escribo un nombre de tirador o un torneo en los filtros de la última celda. `MAX_DETALLES` limita las trayectorias del visor. Las tablas incluyen la selección completa. |
| Ampliar la muestra | Selecciono `dos-luces`, `anotados` o `florete` y mantengo un límite en `MAX_NUEVOS`. |
| Probar mi copia del código | Activo `SUBIR_ZIP` y elijo un ZIP del proyecto con una única entrada `fencingly.py`. En siguientes sesiones se reutiliza `Mi unidad/FencingLy/proyecto.zip`. |

## Ejecución local o en otra GPU

Desde la raíz del repositorio, usa un entorno de Python 3.12 con PyTorch y TorchVision compatibles con el equipo. El cuaderno conserva las versiones de Colab. [Instalación de PyTorch](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -r requirements-colab.txt
python fencingly.py --trabajo workspace/primera --device auto comprobar
python fencingly.py --trabajo workspace/primera --device auto entrenar --tipo ventana --epocas 30
python fencingly.py --trabajo workspace/primera --device auto extraer --conjunto demo --descargar --max-nuevos 3 --conservar-videos --modelo ventana
python fencingly.py --trabajo workspace/primera estado --verificar
python fencingly.py --trabajo workspace/primera exportar --fuente campana --modelo ventana
```

Para reutilizar los MP4 del catálogo en disco, sustituye `--descargar` por `--videos /ruta/a/videos`. Para un fragmento propio puedes extraer y exportar directamente.

```bash
python fencingly.py --trabajo workspace/propios --device cpu extraer --video /ruta/clip.mp4
python fencingly.py --trabajo workspace/propios exportar --fuente campana
```

Cada campaña guarda los resultados bajo `clips/`, el entrenamiento en `modelos/` y los informes en `informes/<fuente>/`. `estado.json` registra las revisiones de cálculo, las huellas SHA-256, el dispositivo, las versiones y los tiempos por etapa. Al repetir la extracción, se procesa desde la primera etapa pendiente, incompatible o dañada. El entrenamiento guarda un punto de control al completar cada época. `--epocas` indica el total deseado.

| Etapa | Evidencia conservada |
| --- | --- |
| Pareja | Detecciones, cajas, tramos útiles y cambios de cámara |
| Poses | Articulaciones, confianza y procedencia por persona. El relleno respeta los cortes de plano y las interrupciones del seguimiento. |
| Luces | Lectura del aparato y movimiento previo. Las manos y el cuerpo tienen máscaras de disponibilidad independientes. |
| Pista | Proyección sobre el suelo, controles de calidad y posiciones medidas, interpoladas o ausentes. El visor usa porcentaje de imagen cuando la escala es experimental. |
| Eventos | Movimientos corporales y controles de cada intervalo. El último gesto de los perfiles debe estar en el mismo plano y terminar como máximo en el fotograma de referencia de la luz. |

## Punto, inicio y prioridad

La referencia de ventana usa los últimos 500 ms de movimiento y el desfase de las luces para estimar **qué lado recibió el punto**. En torneos de prueba acertó 293 de 441. Con el umbral de 0,70 respondió en 108 de 441 y acertó 84 de esas 108 veces. El informe detalla el motivo de cada abstención. Una luz aislada describe una señal del aparato. El instante de encendido sirve como referencia temporal.

Para estudiar **prioridad**, revisa clips con dos luces en el visor con el resultado oculto. Anota inicio y prioridad por separado. Deja como dudosos los casos en que la imagen impide decidir. Descarga las revisiones y guarda el JSON en la carpeta FencingLy de Drive. Activa `ENTRENAR_SERIE`, asigna un nombre nuevo a `NOMBRE_SERIE` e indica el archivo en `REVISIONES`. El entrenamiento de prioridad usa decisiones explícitas de izquierda o derecha.

El modelo de serie usa dos segundos de poses. Con `REVISIONES` vacío el objetivo es el punto del catálogo. Cada torneo se asigna íntegro a entrenamiento, validación o prueba. Hacen falta ejemplos válidos en las tres particiones y ambos lados en entrenamiento. La demo cubre la extracción y revisión. Para entrenar una serie hace falta una muestra más amplia.

```bash
python fencingly.py --trabajo workspace/primera entrenar --tipo serie --nombre prioridad_01 --revisiones /ruta/revisiones.json
python fencingly.py --trabajo workspace/primera exportar --modelo prioridad_01
```

## Perfiles y validación

`visor.json` contiene el informe local. Los CSV desglosan cada lado del fragmento, el perfil de cada tirador y los cruces por rival, torneo y modalidad. Un cruce puede reunir varias rondas. Cada proporción usa los fragmentos con resultado decidido y la anotación correspondiente. El marcador previo se reconstruye solo en acciones individuales con marcador compatible. El histórico conserva las anotaciones disponibles y excluye los gestos resumidos sin controles por evento.

```bash
python fencingly.py --trabajo workspace/primera exportar --fuente catalogo
python fencingly.py --trabajo workspace/primera exportar --fuente historico
python -B -m unittest discover -s tests
python -B -m unittest discover -s 01_extraccion/codigo/tests
```

- [Laboratorio, comparación de campañas y límites de la calibración](https://github.com/EXCALOFRIO/FENCINGLY.AI)
- [Flujo anterior de Windows y mapa del archivo histórico](00_EMPIEZA_AQUI.md)
- [Pruebas de la campaña histórica de 109.799 clips](04_documentacion/PIPELINE_FINAL.md)
