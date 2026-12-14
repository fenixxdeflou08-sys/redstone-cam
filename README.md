# REDSTONE Cam v2 — Super Zoom

App de cámara para el Samsung S23 Ultra, pensada para que el zoom alto salga más limpio y natural.

## Qué hace

- **Zoom real con los lentes.** Usa el zoom del sistema (`CONTROL_ZOOM_RATIO`), así la app pasa sola al tele 3x y al periscopio 10x en vez de recortar el sensor principal.
- **Super zoom (más de 10x).** Saca la foto con el periscopio a 10x y hace el resto del zoom en la app: recorta, fusiona y escala. No usa el "acuarela" de Samsung.
- **Fusión multi-foto.** Toma una ráfaga de 2 a 8 fotos, elige la más nítida, descarta las movidas, alinea el resto y las promedia. Así baja el ruido y aparece detalle real.
- **Mejora IA.** Usa un modelo ESRGAN x4 en TensorFlow Lite que reconstruye el detalle al escalar. Se aplica cuando el recorte es de hasta unos 0,7 MP, o sea, desde unos 15x a 20x hacia arriba.
- **Reconocer sujeto.** ML Kit detecta objetos en vivo, sin internet. El sujeto principal se marca en rojo, y la exposición y el enfoque se ajustan a él (sirve para el contraluz). Si lo tocas, queda fijado y la app lo sigue. Si lo tocas de nuevo, se suelta. Si tocas otro punto, mide ahí.
- **Anti contraluz.** Aplica CLAHE sobre la luminancia para levantar el sujeto oscuro contra el cielo.
- **Estabilizador.** Lee el giroscopio y dispara cuando el teléfono está quieto (espera como máximo 2,5 s).
- **Modo Pro.** ISO y obturador manuales. En automático tienes compensación EV.
- **Nitidez** regulable.

Las fotos se guardan en **Imágenes/REDSTONE**.

## Compilar con GitHub

1. Crea un repo nuevo, por ejemplo `redstone-cam`, y sube todo el contenido de esta carpeta.
2. Ve a **Actions**. El workflow *Compilar APK* corre solo con cada push, o lo puedes lanzar a mano con *Run workflow*.
3. Cuando termine, baja el artefacto **REDSTONE-Cam-APK**, descomprímelo e instala la APK.

Al compilar, el workflow descarga el modelo de IA. Si esa descarga falla, la app funciona igual, pero sin IA, y el interruptor aparece como "modelo no incluido". Para incluirlo a mano, pon el archivo en `app/src/main/assets/esrgan.tflite`.

La APK va firmada con una llave fija (`app/redstone-debug.jks`), así que cada versión nueva se instala encima de la anterior.

## Consejos

- Lo ideal es de 10x a 50x. A 100x se ve más limpio que con la cámara de Samsung, pero no puede salir nítido: esa información no llega al sensor.
- Apoya el teléfono o afírmalo con las dos manos. A más zoom, más exige el estabilizador.
