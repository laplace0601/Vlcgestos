# Control de VLC por gestos de mano (MediaPipe + OpenCV)

Aplicación para controlar **VLC Media Player** usando gestos de mano, sin apuntar ni arrastrar:

- **Mano abierta (`Open_Palm`)**: continúa / reanuda el video.
- **Mano cerrada (`Closed_Fist`)**: detiene / pausa el video.

## Ejecutable listo para usar (Windows)

Puedes abrir directamente haciendo doble clic en:

- `dist/VLC_Gestos.exe`

Incluye el modelo `gesture_recognizer.task` empaquetado (no requiere Python ni comandos para usarse).

### Configuración integrada dentro de la aplicación

Dentro de la ventana de cámara verás el botón **`[C] Config VLC`** (también puedes pulsar la tecla `C`). Al abrirlo encontrarás:

- **Ajustes guardados en `config.json`** (junto al `.exe`): modo (`auto`, `http`, `mediakey`), host, puerto, contraseña de VLC Web, tiempo manteniendo el gesto, confianza y cámara.
- **Botón "Probar conexión VLC Web"** para comprobar al momento si VLC responde.
- **Guía paso a paso** dentro de la misma ventana para activar la interfaz Web HTTP en VLC.

### Atajos en la ventana

- `C`: abrir Configuración y Guía de VLC Web
- `M`: activar/desactivar vista espejo
- `Q` o `ESC` (o botón `X`): salir

---

## Ejecutar desde código fuente (Python 3.10 – 3.13)

```powershell
.\.venv\Scripts\python.exe vlc_control.py
```

Para recompilar el ejecutable si modificas el código:

```powershell
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean --onefile --windowed --name VLC_Gestos --add-data "models/gesture_recognizer.task;models" --collect-all mediapipe vlc_control.py
```
