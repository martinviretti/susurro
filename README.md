# Susurro

Copiloto de reuniones para Windows. Transcribe la reunión en tu PC, detecta cuándo te hacen una pregunta y prepara puntos de apoyo para responder, a partir de tus propios documentos y con Claude.

Lo armé para resolver un problema concreto: en reuniones técnicas largas (datos, cloud, IA) aparecen preguntas puntuales que piden un número, una herramienta o una decisión que está en algún documento. Susurro trae ese contexto a la pantalla en uno o dos segundos.

![Cómo funciona Susurro y qué tecnología usa cada parte](docs/arquitectura.png)

Versión interactiva del diagrama: [docs/arquitectura.html](docs/arquitectura.html) (abrila en el navegador).

## Lo técnico en una mirada

| Pieza | Cómo está resuelta |
|---|---|
| Captura de audio | Graba lo que suena en la PC por *loopback* (WASAPI, con `soundcard`), así funciona con Meet, Teams o Zoom sin integrarse a ninguno. |
| Filtro por programa | Lee el nivel de cada sesión de audio de Windows (`pycaw`) y descarta lo que no viene del programa elegido: una notificación o un video de fondo no se transcriben. |
| Voz a texto | Whisper small exportado a OpenVINO, corriendo **local en la NPU** (con respaldo en GPU o CPU). El audio nunca sale de la PC. |
| Turnos de habla | Del micrófono propio solo se mide el volumen, para saber cuándo hablás vos. Si respondés algo corto ("sí", "ok") y la otra persona sigue, une todo como una sola pregunta; si hablás un rato, entiende que contestaste. |
| Detección de preguntas | Heurística propia (signos, palabras interrogativas, giros como "qué opinás") que espera a que la persona termine de hablar. Claude confirma si era una pregunta real o retórica antes de mostrar algo. |
| Documentos (RAG) | Búsqueda BM25 en memoria sobre txt, md, csv, json, sql, py, pdf, docx, pptx y xlsx. Los documentos "fijos" se cargan enteros al inicio (hasta ~150 mil caracteres). |
| IA | Una sola sesión de Claude Code (`claude -p` en modo stream-json) queda abierta toda la reunión: no paga el arranque en cada pregunta y mantiene el hilo de lo que se habló. Haiku por defecto (la respuesta empieza en ~1-2 s), Sonnet opcional. |
| Interfaz | Ventana PySide6 siempre visible, redimensionable, con historial de respuestas y atajos globales. |

## Cómo se usa

1. Elegí el programa de la reunión (Chrome, Edge, Teams…).
2. Con **Auto** prendido, cuando detecta una pregunta espera a que termine y propone una respuesta breve: un párrafo para decir con tus palabras y una línea *"Si repreguntan:"* con los datos clave.
3. También podés escribir la pregunta a mano, o pedir que busque en la web antes de responder.
4. Atajos: **Ctrl+Alt+R** responde lo último que se dijo · **Ctrl+Alt+S** pausa o sigue · **Ctrl+Alt+H** muestra u oculta la ventana.

Los documentos se suman con **Docs** o arrastrándolos a la ventana. Con **Fijar**, Claude los tiene presentes toda la reunión, aunque pregunten con otras palabras.

## Uso responsable

- **Avisá a los participantes que estás transcribiendo**, como harías con cualquier grabación o asistente de notas.
- Respetá las políticas de tu organización y de tus clientes sobre qué información puede ir a un servicio de IA. A Claude van el texto de la pregunta, la transcripción reciente y los documentos que elijas; el audio no sale de la PC.
- La transcripción y las respuestas quedan solo en tu PC (`reuniones\`), fuera del repositorio.

## Instalar

```powershell
py -3.13 -m venv "$env:USERPROFILE\.venvs\susurro"
& "$env:USERPROFILE\.venvs\susurro\Scripts\python.exe" -m pip install -r requirements.txt
.\crear_acceso_directo.ps1
```

Requisitos: Windows 11, Python 3.13 y Claude Code instalado y logueado. El modelo de voz va en `modelos\whisper-small-fp16-ov\` (Whisper small exportado a OpenVINO, ~470 MB); OpenVINO arma su caché en `modelos\cache\` la primera vez.

## Archivos

| Archivo | Qué es |
|---|---|
| `susurro.py` | La app |
| `test_susurro.py` | Pruebas de detección de preguntas, búsqueda en documentos y armado del pedido. No graban audio ni llaman a Claude |
| `crear_icono.py` | Genera `susurro.ico` |
| `crear_acceso_directo.ps1` | Acceso directo en el Escritorio |
| `docs/` | Diagrama de arquitectura |
