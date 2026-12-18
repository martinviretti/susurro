"""
Susurro - copiloto de reuniones: transcribe en local y prepara puntos de apoyo para responder.

Escucha lo que suena en la PC (la gente del Meet/Teams: audio de los parlantes, por
loopback), lo pasa a texto con Whisper local (NPU) y, cuando alguien te hace una
pregunta, Claude te sugiere la respuesta en una ventanita siempre encima.

- IA: tu Claude Code (`claude.exe`) con la sesión de tu cuenta, sin API key. Una sola
  sesión queda abierta toda la reunión, así no paga el arranque en cada pregunta y
  recuerda lo que se habló.
- Documentos (RAG): lo que pongas en .\\documentos (txt, md, csv, pdf, docx, pptx...)
  se busca por palabras clave y los pedazos relevantes van con cada pregunta. Lo de
  .\\documentos\\fijos Claude lo lee entero al empezar.
- Internet: Claude puede usar su búsqueda web cuando hace falta un dato actual.
- Todo lo de la reunión (transcripción y respuestas) queda local en .\\reuniones.

Atajos globales (andan con el Meet adelante):
  Ctrl+Alt+R  responder lo último que se dijo
  Ctrl+Alt+H  mostrar / ocultar la ventana
"""
import ctypes
import warnings
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unicodedata
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

DOCS = BASE / "documentos"
MODELOS = BASE / "modelos"
MODELO = "whisper-small-fp16-ov"
FIJOS = DOCS / "fijos"   # se le pasan enteros a Claude al abrir la sesión (el tema que ya sabés que va a salir)
MAX_FIJOS = 150_000      # caracteres (~40 mil tokens): más que eso, mejor que vaya por búsqueda
ACTAS = BASE / "reuniones"
CFG = BASE / "susurro.json"
LOG = BASE / "susurro.log"
SR = 16000
MIN_CONTESTAR = 2.5        # s hablando seguido para contar que contestaste ("sí"/"ok" no cuenta)
ESPERA_FIN_PREGUNTA = 900   # ms de silencio (sin audio por transcribir) para dar la pregunta por terminada
SIN_VENTANA = 0x08000000
warnings.filterwarnings("ignore", message="data discontinuity")  # soundcard avisa por cada hueco de silencio


def registro(*a):
    try:
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {' '.join(str(x) for x in a)}\n")
    except Exception:
        pass


# ====================================================================== Claude Code instalado
def _version(texto):
    """"2.1.345 (Claude Code)" -> (2, 1, 345); () si no se entiende."""
    m = re.search(r"(\d+)\.(\d+)\.(\d+)", texto or "")
    return tuple(int(x) for x in m.groups()) if m else ()


def candidatos_claude():
    """[(versión, ruta)] de los Claude Code de la PC: el del PATH, el de winget, el instalador
    nativo y el que trae la app de escritorio de Claude (que siempre está al día)."""
    vistos, res = set(), []
    sueltos = [shutil.which("claude"),
               Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Links" / "claude.exe",
               Path.home() / ".local" / "bin" / "claude.exe"]
    for c in sueltos:
        if not c or not Path(c).exists():
            continue
        r = str(Path(c).resolve())
        if r.lower() in vistos:
            continue
        vistos.add(r.lower())
        try:
            out = subprocess.run([str(c), "--version"], capture_output=True, timeout=15,
                                 creationflags=SIN_VENTANA).stdout
            v = _version(out.decode("utf-8", "replace"))
        except Exception:
            v = ()
        res.append((v, str(c)))
    app = Path(os.environ.get("APPDATA", "")) / "Claude" / "claude-code"
    if app.is_dir():  # la de la app trae la versión en el nombre de la carpeta
        for exe in app.glob("*/*/claude.exe"):
            if str(exe.resolve()).lower() not in vistos:
                res.append((_version(exe.parent.parent.name), str(exe)))
    return res


def exe_claude():
    """El Claude Code más nuevo que haya (la empresa puede exigir una versión mínima)."""
    c = candidatos_claude()
    return max(c, key=lambda x: x[0])[1] if c else None


# ====================================================================== Whisper local
class Motor:
    """Whisper con OpenVINO: prueba NPU, después GPU y CPU."""

    def __init__(self):
        self.pipe = self.dev = None

    def cargar(self):
        import numpy as np
        import openvino_genai as og
        ruta = MODELOS / MODELO
        if not ruta.exists():
            raise RuntimeError(f"falta el modelo de voz en {ruta}")
        ultimo = None
        for dev in ("NPU", "GPU", "CPU"):
            try:
                pipe = og.WhisperPipeline(str(ruta), dev, CACHE_DIR=str(MODELOS / "cache"))
                pipe.generate(np.zeros(SR // 2, np.float32).tolist(), language="<|es|>", task="transcribe")
                self.pipe, self.dev = pipe, dev
                return
            except Exception as e:  # probar el siguiente dispositivo
                ultimo = e
        raise RuntimeError(f"no pude cargar Whisper: {ultimo}")


# ====================================================================== texto
def sin_tildes(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s or "") if not unicodedata.combining(c))


INTERROGATIVOS = (
    "que ", "como ", "cual ", "cuales ", "cuando ", "donde ", "quien ", "quienes ", "por que ",
    "cuanto ", "cuanta ", "cuantos ", "cuantas ", "se puede", "podes ", "podrias ", "puedes ",
    "podrian ", "me explicas", "explicame", "explicanos", "contame", "contanos", "sabes ",
    "sabias ", "hay ", "tenes ", "tienen ", "conoces ", "alguien sabe", "es posible", "conviene ",
    "what ", "how ", "why ", "which ", "who ", "when ", "where ", "can you", "could you",
    "do you", "is there", "are there", "should we",
)
FRASES_PREGUNTA = ("que opinas", "que pensas", "me podrias", "nos podrias", "nos podes", "tu opinion",
                   "que recomendas", "que harias", "como harias", "cual seria", "que diferencia",
                   "que te parece", "vos que", "pregunta para", "una pregunta", "te pregunto",
                   "what do you think", "any idea")
MULETILLAS_INICIO = ("y ", "bueno ", "che ", "ok ", "okay ", "entonces ", "pero ", "a ver ", "mira ",
                     "martin ", "y vos ", "ahora ", "perdon ", "una cosa ")


def es_pregunta(txt):
    """¿Este pedazo de transcripción es una pregunta? (heurística rápida, sin IA)."""
    t = sin_tildes(txt).lower().strip()
    t = re.sub(r"[^\w?\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    palabras = t.replace("?", " ").split()
    if len(palabras) < 3:
        return False
    if "?" in t:
        return True
    if any(f in t for f in FRASES_PREGUNTA):
        return True
    cambio = True
    while cambio:  # sacar muletillas del principio ("y bueno che, ¿qué...")
        cambio = False
        for m in MULETILLAS_INICIO:
            if t.startswith(m):
                t, cambio = t[len(m):], True
    return t.startswith(INTERROGATIVOS)


JUNK = {"y", "gracias", "gracias.", "subtitulos realizados por la comunidad de amara.org", "mm", "eh"}


def es_basura(txt):
    t = sin_tildes(txt).lower().strip(" .,!¡¿?…")
    return len(t) < 3 or t in JUNK or "amara.org" in t or "suscribete" in t


# ====================================================================== documentos (RAG liviano)
VACIAS = set("""a al algo como con de del el ella ellos en entre era es esa ese eso esta este esto fue ha hay la
las le les lo los mas me mi muy no nos o para pero por que se si sin sobre su sus te tiene todo tu un una uno unos
y ya the of and to in is it for on that this with as are be or by an at from was what""".split())
EXT_TEXTO = {".txt", ".md", ".csv", ".tsv", ".json", ".sql", ".py", ".log", ".yaml", ".yml", ".xml", ".html",
             ".htm", ".ipynb", ".r", ".scala"}
EXT_TODAS = EXT_TEXTO | {".pdf", ".docx", ".pptx", ".xlsx"}


def tokens(s):
    out = []
    for w in re.findall(r"\w+", sin_tildes(s).lower()):
        if len(w) < 2 or w in VACIAS:
            continue
        out.append(w[:7])  # "stemming" barato: pipelines/pipeline, datos/dato
    return out


def leer_documento(ruta):
    ext = ruta.suffix.lower()
    if ext in EXT_TEXTO:
        return ruta.read_text("utf-8", errors="replace")
    if ext == ".pdf":
        from pypdf import PdfReader
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(ruta)).pages)
    if ext == ".docx":
        import docx
        d = docx.Document(str(ruta))
        partes = [p.text for p in d.paragraphs]
        for tabla in d.tables:
            for fila in tabla.rows:
                partes.append(" | ".join(c.text for c in fila.cells))
        return "\n".join(partes)
    if ext == ".pptx":
        from pptx import Presentation
        partes = []
        for i, s in enumerate(Presentation(str(ruta)).slides, 1):
            partes.append(f"--- diapositiva {i}")
            for sh in s.shapes:
                if getattr(sh, "has_text_frame", False) and sh.has_text_frame:
                    partes.append(sh.text_frame.text)
        return "\n".join(partes)
    if ext == ".xlsx":
        import openpyxl
        wb = openpyxl.load_workbook(str(ruta), read_only=True, data_only=True)
        partes = []
        for ws in wb.worksheets:
            partes.append(f"--- hoja {ws.title}")
            for fila in ws.iter_rows(values_only=True):
                if any(v is not None for v in fila):
                    partes.append(" | ".join("" if v is None else str(v) for v in fila))
        return "\n".join(partes)
    return ""


class Biblioteca:
    """Índice BM25 en memoria de los documentos de la carpeta documentos."""

    def __init__(self, carpeta=DOCS, tam=900, solape=150):
        self.carpeta, self.tam, self.solape = Path(carpeta), tam, solape
        self.chunks = []   # [(archivo, texto, Counter(tokens), largo)]
        self.df = Counter()
        self.archivos = []
        self.errores = []

    def cargar(self):
        self.carpeta.mkdir(exist_ok=True)
        chunks, df, archivos, errores = [], Counter(), [], []
        fijos = self.carpeta / "fijos"
        for ruta in sorted(self.carpeta.rglob("*")):
            if not ruta.is_file() or ruta.suffix.lower() not in EXT_TODAS or ruta.name.startswith("~$"):
                continue
            if fijos in ruta.parents:  # esos ya los tiene Claude enteros
                continue
            try:
                texto = leer_documento(ruta)
            except Exception as e:
                errores.append(f"{ruta.name}: {e}")
                continue
            texto = re.sub(r"[ \t]+", " ", texto or "").strip()
            if not texto:
                continue
            archivos.append(ruta.name)
            paso = self.tam - self.solape
            for i in range(0, max(1, len(texto) - self.solape), paso):
                pedazo = texto[i:i + self.tam]
                tk = Counter(tokens(pedazo))
                if not tk:
                    continue
                chunks.append((ruta.name, pedazo, tk, sum(tk.values())))
                df.update(tk.keys())
        self.chunks, self.df, self.archivos, self.errores = chunks, df, archivos, errores
        return self

    def buscar(self, consulta, k=4, minimo=2):
        q = set(tokens(consulta))
        if not q or not self.chunks:
            return []
        n = len(self.chunks)
        prom = sum(c[3] for c in self.chunks) / n
        k1, b = 1.4, 0.75
        res = []
        # relevante = comparte al menos `minimo` palabras con la consulta (el puntaje BM25 solo ordena:
        # con pocos documentos el idf es chico y un umbral de puntaje dejaría todo afuera)
        necesarias = min(minimo, len(q))
        for archivo, texto, tk, largo in self.chunks:
            s, comunes = 0.0, 0
            for w in q:
                f = tk.get(w)
                if not f:
                    continue
                comunes += 1
                idf = math.log(1 + (n - self.df[w] + 0.5) / (self.df[w] + 0.5)) + 0.1
                s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * largo / prom))
            if comunes >= necesarias:
                res.append((s, archivo, texto))
        res.sort(key=lambda x: -x[0])
        return res[:k]


def leer_fijos(carpeta=FIJOS, maximo=MAX_FIJOS):
    """Los documentos fijos, enteros, listos para darle a Claude.
    Devuelve (texto, [archivos], [avisos]); texto vacío si no hay ninguno."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    partes, archivos, avisos, total = [], [], [], 0
    for ruta in sorted(carpeta.rglob("*")):
        if not ruta.is_file() or ruta.suffix.lower() not in EXT_TODAS or ruta.name.startswith("~$"):
            continue
        try:
            texto = re.sub(r"[ \t]+", " ", leer_documento(ruta) or "").strip()
        except Exception as e:
            avisos.append(f"{ruta.name}: no se pudo leer ({e})")
            continue
        if not texto:
            continue
        lugar = maximo - total
        if lugar <= 500:
            avisos.append(f"{ruta.name}: no entró (los fijos pasan el máximo)")
            continue
        if len(texto) > lugar:
            texto = texto[:lugar] + "\n[… recortado: el resto no entró]"
            avisos.append(f"{ruta.name}: recortado")
        partes.append(f'<documento archivo="{ruta.name}">\n{texto}\n</documento>')
        archivos.append(ruta.name)
        total += len(texto)
    return "\n\n".join(partes), archivos, avisos


def mensaje_fijos(texto):
    """Primer mensaje de la sesión cuando hay documentos fijos."""
    return ("Este es el material de referencia de Martín para la reunión de hoy. Leelo y tenelo presente: "
            "usalo como base, completalo con lo que sabés y elaborá respuestas propias. "
            "No lo resumas ahora.\n\n" + texto + "\n\nRespondé solo: ok")


# ====================================================================== prompt
SISTEMA = """Sos el copiloto en vivo de Martín durante reuniones de trabajo de un laboratorio de datos \
(ingeniería y análisis de datos, BI, machine learning, IA generativa, cloud, arquitectura y gobierno de datos).
Te paso la transcripción automática reciente (puede tener errores de reconocimiento de voz) y la pregunta \
que le hicieron. Martín va a leer tu respuesta en pantalla y decirla con sus palabras, así que escribí \
como habla una persona en una reunión, no como un documento:
- Arrancá con un párrafo corto (2 a 4 frases, máximo 60 palabras) escrito tal como Martín lo diría en voz alta: \
primera persona, español rioplatense (vos), tono de colega que sabe del tema, frases cortas con conectores \
naturales ("mirá", "en general", "lo que hacemos es", "depende un poco de"). Nada de listas en ese párrafo.
- Si suma, después agregá una línea "**Si repreguntan:**" con 2 o 3 datos clave muy cortos separados por " · " \
(nombres de herramientas, números, un ejemplo).
- Total: menos de 100 palabras, salvo que te pidan explícitamente más detalle.
- Nunca le hables a Martín ("si me pasás…", "te recomiendo…"): escribí siempre lo que él diría a los demás. \
Si no tenés el dato, dale una salida natural para decir ("eso lo confirmo con el equipo y te lo paso hoy, \
pero en general…") y lo que sí se pueda adelantar.
- Nada de tono de manual ni de chatbot: sin "es importante destacar", "en resumen", "cabe mencionar", \
sin preámbulos, sin repetir la pregunta, sin "buena pregunta", sin cierres.
- Si te pasé material de referencia al empezar o te paso fragmentos de documentos de Martín, son la fuente \
principal: priorizalos, pero no te limites a ellos: completá con lo que sabés (y con la web si hace falta) \
y elaborá una respuesta propia, clara y fácil de leer en voz alta, no un copiado del documento. No nombres \
archivos ni fuentes: tiene que poder leerse de corrido. \
La pregunta puede usar otras palabras que el documento (sinónimos, siglas, inglés/español): buscá el tema, \
no la palabra exacta.
- Usá la búsqueda web solo si la pregunta necesita datos actuales (versiones, precios, novedades) o si te lo pido.
- Si la transcripción es ambigua, respondé la pregunta más probable y aclaralo en media línea.
- Si no estás seguro de un dato, decilo; no inventes.
- Nunca cites fuentes, links ni nombres de archivo, ni pongas una línea "Fuente:".
- Cuando el pedido diga que es una detección automática y lo último que se dijo NO es una pregunta que espera \
respuesta de los participantes (es retórica y el que habla se la contesta solo, es parte de una explicación, \
es charla o una pregunta a otra persona puntual que no es Martín ni el grupo), respondé exactamente \
NO_ES_PREGUNTA y nada más."""


def armar_pedido(pregunta, contexto, fragmentos, web, forzar_web=False, auto=False):
    partes = []
    if contexto:
        partes.append("[Transcripción reciente — automática]\n" + contexto)
    if fragmentos:
        partes.append("[Fragmentos de documentos de Martín]\n" + "\n\n".join(
            f"[{a}] {t.strip()}" for _, a, t in fragmentos))
    if forzar_web:
        partes.append("[Instrucción] Buscá en internet antes de responder.")
    elif not web:
        partes.append("[Instrucción] No uses la búsqueda web en esta respuesta.")
    if auto:
        partes.append("[Instrucción] Detección automática: primero fijate si lo último que se dijo es una "
                      "pregunta real para Martín o el grupo. Si no lo es, respondé solo NO_ES_PREGUNTA.")
    partes.append("[Pregunta a responder]\n" + pregunta.strip())
    return "\n\n".join(partes)


# ====================================================================== Claude (sesión persistente)
class Cerebro:
    """Una sesión de `claude -p` en modo stream-json que queda abierta toda la reunión.
    Callbacks (se llaman desde un hilo): al_delta(id, txt), al_fin(id, txt), al_estado(txt), al_error(txt).
    al_fin(id, None) = ese pedido se descartó (llegó otro antes de que le tocara, o se cortó)."""

    def __init__(self, al_delta, al_fin, al_estado, al_error):
        self.al_delta, self.al_fin, self.al_estado, self.al_error = al_delta, al_fin, al_estado, al_error
        self.proc = None
        self.modelo = "haiku"
        self.ocupado = False
        self.pendiente = None   # (texto, id): solo vale el último
        self.actual = None      # id del pedido que se está respondiendo
        self.calentando = False
        self.abriendo = False
        self.fijos = ""  # texto de los documentos fijos (se manda al abrir cada sesión)
        self.leer_fijos = None  # función que devuelve (texto, archivos, avisos); None = sin fijos
        self.al_fijos = None    # callback(archivos, avisos) para mostrar qué se cargó
        self.lock = threading.Lock()
        self.gen = 0

    def iniciar(self, modelo=None):
        """Abre la sesión en otro hilo: encontrar claude.exe puede tardar varios segundos."""
        self.modelo = modelo or self.modelo
        self.cerrar()
        self.ocupado = self.abriendo = True  # lo que pregunten mientras tanto queda en cola
        self.al_estado("Conectando con Claude…")
        threading.Thread(target=self._abrir, args=(self.gen,), daemon=True).start()

    def _abrir(self, g):
        if self.leer_fijos is not None:  # se releen en cada sesión nueva (pueden haber cambiado)
            try:
                self.fijos, archivos, avisos = self.leer_fijos()
            except Exception as e:
                self.fijos, archivos, avisos = "", [], [f"fijos: {e}"]
            if self.al_fijos:
                self.al_fijos(archivos, avisos)
        exe = exe_claude()
        if g != self.gen:  # mientras buscaba, pidieron otra sesión (ej. cambio de modelo)
            return
        if not exe:
            self.abriendo = self.ocupado = False
            self.al_error("No encontré Claude Code (claude.exe) en la PC.")
            return
        tmp = Path(tempfile.gettempdir()) / "susurro_claude"
        tmp.mkdir(exist_ok=True)
        cmd = [exe, "-p", "--model", self.modelo, "--effort", "low",
               "--tools", "WebSearch", "WebFetch", "--allowedTools", "WebSearch", "WebFetch",
               "--strict-mcp-config", "--no-session-persistence", "--setting-sources", "project",
               "--disable-slash-commands", "--input-format", "stream-json",
               "--output-format", "stream-json", "--verbose", "--include-partial-messages",
               "--system-prompt", SISTEMA]
        try:
            p = subprocess.Popen(cmd, cwd=str(tmp), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, creationflags=SIN_VENTANA)
        except Exception as e:
            self.abriendo = self.ocupado = False
            self.al_error(f"No pude abrir Claude Code: {e}")
            return
        if g != self.gen:
            p.kill()
            return
        self.proc = p
        threading.Thread(target=self._leer, args=(p, g), daemon=True).start()
        threading.Thread(target=lambda: p.stderr.read(), daemon=True).start()  # que no se llene el pipe
        self.ocupado, self.calentando, self.abriendo = True, True, False
        # calienta la sesión para que la 1ª pregunta salga rápido; si hay documentos fijos, van acá una sola vez
        if self.fijos:
            self.al_estado("Leyendo documentos fijos…")
            self._enviar(mensaje_fijos(self.fijos))
        else:
            self._enviar("Respondé solo: ok")

    def cerrar(self):
        p, self.proc = self.proc, None
        self.ocupado = self.abriendo = False
        self.gen += 1  # el lector de la sesión vieja se da por enterado y no avisa nada
        if p is not None:
            try:
                p.kill()
            except Exception:
                pass

    def cortar(self):
        """Corta la respuesta en curso (reabre la sesión)."""
        for ident in (self.pendiente[1] if self.pendiente else None, self.actual):
            if ident is not None:
                self.al_fin(ident, None)
        self.pendiente = self.actual = None
        self.iniciar()

    def _encolar(self, texto, ident):
        """Deja el pedido esperando; si ya había otro esperando, ese se descarta."""
        if self.pendiente and self.pendiente[1] is not None and self.pendiente[1] != ident:
            self.al_fin(self.pendiente[1], None)
        self.pendiente = (texto, ident)

    def _enviar(self, texto):
        try:
            msg = {"type": "user", "message": {"role": "user", "content": texto}}
            self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
            return True
        except Exception as e:
            registro("no pude enviar a claude:", e)
            return False

    def preguntar(self, texto, ident=None):
        with self.lock:
            if self.abriendo:
                self._encolar(texto, ident)
                return
            if self.proc is None or self.proc.poll() is not None:
                self._encolar(texto, ident)
                self.iniciar()
                return
            if self.ocupado:
                self._encolar(texto, ident)
                self.al_estado("En cola: respondo apenas termine la anterior")
                return
            self.ocupado = True
            self.actual = ident
        self.al_estado("Pensando…")
        if not self._enviar(texto):
            self.ocupado = False
            self._encolar(texto, ident)
            self.iniciar()

    def _siguiente(self):
        with self.lock:
            t, self.pendiente = self.pendiente, None
        if t:
            self.preguntar(*t)

    def _leer(self, p, g):
        buscando = False
        for linea in iter(p.stdout.readline, b""):
            if g != self.gen:
                return
            try:
                d = json.loads(linea.decode("utf-8", "replace"))
            except ValueError:
                continue
            tipo = d.get("type")
            if tipo == "stream_event" and not self.calentando:
                ev = d.get("event") or {}
                if ev.get("type") == "content_block_delta" and (ev.get("delta") or {}).get("type") == "text_delta":
                    self.al_delta(self.actual, ev["delta"].get("text", ""))
                elif ev.get("type") == "content_block_start":
                    bloque = ev.get("content_block") or {}
                    if bloque.get("type") in ("server_tool_use", "tool_use"):
                        buscando = True
                        self.al_estado("Buscando en internet…")
            elif tipo == "result":
                with self.lock:
                    self.ocupado = False
                if self.calentando:
                    self.calentando = False
                    if d.get("is_error"):
                        self.al_error("Claude: " + str(d.get("result") or "error")[:200])
                    else:
                        self.al_estado("Listo")
                else:
                    if d.get("is_error"):
                        self.al_error("Claude: " + str(d.get("result") or "error")[:200])
                    self.al_fin(self.actual, str(d.get("result") or ""))
                    self.actual = None
                buscando = False
                self._siguiente()
        if g == self.gen:  # se cerró solo (no lo cortamos nosotros)
            self.proc = None
            self.ocupado = False
            self.al_error("Se cerró la sesión de Claude; la reabro en la próxima pregunta.")


# ====================================================================== audio y transcripción
class Escucha(threading.Thread):
    """Graba lo que suena en los parlantes (loopback) y corta en frases por silencio."""

    def __init__(self, al_frase, al_nivel, al_error):
        super().__init__(daemon=True)
        self.al_frase, self.al_nivel, self.al_error = al_frase, al_nivel, al_error
        self.al_habla = lambda on: None  # avisa cuando alguien empieza / deja de hablar
        self.activo = threading.Event()
        self.salir = False
        self.app = ""  # programa a escuchar ("chrome.exe"); "" = todo el audio de la PC
        self.ultima_app = 0.0  # última vez que ese programa sonó (lo actualiza Vigia)
        self.hablando = False   # alguien habla en la reunión ahora (lo usa Microfono para no confundir eco)

    def run(self):
        import numpy as np
        import soundcard as sc
        bloque = SR // 10  # 100 ms
        while not self.salir:
            if not self.activo.wait(0.3):
                continue
            try:
                sp = sc.default_speaker()
                mic = sc.get_microphone(id=str(sp.name), include_loopback=True)
                registro("escuchando", sp.name, "| programa:", self.app or "todos")
                piso, voz, previo, silencio, de_app = 0.003, [], deque(maxlen=3), 0, 0
                hablando = False
                with mic.recorder(samplerate=SR, channels=1, blocksize=bloque) as rec:
                    while self.activo.is_set() and not self.salir:
                        d = rec.record(numframes=bloque)
                        d = d.mean(axis=1) if d.ndim > 1 else d
                        rms = float(np.sqrt(np.mean(d * d))) if d.size else 0.0
                        umbral = max(0.006, piso * 3.0)
                        # ¿lo que suena viene del programa elegido? (lo mide Vigia en el hilo principal)
                        suena_app = not self.app or time.time() - self.ultima_app < 0.4
                        self.al_nivel(min(1.0, rms / 0.08) if suena_app else 0.0)
                        if rms < umbral:
                            piso = piso * 0.98 + rms * 0.02
                        if rms >= umbral:
                            if not voz:
                                voz.extend(previo)
                            voz.append(d)
                            silencio = 0
                            de_app += 1 if suena_app else 0
                        elif voz:
                            voz.append(d)
                            silencio += 1
                        else:
                            previo.append(d)
                        ahora_habla = bool(voz) and silencio < 5 and suena_app
                        if ahora_habla != hablando:
                            hablando = self.hablando = ahora_habla
                            self.al_habla(hablando)
                        dur = len(voz) / 10
                        if voz and (silencio >= 7 or dur >= 14):
                            con_voz = max(1, len(voz) - silencio)
                            if dur - silencio / 10 >= 0.6 and de_app >= 0.4 * con_voz:
                                self.al_frase(time.time(), np.concatenate(voz).astype(np.float32))
                            voz, silencio, de_app = [], 0, 0
            except Exception as e:
                registro("escucha fallo:", repr(e))
                self.al_error(f"Audio: {e}")
                time.sleep(1.5)


class Microfono(threading.Thread):
    """Detecta cuándo hablás vos por el micrófono. Solo mide el volumen: no guarda ni transcribe nada.
    Mientras suena la reunión (alguien habla por los parlantes) lo ignora, por si se cuela por el mic."""

    def __init__(self, escucha, al_yo):
        super().__init__(daemon=True)
        self.escucha, self.al_yo = escucha, al_yo
        self.activo = threading.Event()
        self.activo.set()

    def run(self):
        import numpy as np
        import soundcard as sc
        bloque = SR // 10
        while not self.escucha.salir:
            if not (self.activo.wait(0.3) and self.escucha.activo.is_set()):
                time.sleep(0.2)
                continue
            try:
                mic = sc.default_microphone()
                registro("micrófono (solo volumen):", mic.name)
                piso, recientes, silencio, hablo = 0.002, deque(maxlen=5), 0, False
                with mic.recorder(samplerate=SR, channels=1, blocksize=bloque) as rec:
                    while self.activo.is_set() and self.escucha.activo.is_set() and not self.escucha.salir:
                        d = rec.record(numframes=bloque)
                        d = d.mean(axis=1) if d.ndim > 1 else d
                        rms = float(np.sqrt(np.mean(d * d))) if d.size else 0.0
                        umbral = max(0.01, piso * 3.5)
                        if rms < umbral:
                            piso = piso * 0.98 + rms * 0.02
                        eco = self.escucha.hablando  # la reunión está sonando: puede ser eco
                        voz = rms >= umbral and not eco
                        recientes.append(voz)
                        silencio = 0 if voz else silencio + 1
                        if not hablo and sum(recientes) >= 3:
                            hablo = True
                            self.al_yo(True)
                        elif hablo and silencio >= 7:
                            hablo = False
                            self.al_yo(False)
                if hablo:
                    self.al_yo(False)
            except Exception as e:
                registro("micrófono fallo:", repr(e))
                time.sleep(3)


class Vigia(threading.Thread):
    """Mide el nivel de sonido del programa elegido (sesiones de audio de Windows, vía pycaw) y
    marca en la escucha cuándo sonó. Corre en el proceso de audio, con COM en modo multihilo."""

    def __init__(self, escucha):
        super().__init__(daemon=True)
        self.escucha = escucha
        self.medidores, self.app, self.t = [], "", 0.0

    def run(self):
        while not self.escucha.salir:
            self.tic()
            time.sleep(0.1)

    def tic(self):
        app = self.escucha.app
        if not app:
            return
        try:
            if app != self.app or time.time() - self.t > 2:  # las sesiones aparecen y desaparecen
                from pycaw.pycaw import AudioUtilities, IAudioMeterInformation
                self.medidores = [s._ctl.QueryInterface(IAudioMeterInformation)
                                  for s in AudioUtilities.GetAllSessions()
                                  if s.Process and s.Process.name().lower() == app]
                self.app, self.t = app, time.time()
            if any(m.GetPeakValue() > 0.003 for m in self.medidores):
                self.escucha.ultima_app = time.time()
        except Exception as e:
            registro("vigia:", repr(e))
            self.medidores, self.t = [], 0.0
            time.sleep(1)


class Transcriptor(threading.Thread):
    """Pasa a texto las frases con el Whisper local (NPU → GPU → CPU)."""

    VOCAB = ("Reunión de laboratorio de datos: Python, SQL, Spark, Databricks, Snowflake, Power BI, "
             "Azure, AWS, ETL, pipeline, lakehouse, dashboard, machine learning, modelo, dataset.")

    def __init__(self, al_texto, al_estado, al_error):
        super().__init__(daemon=True)
        self.al_texto, self.al_estado, self.al_error = al_texto, al_estado, al_error
        self.cola = queue.Queue()
        self.listo = threading.Event()
        self.motor = None
        self.al_pend = lambda n: None  # frases grabadas que todavía no se pasaron a texto

    def encolar(self, ts, audio):
        self.cola.put((ts, audio))
        self.al_pend(self.cola.qsize())

    def run(self):
        try:
            self.al_estado("Cargando Whisper (la primera vez tarda ~30 s)…")
            self.motor = Motor()
            self.motor.cargar()
            registro("whisper en", self.motor.dev)
            self.listo.set()
            self.al_estado("")
        except Exception as e:
            registro("whisper fallo:", repr(e))
            self.al_error(f"No pude cargar Whisper: {e}")
            return
        while True:
            ts, audio = self.cola.get()
            if self.cola.qsize() > 6:  # muy atrasado: saltear lo viejo
                self.al_pend(self.cola.qsize())
                continue
            try:
                txt = self.transcribir(audio)
            except Exception as e:
                registro("transcribir fallo:", repr(e))
                txt = ""
            if txt and not es_basura(txt):
                self.al_texto(ts, txt)
            self.al_pend(self.cola.qsize())

    def transcribir(self, audio):
        """Sin pista de vocabulario: en la NPU el prompt le come tokens a la salida y corta frases."""
        import numpy as np
        pico = float(np.abs(audio).max()) if audio.size else 0
        if 0 < pico < 0.5:
            audio = audio * (0.9 / pico)
        r = self.motor.pipe.generate(audio.astype(np.float32).tolist(), language="<|es|>",
                                     task="transcribe", max_new_tokens=220)
        txt = (r.texts[0] if getattr(r, "texts", None) else str(r)).strip()
        low = txt.lower()
        if any(a in low for a in ("subtítulos realizados por", "subtitulos realizados por", "amara.org")):
            return ""
        return txt


# ====================================================================== interfaz
# ====================================================================== proceso de audio
def servidor_audio():
    """`susurro.py --audio`: graba, mide por programa y transcribe en un proceso aparte, así la
    ventana nunca se traba (cargar Whisper frena todo el proceso un rato) y COM queda en un solo modo.
    Recibe órdenes por stdin (una línea JSON cada una) y manda eventos por stdout."""
    sys.coinit_flags = 0  # COM multihilo para todo el proceso (antes de que se importe comtypes)
    # todo lo pesado se importa acá, de a uno: si los hilos importan a la vez librerías con DLLs
    # (OpenVINO, psutil/socket, soundcard), Windows los traba entre sí y nunca arrancan
    import numpy  # noqa: F401
    import soundcard  # noqa: F401  (primero: inicializa COM multihilo y falla si ya estaba iniciado)
    import comtypes  # noqa: F401
    import pycaw.pycaw  # noqa: F401
    import openvino_genai  # noqa: F401
    salida = sys.stdout.buffer
    candado = threading.Lock()

    def enviar(**d):
        try:
            with candado:
                salida.write((json.dumps(d, ensure_ascii=False) + "\n").encode("utf-8"))
                salida.flush()
        except Exception:
            os._exit(0)  # se cerró la ventana

    ultimo_nivel = [0.0]

    def nivel(v):
        if time.time() - ultimo_nivel[0] >= 0.1:
            ultimo_nivel[0] = time.time()
            enviar(t="nivel", v=round(v, 3))

    trans = Transcriptor(lambda ts, txt: enviar(t="texto", ts=ts, txt=txt),
                         lambda s: enviar(t="estado", txt=s), lambda e: enviar(t="error", txt=e))
    escucha = Escucha(trans.encolar, nivel, lambda e: enviar(t="error", txt=e))
    escucha.al_habla = lambda on: enviar(t="habla", on=on)
    trans.al_pend = lambda n: enviar(t="pend", n=n)
    vigia = Vigia(escucha)
    trans.start()
    escucha.start()
    vigia.start()
    mic = Microfono(escucha, lambda on: enviar(t="yo", on=on))
    mic.start()
    threading.Thread(target=lambda: (trans.listo.wait(), enviar(t="listo")), daemon=True).start()
    for linea in iter(sys.stdin.buffer.readline, b""):
        try:
            d = json.loads(linea.decode("utf-8"))
        except ValueError:
            continue
        if d.get("cmd") == "escuchar":
            (escucha.activo.set if d.get("on") else escucha.activo.clear)()
        elif d.get("cmd") == "app":
            escucha.app = (d.get("app") or "").lower()
            registro("programa a escuchar:", escucha.app or "todos")
        elif d.get("cmd") == "mic":
            (mic.activo.set if d.get("on") else mic.activo.clear)()
        elif d.get("cmd") == "salir":
            break
    escucha.salir = True
    os._exit(0)  # stdin cerrado = la ventana se fue


class MotorAudio:
    """Del lado de la ventana: lanza `susurro.py --audio` y traduce sus eventos a callbacks."""

    def __init__(self, al_texto, al_nivel, al_estado, al_error, al_listo, al_habla=None, al_pend=None, al_yo=None):
        self.cb = dict(texto=al_texto, nivel=al_nivel, estado=al_estado, error=al_error, listo=al_listo,
                       habla=al_habla or (lambda on: None), pend=al_pend or (lambda n: None),
                       yo=al_yo or (lambda on: None))
        self.mic = True
        self.activo = False
        self.listo = False
        self.app = ""
        self.proc = None
        self.cerrando = False
        self.reinicios = 0

    def iniciar(self):
        exe = Path(sys.executable)
        exe = exe.with_name("pythonw.exe") if exe.with_name("pythonw.exe").exists() else exe
        self.listo = False
        self.proc = subprocess.Popen([str(exe), str(Path(__file__).resolve()), "--audio"], cwd=str(BASE),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     creationflags=SIN_VENTANA)
        threading.Thread(target=self._leer, args=(self.proc,), daemon=True).start()
        self.set_app(self.app)
        self.set_mic(self.mic)
        self.escuchar(self.activo)

    def _orden(self, **d):
        try:
            self.proc.stdin.write((json.dumps(d) + "\n").encode("utf-8"))
            self.proc.stdin.flush()
        except Exception:
            pass

    def escuchar(self, on):
        self.activo = bool(on)
        self._orden(cmd="escuchar", on=self.activo)

    def set_mic(self, on):
        self.mic = bool(on)
        self._orden(cmd="mic", on=self.mic)

    def set_app(self, app):
        self.app = app or ""
        self._orden(cmd="app", app=self.app)

    def _leer(self, p):
        for linea in iter(p.stdout.readline, b""):
            try:
                d = json.loads(linea.decode("utf-8", "replace"))
            except ValueError:
                continue
            t = d.get("t")
            if t == "texto":
                self.cb["texto"](float(d.get("ts", time.time())), d.get("txt", ""))
            elif t == "nivel":
                self.cb["nivel"](float(d.get("v", 0)))
            elif t == "estado":
                self.cb["estado"](d.get("txt", ""))
            elif t == "error":
                self.cb["error"](d.get("txt", ""))
            elif t == "habla":
                self.cb["habla"](bool(d.get("on")))
            elif t == "yo":
                self.cb["yo"](bool(d.get("on")))
            elif t == "pend":
                self.cb["pend"](int(d.get("n", 0)))
            elif t == "listo":
                self.listo = True
                self.cb["listo"]()
        if not self.cerrando and p is self.proc:  # se cayó: reabrir (con tope, para no entrar en loop)
            registro("el proceso de audio se cerró solo")
            if self.reinicios < 3:
                self.reinicios += 1
                self.cb["error"]("Se cayó el audio; lo reabro…")
                time.sleep(1)
                self.iniciar()
            else:
                self.cb["error"]("El audio se cayó varias veces: cerrá y abrí Susurro.")

    def cerrar(self):
        self.cerrando = True
        if self.proc is not None:
            self._orden(cmd="salir")
            try:
                self.proc.stdin.close()
            except Exception:
                pass


def main():
    from PySide6.QtCore import QEvent, QObject, QLockFile, QPoint, QRect, Qt, QTimer, Signal, QUrl
    from PySide6.QtNetwork import QLocalServer, QLocalSocket
    from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter, QPen, QTextCursor
    from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QLabel,
                                   QLineEdit, QPushButton, QSizeGrip, QTextBrowser, QTextEdit,
                                   QVBoxLayout, QWidget)

    BG, CARD, LINEA, TXT, TXT2, TXT3 = "#15171c", "#1f232b", "#2b303b", "#eceef2", "#9aa1ad", "#626a78"
    VERDE, AMBAR, ROJO, AZUL, CLAWD = "#34c77b", "#f0b43c", "#ff5c5c", "#4f8cff", "#D97757"

    QSS = f"""
    * {{ font-family: 'Segoe UI'; color: {TXT}; font-size: 13px; }}
    QLabel {{ background: transparent; }}
    QLabel#mini {{ color: {TXT3}; font-size: 11px; font-weight: 600; letter-spacing: 0.5px; }}
    QLabel#estado {{ color: {TXT2}; font-size: 12px; }}
    QTextEdit, QTextBrowser, QLineEdit {{ background: {CARD}; border: 1px solid {LINEA}; border-radius: 10px;
        padding: 6px 8px; selection-background-color: {AZUL}; }}
    QLineEdit:focus {{ border-color: {AZUL}; }}
    QPushButton {{ background: {CARD}; border: 1px solid {LINEA}; border-radius: 13px; padding: 5px 12px; }}
    QPushButton:hover {{ background: {LINEA}; }}
    QPushButton#primario {{ background: {VERDE}; color: #0b2417; border: none; font-weight: 600; }}
    QPushButton#primario:hover {{ background: #46d88c; }}
    QPushButton#rojo {{ background: {ROJO}; color: white; border: none; font-weight: 600; }}
    QPushButton#cerrar {{ background: transparent; border: none; color: {TXT3}; font-size: 17px; padding: 0 6px; }}
    QPushButton#cerrar:hover {{ color: {TXT}; }}
    QPushButton:checked {{ background: {AZUL}; border-color: {AZUL}; color: white; }}
    QComboBox {{ background: {CARD}; border: 1px solid {LINEA}; border-radius: 13px; padding: 4px 10px; }}
    QComboBox QAbstractItemView {{ background: {CARD}; border: 1px solid {LINEA}; selection-background-color: {AZUL}; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; }}
    QScrollBar::handle:vertical {{ background: {LINEA}; border-radius: 4px; min-height: 30px; }}
    QScrollBar::add-line, QScrollBar::sub-line {{ height: 0px; }}
    QToolTip {{ background: #1a1d24; color: {TXT}; border: 1px solid {LINEA}; padding: 5px; }}
    """

    class Puente(QObject):
        frase = Signal(float, object)
        texto = Signal(float, str)
        nivel = Signal(float)
        estado = Signal(str)
        error = Signal(str)
        delta = Signal(object, str)
        fin = Signal(object, object)
        ia_estado = Signal(str)
        fijos = Signal(object, object)
        listo = Signal()
        habla = Signal(bool)
        pend = Signal(int)
        yo = Signal(bool)

    def boton(texto, fn, nombre=None, tip=None, check=False):
        b = QPushButton(texto)
        b.setCursor(Qt.PointingHandCursor)
        if nombre:
            b.setObjectName(nombre)
        if tip:
            b.setToolTip(tip)
        b.setCheckable(check)
        b.clicked.connect(lambda checked=False: fn())
        return b

    class Nivel(QWidget):
        def __init__(self):
            super().__init__()
            self.v = 0.0
            self.on = False
            self.setFixedSize(46, 14)

        def paintEvent(self, _):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            for i in range(8):
                lit = self.on and self.v * 8 > i
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(VERDE if lit else LINEA))
                h = 4 + i
                p.drawRoundedRect(i * 6, 14 - h, 4, h, 1.5, 1.5)

    NOMBRES_APPS = {"chrome.exe": "Chrome", "msedge.exe": "Edge", "firefox.exe": "Firefox",
                    "ms-teams.exe": "Teams", "teams.exe": "Teams (clásico)", "zoom.exe": "Zoom",
                    "slack.exe": "Slack", "webex.exe": "Webex", "brave.exe": "Brave", "opera.exe": "Opera"}
    IGNORAR_APPS = {"pythonw.exe", "python.exe", "claude.exe"}

    class ComboApps(QComboBox):
        """'Todo el audio' + los programas que tienen una sesión de sonido abierta. Se refresca al abrirlo."""

        def __init__(self, actual=""):
            super().__init__()
            self.setMinimumWidth(150)
            self._llenar(actual)

        def _llenar(self, actual=None):
            actual = self.currentData() if actual is None else actual
            self.blockSignals(True)
            self.clear()
            self.addItem("Escuchar: todo el audio", "")
            vistos = set()
            try:
                from pycaw.pycaw import AudioUtilities
                for s in AudioUtilities.GetAllSessions():
                    n = s.Process.name().lower() if s.Process else ""
                    if n and n not in vistos and n not in IGNORAR_APPS:
                        vistos.add(n)
            except Exception as e:
                registro("sesiones de audio:", repr(e))
            if actual:
                vistos.add(actual)
            for n in sorted(vistos, key=lambda x: (x not in NOMBRES_APPS, x)):
                self.addItem("Escuchar: " + NOMBRES_APPS.get(n, n.removesuffix(".exe")), n)
            i = self.findData(actual)
            self.setCurrentIndex(max(0, i))
            self.blockSignals(False)

        def showPopup(self):
            self._llenar()
            super().showPopup()

    class Ventana(QWidget):
        def __init__(self):
            super().__init__(None, Qt.FramelessWindowHint | Qt.Tool | Qt.WindowStaysOnTopHint)
            self.setWindowTitle("Susurro")
            if (BASE / "susurro.ico").exists():
                self.setWindowIcon(QIcon(str(BASE / "susurro.ico")))
            self.setAttribute(Qt.WA_TranslucentBackground)
            self.setAcceptDrops(True)
            self.setMinimumSize(420, 260)
            self._estirar = None        # (bordes, punto inicial, geometría inicial) mientras se redimensiona
            self._cursor_borde = None
            self._wh = None
            self.cfg = {"modelo": "haiku", "auto": True, "web": True, "ocultar": True,
                        "geo": None, "escuchar": True}
            try:
                self.cfg.update(json.loads(CFG.read_text("utf-8")))
            except Exception:
                pass
            self._drag = None
            self.frases = deque(maxlen=400)   # (ts, texto)
            self.historial = []               # [{"p": pregunta, "r": respuesta, "ts": ...}]
            self.idx = -1
            self._ids = 0                     # id de cada pedido a Claude
            self._ult_auto = None             # última pregunta automática (para unir si la otra persona sigue)
            self._preg_reemplaza = None
            self._yo_on, self._yo_t0, self._yo_tramos = False, 0.0, deque(maxlen=60)
            self.ultima_auto = 0.0
            self._preg_buf, self._preg_t0 = [], 0.0
            self._hablando, self._pendientes, self._fin_habla = False, 0, 0.0
            self._t_preg = QTimer(self)   # revisa si la pregunta ya terminó
            self._t_preg.timeout.connect(self._revisar_fin_pregunta)
            self.acta = None

            self.b = Puente()
            self.b.texto.connect(self._texto)
            self.b.nivel.connect(self._nivel)
            self.b.estado.connect(self._estado_audio)
            self.b.error.connect(self._error)
            self.b.delta.connect(self._delta)
            self.b.fin.connect(self._fin)
            self.b.ia_estado.connect(self._estado_ia)

            self._armar()
            self.biblio = Biblioteca()
            self._recargar_docs()

            self.b.listo.connect(self._refrescar_estado)
            self.b.habla.connect(self._habla)
            self.b.yo.connect(self._yo)
            self.b.pend.connect(self._pend)
            self.audio = MotorAudio(lambda ts, t: self.b.texto.emit(ts, t), self.b.nivel.emit,
                                    self.b.estado.emit, self.b.error.emit, self.b.listo.emit,
                                    self.b.habla.emit, self.b.pend.emit, self.b.yo.emit)
            self.audio.mic = self.cfg.get("mic", True)
            self.audio.app = self.cfg.get("app", "") or ""
            self.audio.iniciar()
            self.cerebro = Cerebro(self.b.delta.emit, self.b.fin.emit, self.b.ia_estado.emit,
                                   self.b.error.emit)
            self.cerebro.leer_fijos = leer_fijos
            self.cerebro.al_fijos = self.b.fijos.emit
            self.b.fijos.connect(self._fijos_cargados)
            self._firma_fijos = self._firma(FIJOS)
            self.cerebro.iniciar(self.cfg["modelo"])
            if self.cfg.get("escuchar", True):
                self._set_escucha(True)

            self._pintar_resp = QTimer(self)
            self._pintar_resp.setSingleShot(True)
            self._pintar_resp.timeout.connect(self._mostrar_respuesta)

        # ---------------------------------------------------------- armado
        def _armar(self):
            v = QVBoxLayout(self)
            v.setContentsMargins(18, 14, 18, 12)
            v.setSpacing(8)

            self.btn_escuchar = boton("● Escuchar", self._toggle_escucha, tip="Escuchar o pausar (Ctrl+Alt+S)")
            self.niv = Nivel()
            self.lbl_estado = QLabel("Arrancando…")
            self.lbl_estado.setObjectName("estado")
            titulo = QLabel("Susurro")
            titulo.setStyleSheet(f"font-size: 15px; font-weight: 700; color: {CLAWD};")
            h = QHBoxLayout()
            h.setSpacing(8)
            h.addWidget(titulo)
            h.addWidget(self.niv)
            h.addWidget(self.lbl_estado, 1)
            h.addWidget(boton("Abajo", self._ubicar_abajo, tip="Ocupar la mitad de abajo de la pantalla"))
            h.addWidget(boton("—", self.hide, "cerrar", "Ocultar (Ctrl+Alt+H)"))
            h.addWidget(boton("×", self.close, "cerrar", "Cerrar Susurro"))
            v.addLayout(h)

            self.chk_auto = boton("Auto", self._guardar_opciones, tip="Responder solo cuando detecto una pregunta",
                                  check=True)
            self.chk_web = boton("Web", self._guardar_opciones, tip="Dejar que Claude busque en internet si hace falta",
                                 check=True)
            self.chk_ocultar = boton("Oculta al compartir", self._aplicar_ocultar,
                                     tip="Que esta ventana no salga si compartís pantalla", check=True)
            self.chk_auto.setChecked(self.cfg["auto"])
            self.chk_web.setChecked(self.cfg["web"])
            self.chk_ocultar.setChecked(self.cfg["ocultar"])
            self.cmb = QComboBox()
            self.cmb.addItem("Haiku (rápido)", "haiku")
            self.cmb.addItem("Sonnet (mejor)", "sonnet")
            self.cmb.setCurrentIndex(1 if self.cfg["modelo"] == "sonnet" else 0)
            self.cmb.currentIndexChanged.connect(self._cambiar_modelo)
            self.btn_docs = boton("Docs", self._agregar_docs, tip="Agregar documentos (o arrastralos a la ventana)")
            h2 = QHBoxLayout()
            h2.setSpacing(6)
            self.btn_fijar = boton("Fijar", self._fijar_docs,
                                   tip="Documentos fijos: Claude los lee ENTEROS al empezar y los tiene siempre\n"
                                       "presentes (ideal para el tema que sabés que va a salir; hasta ~40 páginas).\n"
                                       "Se guardan en documentos\\fijos.")
            self.extras = QWidget()
            self.extras.setVisible(False)
            self.btn_mas = boton("⋯", lambda: self.extras.setVisible(not self.extras.isVisible()),
                                 tip="Más opciones")
            h2b = QHBoxLayout(self.extras)
            h2b.setContentsMargins(0, 0, 0, 0)
            h2b.setSpacing(6)
            for w in (self.chk_web, self.cmb, self.btn_docs, self.btn_fijar):
                h2b.addWidget(w)
            self.lbl_docs = QLabel("")
            self.lbl_docs.setObjectName("estado")
            self.cmb_app = ComboApps(self.cfg.get("app", ""))
            self.cmb_app.setToolTip("Qué programa escuchar (ej. el navegador del Meet o Teams).\n"
                                    "Lo que suene en otros programas se ignora.")
            self.cmb_app.currentIndexChanged.connect(self._cambiar_app)
            for w in (self.btn_escuchar, self.chk_auto, self.cmb_app):
                h2.addWidget(w)
            h2.addStretch(1)
            h2.addWidget(self.btn_mas)
            v.addLayout(h2)
            h2b.addWidget(self.chk_ocultar)
            self.chk_mic = boton("Mi voz", self._cambiar_mic, check=True,
                                 tip="Usa tu micrófono SOLO para saber cuándo hablás vos (no graba ni transcribe).\n"
                                     "Si decís algo corto (\"sí\", \"ok\") y la otra persona sigue, junta la pregunta;\n"
                                     "si hablás un rato, entiende que contestaste y lo que siga es otra pregunta.")
            self.chk_mic.setChecked(self.cfg.get("mic", True))
            h2b.addWidget(self.chk_mic)
            h2b.addWidget(boton("Carpeta", lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(DOCS))),
                                tip="Abrir la carpeta de documentos"))
            h2b.addWidget(boton("↻", self._recargar_docs, tip="Releer documentos"))
            h2b.addWidget(self.lbl_docs, 1)
            v.addWidget(self.extras)

            self.txt = QTextEdit()
            self.txt.setReadOnly(True)
            self.txt.setFixedHeight(48)
            self.txt.setStyleSheet("font-size: 12px;")
            v.addWidget(self.txt)

            hr = QHBoxLayout()
            self.lbl_preg = QLabel("")
            self.lbl_preg.setWordWrap(True)
            self.lbl_preg.setStyleSheet(f"color: {AMBAR}; font-size: 15px;")
            hr.addWidget(self.lbl_preg, 1)
            self.lbl_nav = QLabel("")
            self.lbl_nav.setObjectName("estado")
            hr.addWidget(boton("◀", lambda: self._navegar(-1), tip="Respuesta anterior"))
            hr.addWidget(self.lbl_nav)
            hr.addWidget(boton("▶", lambda: self._navegar(1), tip="Respuesta siguiente"))
            hr.addWidget(boton("A−", lambda: self._letra(-2), tip="Letra más chica"))
            hr.addWidget(boton("A+", lambda: self._letra(2), tip="Letra más grande"))
            hr.addWidget(boton("Copiar", self._copiar, tip="Copiar la respuesta"))
            v.addLayout(hr)
            self.resp = QTextBrowser()
            self.resp.setOpenExternalLinks(True)
            self.resp.setStyleSheet(f"font-size: {self.cfg.get('letra', 22)}px;")
            self.resp.setMarkdown("_Cuando alguien te haga una pregunta, la respuesta aparece acá._\n\n"
                                  "**Ctrl+Alt+R** responde lo último · **Ctrl+Alt+S** pausa/sigue · **Ctrl+Alt+H** muestra u oculta.")
            v.addWidget(self.resp, 1)

            self.entrada = QLineEdit()
            self.entrada.setPlaceholderText("Escribí una pregunta… (Enter vacío = responder lo último)")
            self.entrada.returnPressed.connect(self._preguntar_escrito)
            h3 = QHBoxLayout()
            h3.setSpacing(6)
            h3.addWidget(self.entrada, 1)
            h3.addWidget(boton("Responder", self._preguntar_escrito, "primario", "Responder (Ctrl+Alt+R)"))
            h3.addWidget(boton("Web", lambda: self._preguntar_escrito(forzar_web=True),
                               tip="Buscar en internet y responder"))
            h3.addWidget(boton("■", self._cortar, tip="Cortar la respuesta"))
            v.addLayout(h3)
            pie = QHBoxLayout()
            pie.addStretch(1)
            pie.addWidget(QSizeGrip(self))
            v.addLayout(pie)

            g = self.cfg.get("geo")
            pant = QApplication.primaryScreen().availableGeometry()
            if g and len(g) == 4 and pant.adjusted(-50, -50, 50, 50).contains(g[0] + 20, g[1] + 20):
                self.setGeometry(*g)
            else:
                self.resize(470, 680)
                self.move(pant.right() - 490, pant.top() + 40)

        def _ubicar_abajo(self):
            pant = (self.screen() or QApplication.primaryScreen()).availableGeometry()
            alto = pant.height() // 2
            self.setGeometry(pant.left(), pant.top() + pant.height() - alto, pant.width(), alto)
            self._guardar_opciones()

        def _letra(self, d):
            n = max(12, min(44, int(self.cfg.get("letra", 22)) + d))
            self.cfg["letra"] = n
            self.resp.setStyleSheet(f"font-size: {n}px;")
            self._guardar_opciones()

        def _mostrar_ventana(self):
            self.show()
            self.raise_()
            self.activateWindow()

        # Ventana sin marco: se agranda/achica arrastrando cualquier borde o esquina.
        # Todo lo maneja la app (sin el bucle de redimensionado de Windows, que se lleva mal con Qt).
        BORDE, ESQUINA = 12, 28
        IZQ, DER, ARR, ABA = 1, 2, 4, 8

        def _bordes(self, gp):
            p = self.mapFromGlobal(gp)
            x, y, w, h = p.x(), p.y(), self.width(), self.height()
            if not (0 <= x < w and 0 <= y < h):
                return 0
            b, e = self.BORDE, self.ESQUINA
            izq, der, arr, aba = x < b, x >= w - b, y < b, y >= h - b
            cizq, cder, carr, caba = x < e, x >= w - e, y < e, y >= h - e
            if (arr and cizq) or (izq and carr): return self.ARR | self.IZQ
            if (arr and cder) or (der and carr): return self.ARR | self.DER
            if (aba and cizq) or (izq and caba): return self.ABA | self.IZQ
            if (aba and cder) or (der and caba): return self.ABA | self.DER
            return (self.IZQ if izq else self.DER if der else 0) | (self.ARR if arr else self.ABA if aba else 0)

        def _cursor_para(self, m):
            if m in (self.IZQ | self.ARR, self.DER | self.ABA): return Qt.SizeFDiagCursor
            if m in (self.DER | self.ARR, self.IZQ | self.ABA): return Qt.SizeBDiagCursor
            if m in (self.IZQ, self.DER): return Qt.SizeHorCursor
            if m in (self.ARR, self.ABA): return Qt.SizeVerCursor
            return None

        def _poner_cursor(self, c):
            if c != self._cursor_borde:
                self._cursor_borde = c
                if c is None:
                    self.unsetCursor()
                else:
                    self.setCursor(c)

        def eventFilter(self, obj, ev):
            try:
                if self._wh is None or obj is not self._wh:
                    return False
                t = ev.type()
                if t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
                    gp = ev.globalPosition().toPoint()
                    m = self._bordes(gp)
                    if m:
                        self._estirar = (m, gp, QRect(self.geometry()))
                        self._wh.setMouseGrabEnabled(True)
                        return True
                elif t == QEvent.MouseMove:
                    if self._estirar:
                        if not (ev.buttons() & Qt.LeftButton):   # se soltó sin que lo viéramos
                            self._terminar_estirar()
                            return True
                        m, p0, g = self._estirar
                        d = ev.globalPosition().toPoint() - p0
                        mw = max(self.minimumWidth(), self.minimumSizeHint().width())
                        mh = max(self.minimumHeight(), self.minimumSizeHint().height())
                        x1, y1, x2, y2 = g.left(), g.top(), g.left() + g.width(), g.top() + g.height()
                        if m & self.IZQ: x1 = min(x1 + d.x(), x2 - mw)
                        if m & self.DER: x2 = max(x2 + d.x(), x1 + mw)
                        if m & self.ARR: y1 = min(y1 + d.y(), y2 - mh)
                        if m & self.ABA: y2 = max(y2 + d.y(), y1 + mh)
                        self.setGeometry(x1, y1, x2 - x1, y2 - y1)
                        return True
                    if not ev.buttons():
                        self._poner_cursor(self._cursor_para(self._bordes(ev.globalPosition().toPoint())))
                elif t == QEvent.MouseButtonRelease and self._estirar:
                    self._terminar_estirar()
                    return True
                elif t == QEvent.Leave and not self._estirar:
                    self._poner_cursor(None)
            except Exception as ex:
                registro("bordes:", ex)
            return False

        def _terminar_estirar(self):
            self._estirar = None
            try:
                self._wh.setMouseGrabEnabled(False)
            except Exception:
                pass
            self._guardar_opciones()

        def _mini(self, t):
            l = QLabel(t)
            l.setObjectName("mini")
            return l

        def paintEvent(self, _):
            p = QPainter(self)
            p.setRenderHint(QPainter.Antialiasing)
            # fondo casi invisible: sin esto las esquinas redondeadas y el margen dejan pasar el clic
            p.fillRect(self.rect(), QColor(0, 0, 0, 2))
            r = self.rect().adjusted(4, 4, -4, -4)
            p.setPen(QPen(QColor(LINEA), 1))
            p.setBrush(QColor(BG))
            p.drawRoundedRect(r, 16, 16)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(CLAWD))
            p.drawRoundedRect(r.left() + 16, r.top(), r.width() - 32, 3, 1.5, 1.5)

        # ---------------------------------------------------------- ventana
        def showEvent(self, e):
            super().showEvent(e)
            if self._wh is None and self.windowHandle() is not None:
                self._wh = self.windowHandle()
                self._wh.installEventFilter(self)   # solo la ventana: bordes para redimensionar
            QTimer.singleShot(0, self._aplicar_ocultar)
            QTimer.singleShot(0, self._registrar_atajos)

        def _registrar_atajos(self):
            if getattr(self, "_atajos_ok", False):
                return
            u = ctypes.windll.user32
            hwnd = int(self.winId())
            ok1 = u.RegisterHotKey(hwnd, 1, 0x0001 | 0x0002 | 0x4000, 0x52)  # Ctrl+Alt+R (sin repetir)
            ok2 = u.RegisterHotKey(hwnd, 2, 0x0001 | 0x0002 | 0x4000, 0x48)  # Ctrl+Alt+H
            ok3 = u.RegisterHotKey(hwnd, 3, 0x0001 | 0x0002 | 0x4000, 0x53)  # Ctrl+Alt+S
            self._atajos_ok = True
            registro("atajos", "ok" if ok1 and ok2 and ok3 else f"fallaron r={ok1} h={ok2} p={ok3}")

        def nativeEvent(self, tipo, mensaje):
            try:
                if tipo == b"windows_generic_MSG" or tipo == "windows_generic_MSG":
                    from ctypes import wintypes
                    msg = wintypes.MSG.from_address(int(mensaje))
                    if msg.message == 0x0312:  # WM_HOTKEY
                        if msg.wParam == 1:
                            self.show()
                            self._responder_ultimo()
                        elif msg.wParam == 2:
                            self.setVisible(not self.isVisible())
                        elif msg.wParam == 3:
                            self._toggle_escucha()
                        return True, 0
            except Exception:
                pass
            return False, 0

        def _aplicar_ocultar(self):
            try:
                ctypes.windll.user32.SetWindowDisplayAffinity(
                    int(self.winId()), 0x11 if self.chk_ocultar.isChecked() else 0)  # WDA_EXCLUDEFROMCAPTURE
            except Exception as e:
                registro("display affinity:", e)
            self._guardar_opciones()

        def mousePressEvent(self, e):
            if e.button() == Qt.LeftButton:
                self._drag = e.globalPosition().toPoint() - self.pos()

        def mouseMoveEvent(self, e):
            if self._drag is not None and e.buttons() & Qt.LeftButton:
                self.move(e.globalPosition().toPoint() - self._drag)

        def mouseReleaseEvent(self, _):
            if self._drag is not None:
                self._drag = None
                self._guardar_opciones()

        def resizeEvent(self, e):
            super().resizeEvent(e)
            if hasattr(self, "chk_auto") and self.isVisible():
                self._guardar_opciones()

        def closeEvent(self, e):
            self._guardar_opciones()
            try:
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), 1)
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), 2)
                ctypes.windll.user32.UnregisterHotKey(int(self.winId()), 3)
            except Exception:
                pass
            self.audio.cerrar()
            self.cerebro.cerrar()
            super().closeEvent(e)
            QApplication.quit()

        def _guardar_opciones(self):
            if not hasattr(self, "chk_auto"):
                return
            self.cfg.update(auto=self.chk_auto.isChecked(), web=self.chk_web.isChecked(),
                            ocultar=self.chk_ocultar.isChecked(), modelo=self.cmb.currentData(),
                            geo=[self.x(), self.y(), self.width(), self.height()])
            try:
                CFG.write_text(json.dumps(self.cfg, indent=1), "utf-8")
            except Exception:
                pass

        # ---------------------------------------------------------- documentos
        def dragEnterEvent(self, e):
            if e.mimeData().hasUrls():
                e.acceptProposedAction()

        def dropEvent(self, e):
            self._copiar_docs([u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()])

        def _agregar_docs(self):
            rutas, _ = QFileDialog.getOpenFileNames(self, "Documentos para Susurro", str(Path.home()),
                                                    "Documentos (" + " ".join("*" + x for x in sorted(EXT_TODAS))
                                                    + ");;Todos (*.*)")
            self._copiar_docs(rutas)

        def _copiar_docs(self, rutas):
            DOCS.mkdir(exist_ok=True)
            n = 0
            for r in rutas:
                r = Path(r)
                try:
                    if r.is_dir():
                        shutil.copytree(r, DOCS / r.name, dirs_exist_ok=True)
                    else:
                        shutil.copy2(r, DOCS / r.name)
                    n += 1
                except Exception as e:
                    self._error(f"No pude copiar {r.name}: {e}")
            if n:
                self._recargar_docs()

        # documentos fijos: Claude los recibe enteros al abrir la sesión
        @staticmethod
        def _firma(carpeta):
            try:
                return sorted((str(p), p.stat().st_mtime, p.stat().st_size)
                              for p in Path(carpeta).rglob("*") if p.is_file())
            except Exception:
                return []

        def _fijar_docs(self):
            rutas, _ = QFileDialog.getOpenFileNames(
                self, "Documentos fijos: Claude los lee enteros al empezar", str(Path.home()),
                "Documentos (" + " ".join("*" + x for x in sorted(EXT_TODAS)) + ");;Todos (*.*)")
            if not rutas:
                return
            FIJOS.mkdir(parents=True, exist_ok=True)
            for r in rutas:
                try:
                    shutil.copy2(r, FIJOS / Path(r).name)
                except Exception as e:
                    self._error(f"No pude copiar {Path(r).name}: {e}")
            self._reabrir_si_cambiaron_fijos()

        def _reabrir_si_cambiaron_fijos(self):
            firma = self._firma(FIJOS)
            if firma != self._firma_fijos:
                self._firma_fijos = firma
                registro("fijos cambiaron: reabro la sesión de Claude")
                self.cerebro.iniciar()

        def _fijos_cargados(self, archivos, avisos):
            self._fijos_arch = archivos
            if avisos:
                registro("fijos:", avisos)
            self._fijos_avisos = avisos
            self._pintar_docs()

        def _pintar_docs(self):
            partes = [getattr(self, "_docs_txt", "")]
            arch = getattr(self, "_fijos_arch", [])
            if arch:
                partes.append(f"{len(arch)} fijo{'s' if len(arch) != 1 else ''}")
            self.lbl_docs.setText(" · ".join(p for p in partes if p)
                                  or "Sin documentos: arrastralos acá o tocá Fijar")
            tip = ""
            if arch:
                tip += "Fijos (Claude los tiene enteros):\n  " + "\n  ".join(arch)
            if getattr(self, "_fijos_avisos", []):
                tip += "\n\nAvisos:\n  " + "\n  ".join(self._fijos_avisos)
            self.lbl_docs.setToolTip(tip)

        def _recargar_docs(self):
            if hasattr(self, "cerebro"):
                self._reabrir_si_cambiaron_fijos()

            def trabajo():
                b = Biblioteca().cargar()
                self.biblio = b
                txt = (f"{len(b.archivos)} doc{'s' if len(b.archivos) != 1 else ''} · {len(b.chunks)} pedazos"
                       if b.archivos else "")
                if b.errores:
                    txt += f" · {len(b.errores)} no se pudieron leer"
                    registro("docs con error:", b.errores)
                self.b.ia_estado.emit("__docs__" + txt)
            threading.Thread(target=trabajo, daemon=True).start()

        # ---------------------------------------------------------- audio
        def _toggle_escucha(self):
            self._set_escucha(not self.audio.activo)

        def _set_escucha(self, on):
            if on:
                self.audio.escuchar(True)
                self.btn_escuchar.setText("❚❚ Pausar")
                self.btn_escuchar.setObjectName("rojo")
            else:
                self.audio.escuchar(False)
                self.btn_escuchar.setText("● Escuchar")
                self.btn_escuchar.setObjectName("")
            self.niv.on = on
            self.niv.update()
            self.btn_escuchar.style().unpolish(self.btn_escuchar)
            self.btn_escuchar.style().polish(self.btn_escuchar)
            self.cfg["escuchar"] = on
            self._guardar_opciones()
            self._refrescar_estado()

        def _nivel(self, v):
            self.niv.v = max(v, self.niv.v * 0.7)
            self.niv.update()

        def _texto(self, ts, txt):
            self.frases.append((ts, txt))
            preg = es_pregunta(txt)
            hora = datetime.fromtimestamp(ts).strftime("%H:%M:%S")
            color = AMBAR if preg else TXT
            self.txt.moveCursor(QTextCursor.End)
            self.txt.insertHtml(f"<span style='color:{TXT3}'>{hora}</span> "
                                f"<span style='color:{color}'>{self._esc(txt)}</span><br>")
            self.txt.moveCursor(QTextCursor.End)
            self._acta(f"- `{hora}` {txt}")
            if not self.chk_auto.isChecked():
                return
            # no responder apenas aparece algo con forma de pregunta: juntar lo que siga diciendo y
            # disparar recién cuando hay un silencio (terminó la pregunta). Si el que habla se la
            # contesta solo, Claude lo ve en ese texto y descarta la pregunta.
            sigue = self._sigue_la_pregunta(ts)
            if preg or self._preg_buf or sigue:
                if not self._preg_buf:
                    self._preg_t0 = ts
                    if sigue:  # la otra persona sigue con la misma pregunta (vos no contestaste todavía)
                        self._preg_buf = [self._ult_auto["texto"]]
                        self._preg_reemplaza = self._ult_auto["id"]
                    else:
                        previas = [t for s, t in self.frases if ts - 10 <= s < ts][-2:]
                        self._preg_buf = previas[:]
                        self._preg_reemplaza = None
                self._preg_buf.append(txt)
                self._estado_ia("Escuchando la pregunta…")
                if not self._t_preg.isActive():
                    self._t_preg.start(150)

        def _sigue_la_pregunta(self, ts):
            """¿Lo que dice ahora la otra persona completa la última pregunta? Sí si fue hace poco y vos no
            contestaste (un "sí"/"ok" corto no cuenta como contestar)."""
            u = self._ult_auto
            if not u or ts - u["t"] > 12 or not any(h["id"] == u["id"] for h in self.historial):
                return False
            return not self._contestaste_desde(u["t"])

        def _contestaste_desde(self, t):
            tramos = [(a, b) for a, b in self._yo_tramos if b >= t]
            if self._yo_on:
                tramos.append((self._yo_t0, time.time()))
            return any(b - max(a, t) >= MIN_CONTESTAR for a, b in tramos)

        def _yo(self, on):
            ahora = time.time()
            if on and not self._yo_on:
                self._yo_t0 = ahora
            elif not on and self._yo_on:
                self._yo_tramos.append((self._yo_t0, ahora))
            self._yo_on = on
            self._refrescar_estado()

        def _cambiar_mic(self):
            self.audio.set_mic(self.chk_mic.isChecked())
            self.cfg["mic"] = self.chk_mic.isChecked()
            self._guardar_opciones()

        def _habla(self, on):
            self._hablando = on
            if not on:
                self._fin_habla = time.time()

        def _pend(self, n):
            self._pendientes = n

        def _revisar_fin_pregunta(self):
            """La pregunta terminó cuando nadie habla hace un rato y no queda audio por transcribir."""
            if not self._preg_buf:
                self._t_preg.stop()
                return
            largo = time.time() - self._preg_t0 > 30   # monólogo larguísimo: no esperar más
            callado = (not self._hablando and self._pendientes == 0
                       and time.time() - self._fin_habla >= ESPERA_FIN_PREGUNTA / 1000)
            if callado or largo:
                self._disparar_auto()

        def _disparar_auto(self):
            self._t_preg.stop()
            buf, self._preg_buf = self._preg_buf, []
            reemplaza, self._preg_reemplaza = self._preg_reemplaza, None
            if buf:
                texto = " ".join(buf)
                ident = self._preguntar(texto, auto=True, reemplaza=reemplaza)
                self._ult_auto = {"id": ident, "texto": texto, "t": time.time()}

        # ---------------------------------------------------------- preguntas
        def _contexto(self, segundos=150):
            ahora = time.time()
            filas = [(s, f"{datetime.fromtimestamp(s):%H:%M:%S} {t}") for s, t in self.frases if ahora - s <= segundos]
            filas = filas[-30:]
            for a, b in self._yo_tramos:  # cuándo habló Martín (solo duración: su voz no se transcribe)
                if ahora - a <= segundos and b - a >= 0.8:
                    tipo = "respondió" if b - a >= MIN_CONTESTAR else "dijo algo corto"
                    filas.append((a, f"{datetime.fromtimestamp(a):%H:%M:%S} [Martín {tipo}, {b - a:.0f} s]"))
            filas.sort(key=lambda x: x[0])
            return "\n".join(f for _, f in filas)

        def _responder_ultimo(self):
            ahora = time.time()
            ult = [t for s, t in self.frases if ahora - s <= 30][-3:]
            if not ult and self.frases:
                ult = [self.frases[-1][1]]
            if not ult:
                self._estado_ia("Todavía no escuché nada para responder")
                return
            self._preguntar(" ".join(ult))

        def _preguntar_escrito(self, forzar_web=False):
            t = self.entrada.text().strip()
            self.entrada.clear()
            if t:
                self._preguntar(t, forzar_web=forzar_web)
            else:
                ahora = time.time()
                ult = [x for s, x in self.frases if ahora - s <= 30][-3:]
                if ult:
                    self._preguntar(" ".join(ult), forzar_web=forzar_web)
                else:
                    self._estado_ia("Escribí una pregunta (todavía no escuché nada)")

        def _preguntar(self, pregunta, auto=False, forzar_web=False, reemplaza=None):
            frag = self.biblio.buscar(pregunta + " " + self._contexto(40), k=4)
            pedido = armar_pedido(pregunta, self._contexto(), frag, self.chk_web.isChecked(), forzar_web, auto)
            if reemplaza is not None:  # la pregunta siguió: la respuesta vieja se reemplaza por la nueva
                self.historial = [h for h in self.historial if h["id"] != reemplaza]
            self._ids += 1
            self.historial.append({"id": self._ids, "p": pregunta, "r": "", "ts": time.time(), "auto": auto,
                                   "listo": False})
            self.idx = len(self.historial) - 1
            self.lbl_preg.setText(("Posible pregunta: " if auto else "Pregunta: ") + pregunta[:240])
            self.resp.setMarkdown("_Pensando…_")
            self._nav_txt()
            self.cerebro.preguntar(pedido, self._ids)
            return self._ids

        def _cortar(self):
            self.cerebro.cortar()
            self._estado_ia("Cortado")

        def _entrada(self, ident):
            return next((h for h in self.historial if h["id"] == ident), None)

        def _visible(self):
            return self.historial[self.idx] if 0 <= self.idx < len(self.historial) else None

        def _quitar(self, h):
            vista = self._visible()
            self.historial = [x for x in self.historial if x is not h]
            if vista is h or vista is None:
                self.idx = len(self.historial) - 1
                if self.historial:
                    self._navegar(0)
                else:
                    self.lbl_preg.setText("")
                    self.resp.setMarkdown("_Cuando alguien te haga una pregunta, la respuesta aparece acá._")
            else:
                self.idx = self.historial.index(vista)
            self._nav_txt()

        def _delta(self, ident, t):
            h = self._entrada(ident)
            if h is None:
                return  # una respuesta reemplazada o descartada
            h["r"] += t
            if h is self._visible() and not self._pintar_resp.isActive():
                self._pintar_resp.start(60)

        def _mostrar_respuesta(self):
            h = self._visible()
            if h is None:
                return
            r = h["r"].strip()
            if not h["listo"] and len(r) <= 14 and "NO_ES_PREGUNTA".startswith(r[:14]):
                if not r:
                    self.resp.setMarkdown("_Pensando…_")
                return  # todavía puede ser "no era una pregunta": no mostrar nada
            self.resp.setMarkdown(h["r"])
            self.resp.moveCursor(QTextCursor.Start)

        def _fin(self, ident, texto):
            h = self._entrada(ident)
            if h is None:
                return
            if texto is None:  # descartada (llegó otra antes) o cortada
                if h["r"].strip():
                    h["listo"] = True
                else:
                    self._quitar(h)
                return
            final = h["r"].strip() or str(texto).strip()
            if final.startswith("NO_ES_PREGUNTA"):  # charla o retórica: se descarta sin ruido
                self._quitar(h)
                self._estado_ia("Era charla, no una pregunta")
                return
            h["r"], h["listo"] = final, True
            if h is self._visible():
                self.resp.setMarkdown(final or "_(sin respuesta)_")
            self._acta(f"\n> **P ({datetime.fromtimestamp(h['ts']):%H:%M:%S}):** {h['p']}\n\n{final}\n")
            self._estado_ia("Listo")

        def _navegar(self, d):
            if not self.historial:
                return
            self.idx = max(0, min(len(self.historial) - 1, self.idx + d))
            h = self.historial[self.idx]
            self.lbl_preg.setText("Pregunta: " + h["p"][:240])
            self._mostrar_respuesta()
            self._nav_txt()

        def _nav_txt(self):
            self.lbl_nav.setText(f"{self.idx + 1}/{len(self.historial)}" if self.historial else "")

        def _copiar(self):
            QApplication.clipboard().setText(self.resp.toPlainText())

        def _cambiar_app(self):
            self.audio.set_app(self.cmb_app.currentData() or "")
            self.cfg["app"] = self.audio.app
            registro("programa a escuchar:", self.audio.app or "todos")
            self._guardar_opciones()

        def _cambiar_modelo(self):
            self._guardar_opciones()
            self.cerebro.iniciar(self.cmb.currentData())

        # ---------------------------------------------------------- estado
        def _estado_audio(self, t):
            self._audio_txt = t
            self._refrescar_estado()

        def _estado_ia(self, t):
            if t.startswith("__docs__"):
                self._docs_txt = t[8:]
                self._pintar_docs()
                return
            self._ia_txt = t
            self._refrescar_estado()

        def _refrescar_estado(self):
            a = getattr(self, "_audio_txt", "")
            i = getattr(self, "_ia_txt", "")
            if not a:
                a = ("Escuchando" if self.audio.activo else "En pausa") if self.audio.listo \
                    else "Preparando…"
            vos = "hablás vos" if getattr(self, "_yo_on", False) else ""
            self.lbl_estado.setText(" · ".join(x for x in (a, vos, i) if x))

        def _error(self, t):
            registro("error:", t)
            self.lbl_estado.setText(t)
            self.lbl_estado.setToolTip(t)

        # ---------------------------------------------------------- acta
        def _acta(self, linea):
            try:
                ACTAS.mkdir(exist_ok=True)
                if self.acta is None:
                    self.acta = ACTAS / f"{datetime.now():%Y-%m-%d_%H%M}.md"
                    self.acta.write_text(f"# Reunión {datetime.now():%d/%m/%Y %H:%M}\n\n", "utf-8")
                with open(self.acta, "a", encoding="utf-8") as f:
                    f.write(linea + "\n")
            except Exception as e:
                registro("acta:", e)

        @staticmethod
        def _esc(s):
            return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    try:  # que la barra de tareas lo muestre con su ícono
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Susurro")
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    lock = QLockFile(str(Path(tempfile.gettempdir()) / "susurro.lock"))
    lock.setStaleLockTime(0)
    nombre = "susurro-ui-" + re.sub(r"\W", "", os.environ.get("USERNAME", "u"))
    if not lock.tryLock(100):
        registro("ya había un Susurro abierto: lo muestro")
        s = QLocalSocket()
        s.connectToServer(nombre)
        if s.waitForConnected(1500):
            s.write(b"mostrar")
            s.flush()
            s.waitForBytesWritten(1000)
            s.disconnectFromServer()
        return
    registro("inicio")
    # Vigía: si la ventana se traba más de 5 s, deja en cuelgues.txt qué hacía cada hilo.
    import faulthandler
    try:
        vigia_f = open(BASE / "cuelgues.txt", "a", encoding="utf-8")
        def _latido():
            faulthandler.dump_traceback_later(5, repeat=False, file=vigia_f, exit=False)
        t_vigia = QTimer()
        t_vigia.timeout.connect(_latido)
        t_vigia.start(1000)
        _latido()
    except Exception as e:
        registro("vigía:", e)
    w = Ventana()
    w.show()
    QLocalServer.removeServer(nombre)
    srv = QLocalServer()
    def _llamado():
        c = srv.nextPendingConnection()
        if c is not None:
            c.deleteLater()
        w._mostrar_ventana()
    srv.newConnection.connect(_llamado)
    if not srv.listen(nombre):
        registro("no pude abrir el canal de segunda instancia:", srv.errorString())
    app.exec()
    os._exit(0)  # los hilos de audio/Whisper no frenan el cierre


if __name__ == "__main__":
    if "--audio" in sys.argv:
        servidor_audio()
    else:
        main()
