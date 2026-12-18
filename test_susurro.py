"""Pruebas de Susurro (susurro.py): detección de preguntas, documentos (RAG) y armado
del pedido. No graba audio, no carga Whisper ni llama a Claude; los documentos van a una carpeta temporal."""
import os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import susurro as R

ok = fallas = 0
def check(nombre, cond, extra=""):
    global ok, fallas
    if cond: ok += 1; print("OK  ", nombre)
    else: fallas += 1; print("FALLA", nombre, extra)

# ------------------------------------------------------------ preguntas
for t in ["¿Qué diferencia hay entre un data lake y un warehouse?",
          "y bueno, cómo harían el pipeline de ingesta",
          "Martín, qué opinás de usar Databricks para esto",
          "cuánto tarda en correr el job de Spark",
          "se puede conectar Power BI directo al lakehouse",
          "How would you handle late arriving data"]:
    check(f"es pregunta: {t[:40]}", R.es_pregunta(t))
for t in ["Hoy vamos a revisar el tablero de ventas.",
          "Perfecto, gracias.",
          "El modelo ya está en producción desde ayer",
          "¿Sí?"]:
    check(f"no es pregunta: {t[:40]}", not R.es_pregunta(t))
check("basura de Whisper", R.es_basura("Gracias.") and R.es_basura("y") and not R.es_basura("el pipeline falla"))

# ------------------------------------------------------------ documentos
d = Path(tempfile.mkdtemp())
(d / "arquitectura.md").write_text(
    "# Arquitectura\nEl lakehouse usa Delta Lake sobre ADLS. La ingesta se hace con Azure Data Factory "
    "cada 15 minutos y las capas son bronze, silver y gold.\n", "utf-8")
(d / "glosario.txt").write_text("KPI: indicador clave. SLA del tablero comercial: 99,5% de disponibilidad.",
                                "utf-8")
(d / "roto.pdf").write_bytes(b"no es un pdf")
import docx
doc = docx.Document(); doc.add_paragraph("El equipo de ciencia de datos entrena el modelo de churn con XGBoost.")
doc.save(str(d / "modelos.docx"))
b = R.Biblioteca(d).cargar()
check("lee md, txt y docx", set(b.archivos) == {"arquitectura.md", "glosario.txt", "modelos.docx"}, b.archivos)
check("un archivo roto no frena el resto", len(b.errores) == 1, b.errores)
r = b.buscar("¿cada cuánto corre la ingesta del lakehouse?")
check("encuentra el pedazo correcto", r and r[0][1] == "arquitectura.md", r)
r = b.buscar("¿con qué algoritmo entrenan el modelo de churn?")
check("busca dentro del docx", r and r[0][1] == "modelos.docx", r)
check("nada relevante -> nada", b.buscar("receta de empanadas tucumanas") == [])
check("biblioteca vacía no falla", R.Biblioteca(Path(tempfile.mkdtemp())).cargar().buscar("algo") == [])

# ------------------------------------------------------------ documentos fijos
(d / "fijos").mkdir()
(d / "fijos" / "guia.md").write_text("# Guía\nEl refresh del tablero comercial es cada 15 minutos.", "utf-8")
b = R.Biblioteca(d).cargar()
check("los fijos no entran a la búsqueda", "guia.md" not in b.archivos, b.archivos)
texto, arch, avisos = R.leer_fijos(d / "fijos")
check("lee los fijos enteros", arch == ["guia.md"] and "refresh del tablero" in texto and not avisos)
check("mensaje de fijos trae el texto", "refresh del tablero" in R.mensaje_fijos(texto))
(d / "fijos" / "largo.txt").write_text("x" * 5000, "utf-8")
texto, arch, avisos = R.leer_fijos(d / "fijos", maximo=3000)
check("recorta lo que no entra y avisa", "recortado" in texto and any("recortado" in a for a in avisos), avisos)
check("carpeta de fijos vacía", R.leer_fijos(Path(tempfile.mkdtemp()) / "fijos") == ("", [], []))

# ------------------------------------------------------------ pedido
p = R.armar_pedido("¿Qué capas tiene?", "10:00:01 hablamos del lakehouse",
                   [(3.0, "arquitectura.md", "capas bronze silver gold")], web=True)
check("pedido trae contexto, docs y pregunta",
      "[arquitectura.md]" in p and "lakehouse" in p and p.rstrip().endswith("¿Qué capas tiene?"))
check("sin web lo pide explícito", "No uses la búsqueda web" in R.armar_pedido("x", "", [], web=False))
check("forzar web", "Buscá en internet" in R.armar_pedido("x", "", [], web=False, forzar_web=True))
check("auto pide descartar charla", "NO_ES_PREGUNTA" in R.armar_pedido("x", "", [], web=True, auto=True))
check("manual no pide descartar", "NO_ES_PREGUNTA" not in R.armar_pedido("x", "", [], web=True))

print(f"\n{ok} OK, {fallas} fallas")
sys.exit(1 if fallas else 0)
