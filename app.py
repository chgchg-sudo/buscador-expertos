"""
Buscador de expertos por temática (Streamlit) · búsqueda semántica multilingüe.

· Busca sobre las categorías (temáticas) de cada investigador, que se eligen de una lista.
  Las palabras clave solo se consultan cuando se buscan VARIOS términos y alguno no coincide
  exactamente con una categoría.
· Entiende otros idiomas y combinaciones («ecología, contaminación, ríos»).
· Cada ficha enlaza con el perfil del Portal Científico y con las Páginas Blancas de
  la UAM (para localizar al investigador). El correo no se muestra.
· El Excel NO está en GitHub: solo lo sube el administrador (contraseña) desde
  la URL  https://TU-APP.streamlit.app/?admin=1  y se guarda en un repositorio privado.

Configuración: ver .streamlit/secrets.toml.ejemplo
"""
import base64, hashlib, hmac, html, io, itertools, re, time, unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Buscador de expertos", page_icon="🔎", layout="centered")

LOCAL = Path("datos_privados/investigadores_enriquecido.xlsx")   # solo para pruebas en local
PAGINAS_BLANCAS = "https://autoservicio.uam.es/paginas-blancas/"
URL_PORTAL = "https://portalcientifico.uam.es/es/ipublic/researcher/{}"
MODELO = "paraphrase-multilingual-MiniLM-L12-v2"
COLS_FIJAS = {"Nombre", "iPublic", "Departamento", "Facultad", "Centro I+D", "Grupo",
              "Área de conocimiento", "Programa de doctorado", "Temáticas", "Origen temáticas",
              "Líneas de investigación", "Email", "Error", "Palabras clave",
              "Otras adscripciones", "idImarina"}
COLORES_ID = {"ORCID": "#A6CE39", "Scopus Author ID": "#E9711C", "ResearcherID": "#5E33BF",
              "Dialnet": "#0B6BA8", "Google Scholar": "#4285F4", "Biblos-e": "#6B7B77"}


# ============================================================ utilidades
def norm(s):
    s = unicodedata.normalize("NFD", str(s or ""))
    return "".join(c for c in s if unicodedata.category(c) != "Mn").lower()


def partir(v, sep=r"\|"):
    if v is None or str(v) == "nan":
        return []
    return [x.strip() for x in re.split(sep, str(v)) if x.strip()]


def sin_repetidos(lista):
    vistos, out = set(), []
    for x in lista:
        if norm(x) not in vistos:
            vistos.add(norm(x))
            out.append(x)
    return out


def e(s):
    return html.escape(str(s or ""))


def secreto(clave, defecto=None):
    try:
        return st.secrets[clave]
    except Exception:
        return defecto


# ============================================================ almacén privado de datos
def _github():
    token, repo = secreto("GITHUB_TOKEN"), secreto("GITHUB_DATA_REPO")
    if not (token and repo):
        return None
    ruta = secreto("GITHUB_DATA_PATH", "investigadores_enriquecido.xlsx")
    return {"url": f"https://api.github.com/repos/{repo}/contents/{ruta}",
            "h": {"Authorization": f"Bearer {token}", "X-GitHub-Api-Version": "2022-11-28"},
            "rama": secreto("GITHUB_DATA_BRANCH", "main")}


def leer_datos():
    g = _github()
    if g:
        r = requests.get(g["url"], params={"ref": g["rama"]}, timeout=60,
                         headers={**g["h"], "Accept": "application/vnd.github.raw+json"})
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.content
    return LOCAL.read_bytes() if LOCAL.exists() else None


def guardar_datos(contenido):
    g = _github()
    if not g:
        LOCAL.parent.mkdir(exist_ok=True)
        LOCAL.write_bytes(contenido)
        return
    r = requests.get(g["url"], params={"ref": g["rama"]}, timeout=60,
                     headers={**g["h"], "Accept": "application/vnd.github+json"})
    cuerpo = {"message": "Actualizar investigadores", "branch": g["rama"],
              "content": base64.b64encode(contenido).decode()}
    if r.status_code == 200:
        cuerpo["sha"] = r.json()["sha"]
    requests.put(g["url"], headers=g["h"], json=cuerpo, timeout=120).raise_for_status()


@st.cache_data(ttl=600, show_spinner=False)
def datos_bytes():
    return leer_datos()


# ============================================================ preparación de datos y vectores
def vectores(modelo, textos):
    return modelo.encode(list(textos), normalize_embeddings=True, batch_size=64, show_progress_bar=False)


def construir_base(contenido, modelo):
    df = pd.read_excel(io.BytesIO(contenido)).fillna("")
    datos = []
    for r in df.to_dict("records"):
        if not r.get("Nombre"):
            continue
        ids = [(k, str(r[k]), str(r.get(f"{k} URL", "")))
               for k in r if k not in COLS_FIJAS and not k.endswith(" URL") and str(r[k]).strip()]
        d = {**r, "_ids": ids,
             "_id": str(r.get("idImarina") or r.get("iPublic") or len(datos)),
             "_tem": sin_repetidos(partir(r.get("Temáticas")))[:40],
             "_kw": sin_repetidos(partir(r.get("Palabras clave"), r"[,;|\n]"))[:40]}
        d["_tn"], d["_kn"] = [norm(t) for t in d["_tem"]], [norm(k) for k in d["_kw"]]
        d.pop("Email", None)           # el correo no se usa ni se muestra
        datos.append(d)

    base = {"datos": datos, "por_id": {d["_id"]: d for d in datos},
            "temas": sorted({t for d in datos for t in d["_tem"]}, key=norm), "E": None}
    if modelo is None:
        return base

    textos = sorted({t for d in datos for t in d["_tem"] + d["_kw"]}, key=norm)
    pos = {t: n for n, t in enumerate(textos)}
    E = vectores(modelo, textos) if textos else np.zeros((0, 384))
    base["E"], base["textos"] = E, textos
    base["E_perfil"] = vectores(modelo, ["; ".join(d["_tem"])[:1000] or "-" for d in datos])
    for d in datos:
        for clave, lista in (("c", d["_tem"]), ("k", d["_kw"])):
            idx = np.array([pos[t] for t in lista], dtype=int)
            Ex = E[idx]
            d[f"_i{clave}"], d[f"_G{clave}"] = idx, Ex @ Ex.T
    return base


@st.cache_resource(show_spinner=False)
def cargar_modelo():
    try:
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer(MODELO)
    except Exception as ex:
        print("Búsqueda semántica desactivada:", ex)
        return None


@st.cache_resource(show_spinner="Preparando el buscador (la primera vez puede tardar unos minutos)…")
def preparar(huella, _contenido):
    return construir_base(_contenido, cargar_modelo())


def obtener_base():
    contenido = datos_bytes()
    if not contenido:
        return None
    return preparar(hashlib.md5(contenido).hexdigest(), contenido)


# ============================================================ búsqueda
def partes_consulta(q):
    trozos = re.split(r"[,;/+]|\s+(?:y|e|and|et|und|i|o|or)\s+", q, flags=re.I)
    return [t.strip() for t in trozos if t.strip()] or [q.strip()]


def mejor_combinacion(sc, G):
    """Mejor coincidencia de cada combinación buscada con una categoría o una pareja de categorías."""
    sueltos = sc.max(axis=1)
    if sc.shape[1] < 2:
        return sueltos
    a, b = np.triu_indices(sc.shape[1], 1)
    parejas = (sc[:, a] + sc[:, b]) / np.sqrt(2 + 2 * G[a, b])
    return np.maximum(sueltos, parejas.max(axis=1))


def en_lista(toks, normalizados):
    return any(all(w in x for w in toks) for x in normalizados)


def buscar(base, terminos, umbral, maximo):
    """Busca por categorías. Las palabras clave solo se consultan cuando hay VARIOS
    términos y alguno no coincide exactamente con una categoría del investigador."""
    datos, modelo = base["datos"], cargar_modelo()
    k, multi = len(terminos), len(terminos) >= 2
    tn = [norm(t) for t in terminos]
    tk = [t.split() for t in tn]
    nota = " Las palabras clave se usan solo para los términos que no coinciden con una categoría." if multi else ""
    cab = f"términos: {' + '.join(terminos)}" if multi else f"«{terminos[0]}»"

    if modelo is None or base["E"] is None:                       # modo literal
        res = []
        for d in datos:
            hc, hk, ok = set(), set(), True
            for toks in tk:
                en_c = [x for x, xn in zip(d["_tem"], d["_tn"]) if all(w in xn for w in toks)]
                en_k = [x for x, xn in zip(d["_kw"], d["_kn"]) if all(w in xn for w in toks)] if multi and not en_c else []
                if en_c:
                    hc.update(en_c)
                elif en_k:
                    hk.update(en_k)
                else:
                    ok = False
                    break
            if ok:
                res.append({"d": d, "score": None, "why": [], "hc": hc, "hk": hk})
        return f"**{len(res)}** investigadores ({cab}).{nota}", res

    combos = [", ".join(c) for c in itertools.combinations(terminos, 2)] if multi else []
    if k > 2:
        combos.append(", ".join(terminos))
    c = len(combos)
    V = vectores(modelo, terminos + combos + [", ".join(terminos)])
    Sp = V[:k] @ base["E"].T                       # cada término buscado vs. cada categoría/palabra clave
    Sc = V[k:k + c] @ base["E"].T if c else None
    prof = base["E_perfil"] @ V[-1]

    res = []
    for i, d in enumerate(datos):
        ic, ik = d["_ic"], d["_ik"]
        usar_kw = multi and len(ik) > 0
        if not len(ic) and not usar_kw:
            continue
        sp_c = Sp[:, ic] if len(ic) else None
        exacto = np.array([t in set(d["_tn"]) for t in tn])
        mej_c = sp_c.max(axis=1) if sp_c is not None else np.zeros(k)
        mej_c = np.where(exacto, 1.0, mej_c)
        sp_k = Sp[:, ik] if usar_kw else None
        mej_k = sp_k.max(axis=1) if usar_kw else np.zeros(k)
        if usar_kw:                                  # palabras clave: solo para lo que no es una categoría exacta
            usa = (~exacto) & (mej_k > mej_c)
            mejor = np.where(exacto, 1.0, np.maximum(mej_c, mej_k))
        else:
            usa, mejor = np.zeros(k, bool), mej_c
        cobertura = 0.7 * mejor.mean() + 0.3 * mejor.min()      # premia cubrir TODOS los términos
        comb = mejor_combinacion(Sc[:, ic], d["_Gc"]).mean() if (c and len(ic)) else cobertura
        lit = [en_lista(toks, d["_tn"]) or (usar_kw and en_lista(toks, d["_kn"])) for toks in tk]
        score = min(1.0, 0.75 * (0.6 * cobertura + 0.4 * comb) + 0.25 * prof[i] + 0.15 * (sum(lit) / k))
        if not len(ic):
            score *= 0.8                                          # sin categorías: solo palabras clave
        if score < umbral:
            continue
        why = []
        for j in range(k):
            ct = d["_tem"][int(sp_c[j].argmax())] if sp_c is not None else None
            if exacto[j]:
                ct = d["_tem"][d["_tn"].index(tn[j])]
            kt = d["_kw"][int(sp_k[j].argmax())] if usar_kw else None
            why.append((terminos[j], ct, float(mej_c[j]), kt, float(mej_k[j]), bool(usa[j])))
        hc = {t for n, t in enumerate(d["_tem"]) if d["_tn"][n] in tn
              or (sp_c is not None and sp_c[:, n].max() >= 0.6) or any(all(w in d["_tn"][n] for w in toks) for toks in tk)}
        hk = {t for n, t in enumerate(d["_kw"]) if usar_kw and any(usa[j] and sp_k[j, n] >= 0.6 for j in range(k))}
        res.append({"d": d, "score": score, "why": why, "hc": hc, "hk": hk})
    res.sort(key=lambda r: -r["score"])
    res = res[:int(maximo)]

    resumen = f"**{len(res)}** investigadores afines a {cab}.{nota}"
    return resumen, res


# ============================================================ fichas
def enlace_id(k, v, u):
    contenido = (f'<span class="idk" style="background:{COLORES_ID.get(k, "#6B7B77")}">{e(k)}</span>'
                 f'<span class="idv">{e(v)}</span>')
    if u.startswith("http"):
        return f'<a class="idb" href="{e(u)}" target="_blank" title="Abrir perfil en {e(k)}">{contenido}</a>'
    return f'<span class="idb">{contenido}</span>'


def ficha(r):
    d, score = r["d"], r["score"]
    sim = f' <span class="sim">{score:.0%} afinidad</span>' if score is not None else ""
    campos = ("Departamento", "Facultad", "Centro I+D", "Grupo", "Área de conocimiento", "Otras adscripciones")
    info = "".join(f"<div><b>{e(k)}:</b> {e(d[k])}</div>" for k in campos if d.get(k))
    ids = "".join(enlace_id(k, v, u) for k, v, u in d["_ids"])
    tags = "".join(f'<span class="tag{" hit" if t in r["hc"] else ""}">{e(t)}</span>' for t in d["_tem"])
    kw = ('<div class="kw"><b>Palabras clave:</b> ' + ", ".join(
        f"<mark>{e(x)}</mark>" if x in r["hk"] else e(x) for x in d["_kw"]) + "</div>") if d["_kw"] else ""
    why = ""
    if r["why"]:
        lineas = []
        for p, ct, cs, kt, ks, usa in r["why"]:
            if usa:
                txt = f"palabra clave «{e(kt)}» ({ks:.0%})"
            elif ct and cs >= 0.4:
                txt = f"categoría «{e(ct)}» ({cs:.0%})"
            else:
                txt = "sin coincidencia clara"
            lineas.append(f"{e(p)} → {txt}")
        why = '<div class="why"><b>Coincidencias:</b> ' + "; ".join(lineas) + "</div>"
    url_portal = d.get("iPublic") or (URL_PORTAL.format(d["idImarina"]) if d.get("idImarina") else "")
    perfil = ((f'<a class="perfil" href="{e(url_portal)}" target="_blank">Perfil en el Portal Científico ↗</a>'
               if url_portal else "")
              + f'<a class="perfil sec" href="{PAGINAS_BLANCAS}" target="_blank" '
                f'title="Busca a {e(d["Nombre"])}">Páginas Blancas UAM ↗</a>')
    return (f'<div class="ficha"><div class="cab"><h3>{e(d["Nombre"])}{sim}</h3></div>'
            f'<div class="info">{info}</div><div class="ids">{ids}</div>'
            f'<div class="tags">{tags}</div>{kw}{why}<div class="enlaces">{perfil}</div></div>')


# ============================================================ administración
def panel_admin():
    with st.sidebar:
        st.subheader("Administración")
        esperado = secreto("ADMIN_PASSWORD")
        if not esperado:
            st.warning("Define ADMIN_PASSWORD en los secretos de la app.")
            return
        clave = st.text_input("Contraseña", type="password")
        if not clave:
            return
        if not hmac.compare_digest(clave.encode(), str(esperado).encode()):
            time.sleep(1.5)
            st.error("Contraseña incorrecta.")
            return
        import importlib.util
        paquetes = {m: importlib.util.find_spec(m) is not None
                    for m in ("openpyxl", "sentence_transformers", "torch")}
        st.caption("Paquetes instalados: " + " · ".join(f"{m} {'✔' if ok else '✘'}" for m, ok in paquetes.items()))
        if not all(paquetes.values()):
            st.warning("Faltan paquetes: Streamlit no ha instalado bien requirements.txt (revisa que esté en la "
                       "raíz del repositorio y reinicia la app). Sin ellos no se puede leer el Excel ni "
                       "funciona la búsqueda semántica.")
        archivo = st.file_uploader("Excel de investigadores", type=["xlsx"])
        if archivo and st.button("Publicar Excel", type="primary"):
            contenido = archivo.getvalue()
            try:
                cols = set(pd.read_excel(io.BytesIO(contenido), nrows=1, engine="openpyxl").columns)
            except Exception as ex:   # solo lo ve el administrador
                st.error(f"No puedo leer ese Excel. Detalle técnico: {type(ex).__name__}: {ex}")
                st.caption(f"Tamaño recibido: {len(contenido):,} bytes · empieza por: {contenido[:4]!r}")
                return
            faltan = {"Nombre", "Temáticas"} - cols
            if faltan:
                st.error(f"Faltan columnas: {', '.join(sorted(faltan))}")
                return
            try:
                guardar_datos(contenido)
            except requests.HTTPError as ex:
                codigo = ex.response.status_code if ex.response is not None else "?"
                ayuda = {401: "el token no es válido o ha caducado", 403: "el token no tiene permiso «Contents: Read and write» sobre ese repositorio",
                         404: "no encuentro el repositorio, la rama o el token no tiene acceso a él",
                         409: "conflicto al guardar; inténtalo de nuevo", 422: "datos rechazados (¿rama incorrecta?)"}.get(codigo, "error de GitHub")
                st.error(f"GitHub rechazó el guardado (código {codigo}): {ayuda}. "
                         "Revisa GITHUB_TOKEN, GITHUB_DATA_REPO y GITHUB_DATA_BRANCH en los secretos.")
                return
            except Exception as ex:
                st.error(f"No se pudo guardar el Excel: {type(ex).__name__}: {ex}")
                return
            datos_bytes.clear()
            preparar.clear()
            st.success("Excel publicado. Solo es visible para esta aplicación.")


# ============================================================ interfaz
CSS = """<style>
html{font-size:19px}
.stApp h1{font-size:2.2rem}
label p, .stMarkdown p, .stSelectbox div, .stTextInput input{font-size:1.05rem !important}
.ficha{padding:.2rem .1rem;font-size:1.02rem}
.cab{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:.6rem;margin-bottom:.4rem}
.ficha h3{margin:0;font-size:1.5rem;line-height:1.25}
.perfil{background:#0e5a4a;color:#fff !important;text-decoration:none;border-radius:6px;padding:.45rem .9rem;font-size:.9rem;font-weight:600}
.perfil:hover{background:#0a4538}
.perfil.sec{background:transparent;color:#0e5a4a !important;border:1.5px solid #0e5a4a}
.perfil.sec:hover{background:#e2efeb}
.enlaces{margin-top:.9rem;display:flex;flex-wrap:wrap;gap:.6rem}
.info{line-height:1.55}.ids{margin-top:.7rem;display:flex;flex-wrap:wrap;gap:.45rem}
.idb{display:inline-flex;border:1px solid #9aa9a5;border-radius:6px;overflow:hidden;font-size:.9rem;text-decoration:none !important;color:inherit}
.idk{color:#fff;padding:.2rem .6rem;font-weight:600}.idv{padding:.2rem .6rem}
a.idb:hover{border-color:#0e5a4a;box-shadow:0 0 0 1px #0e5a4a}
.tags{margin-top:.7rem;display:flex;flex-wrap:wrap;gap:.4rem}
.tag{background:#e2efeb;color:#0e5a4a;border-radius:99px;padding:.15rem .8rem;font-size:.95rem}
.tag.hit{background:#0e5a4a;color:#fff}
.kw{margin-top:.7rem}.why{margin-top:.6rem;font-size:.92rem;opacity:.85}
.sim{font-size:.7rem;font-weight:600;background:#e2efeb;color:#0e5a4a;border-radius:99px;padding:.15rem .6rem;vertical-align:middle}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

if st.query_params.get("admin"):
    panel_admin()

st.title("Buscador de expertos por temática")
try:
    base = obtener_base()
except Exception as ex:
    st.error("No se ha podido leer la base de datos privada. Inténtalo más tarde.")
    if st.query_params.get("admin"):
        st.caption(f"Detalle (solo administrador): {type(ex).__name__}: {ex}")
    st.stop()
if base is None:
    st.info("La base de investigadores todavía no está cargada.")
    st.stop()

st.caption("Elige una o varias categorías de la lista, o escribe temas en cualquier idioma separados por comas. "
           "Para localizar a un investigador en la UAM usa el enlace de Páginas Blancas de su ficha.")
st.multiselect("Categorías (orden alfabético)", base["temas"], key="cats",
               placeholder="Elige una o varias categorías")
st.text_input("…o escribe una o varias temáticas", key="q", placeholder="cambio climático, biodiversity, ríos…")
with st.expander("Ajustes de búsqueda"):
    umbral = st.slider("Afinidad mínima", 0.2, 0.9, 0.45, 0.05)
    maximo = st.slider("Máximo de resultados", 5, 100, 30, 5)

terminos = list(st.session_state.get("cats", []))
texto_libre = st.session_state.get("q", "").strip()
if texto_libre:
    terminos += partes_consulta(texto_libre)
vistos = set()
terminos = [t for t in terminos if not (norm(t) in vistos or vistos.add(norm(t)))][:8]
if not terminos:
    st.write(f"{len(base['datos'])} investigadores cargados. Elige una categoría o escribe una temática.")
else:
    resumen, resultados = buscar(base, terminos, umbral, maximo)
    st.markdown(resumen)
    if not resultados:
        st.info("Ningún investigador coincide. Prueba con menos términos o baja la afinidad mínima.")
    for r in resultados:
        with st.container(border=True):
            st.markdown(ficha(r), unsafe_allow_html=True)
