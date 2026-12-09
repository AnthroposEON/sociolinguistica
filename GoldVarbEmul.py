# @title
import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from scipy.stats import chi2
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. DESCARGA Y LIMPIEZA (ELIMINANDO FILA DE METADATOS)
# ==============================================================================
sheet_id = '1SolBg2z0IhzAMxU68O2Ab2p3FhR-KfSE'
export_url = f'https://docs.google.com/spreadsheets/d/{sheet_id}/export?format=xlsx'
df = pd.read_excel(export_url)
df.columns = [c.strip().replace('\n', '') for c in df.columns]

for c in df.columns:
    if 'género' in c.lower():
        df = df.rename(columns={c: 'Género'})
    elif 'qué edad tienes' in c.lower():
        df = df.rename(columns={c: 'Edad_Real'})

df['Género'] = df['Género'].astype(str).str.strip()
df['Zona Geográfica'] = df['Zona Geográfica'].astype(str).str.strip()
df['Edad'] = pd.to_numeric(df['Edad_Real'], errors='coerce')

# ⚠️ FILTRO CRÍTICO: Eliminar cualquier fila que no tenga Edad numérica válida
# (Esto elimina automáticamente la fila de notas 'Variable dependiente (pl)', etc.)
df = df.dropna(subset=['Edad']).copy()

df['ID'] = range(1, len(df) + 1)
df['Grupo_Edad'] = pd.cut(
    df['Edad'],
    bins=[0, 35, 50, 120],
    labels=['18-35', '36-50', '51+']
)

prefijos_reactivos = [f"{i}{letra}" for i in range(1, 9) for letra in ['a', 'b']]
cols_reactivos = []
mapeo = {}
for col in df.columns:
    for prefijo in prefijos_reactivos:
        if col.startswith(prefijo + '.') or col.startswith(prefijo + ' '):
            cols_reactivos.append(col)
            mapeo[col] = prefijo
            break

df_largo = pd.melt(
    df,
    id_vars=['ID', 'Grupo_Edad', 'Género', 'Zona Geográfica'],
    value_vars=cols_reactivos,
    var_name='Reactivo_Original',
    value_name='Respuesta'
)
df_largo['Reactivo'] = df_largo['Reactivo_Original'].map(mapeo)
df_largo['Bloque'] = df_largo['Reactivo'].str.extract(r'([ab])')

# ==============================================================================
# 2. CLASIFICADOR LINGÜÍSTICO COMPLETO (MORFOLOGÍA NEUTRA + EPICENOS/COLECTIVOS)
# ==============================================================================
patrones_neutros = [
    # 1. Morfología no binaria (-e, -x, -@)
    'elles', 'ellxs', 'ell@s', 'ello se están', 'les ', 'niñes', 'niñxs',
    'amigues', 'chiques', 'chaves', 'todes', 'todxs', 'lxs', 'morrix',

    # 2. Estrategias léxicas, epicenas y colectivas (evitan masculino genérico)
    'persona', 'pareja', 'infancia', 'infante', 'amistad', 'jóvenes', 'jovenes',
    'juventud', 'estudiante', 'activista', 'gente', 'grupo', 'comunidad',
    'seres humanos', 'ciudadanos', 'individuos', 'trans'
]


def clasificar_neutro(texto):
    t = str(texto).strip().lower()
    # Ignorar comentarios metalingüísticos que empiezan con 'no' o explicaciones largas donde dicen que no cambiarían
    if t in ['no', 'ninguna otra', 'no, usaría esa']:
        return 0
    return 1 if any(p in t for p in patrones_neutros) else 0

df_largo['Neutro'] = df_largo['Respuesta'].apply(clasificar_neutro)
df_modelo = df_largo.dropna(subset=['Grupo_Edad', 'Género', 'Zona Geográfica', 'Bloque', 'Neutro']).copy()

# ==============================================================================
# 3. FILTRADO DE KNOCKOUTS Y MODELO GOLDVARB
# ==============================================================================
def filtrar_knockouts(datos, cols):
    df_sin_ko = datos.copy()
    knockouts = []
    for col in cols:
        resumen = df_sin_ko.groupby(col, observed=False)['Neutro'].agg(['count', 'mean'])
        for nivel, fila in resumen.iterrows():
            if fila['count'] > 0 and (fila['mean'] == 0 or fila['mean'] == 1):
                knockouts.append((col, nivel, int(fila['count']), round(fila['mean']*100, 1)))
                df_sin_ko = df_sin_ko[df_sin_ko[col] != nivel]
    return df_sin_ko, knockouts

variables = ['Grupo_Edad', 'Género', 'Zona Geográfica', 'Bloque']
df_regresion, lista_knockouts = filtrar_knockouts(df_modelo, variables)

formula = "Neutro ~ C(Grupo_Edad, Sum) + C(Género, Sum) + C(Q('Zona Geográfica'), Sum) + C(Bloque, Sum)"
modelo = smf.logit(formula, data=df_regresion).fit(disp=False)

terminos = {
    'Grupo_Edad': "C(Grupo_Edad, Sum)",
    'Género': "C(Género, Sum)",
    'Zona Geográfica': "C(Q('Zona Geográfica'), Sum)",
    'Bloque': "C(Bloque, Sum)"
}

p_valores_grupo = {}
for var, term in terminos.items():
    otros = [t for k, t in terminos.items() if k != var]
    mod_red = smf.logit("Neutro ~ " + " + ".join(otros), data=df_regresion).fit(disp=False)
    lr_stat = 2 * (modelo.llf - mod_red.llf)
    df_diff = modelo.df_model - mod_red.df_model
    p_valores_grupo[var] = chi2.sf(lr_stat, df_diff)

def construir_tabla_goldvarb(modelo, df_total, df_reg, var_col, formula_term, p_val):
    niveles = sorted(df_total[var_col].dropna().unique())
    niveles_reg = sorted(df_reg[var_col].dropna().unique())
    params = modelo.params

    coefs = [params.get(f"{formula_term}[S.{niv}]", 0.0) for niv in niveles_reg[:-1]]
    if len(niveles_reg) > 1:
        coefs.append(-sum(coefs))
    mapa_pesos = {niv: round(1 / (1 + np.exp(-c)), 3) for niv, c in zip(niveles_reg, coefs)}

    pesos_validos = list(mapa_pesos.values())
    rango = round((max(pesos_validos) - min(pesos_validos)) * 100) if len(pesos_validos) > 1 else 0
    sig_str = f"p = {p_val:.4f} {'*' if p_val < 0.05 else '(n.s.)'}"

    filas = []
    for i, nivel in enumerate(niveles):
        sub = df_total[df_total[var_col] == nivel]
        peso = mapa_pesos.get(nivel, "Knockout (0%)" if sub['Neutro'].mean() == 0 else "Knockout (100%)")
        filas.append({
            'Grupo_Social': var_col if i == 0 else '',
            'Significancia_y_Rango': f"{sig_str} | Rango: {rango}" if i == 0 else '',
            'Factor': nivel,
            'Peso_Goldvarb': peso,
            '%_Neutro': round(sub['Neutro'].mean() * 100, 1),
            'N': len(sub)
        })
    return pd.DataFrame(filas)

tablas = [construir_tabla_goldvarb(modelo, df_modelo, df_regresion, v, t, p_valores_grupo[v]) for v, t in terminos.items()]
tabla_final = pd.concat(tablas, ignore_index=True)

print("==========================================================================================")
print(f"MODELO GOLDVARB COMPLETO | Input promedio: {df_modelo['Neutro'].mean():.3f} | N válido = {len(df_modelo)} ({df['ID'].nunique()} hablantes)")
print("==========================================================================================")
print(tabla_final.to_string(index=False))

# ==============================================================================
# 4. GRÁFICO FINAL (LEYENDA ARRIBA SIN TAPAR PUNTOS)
# ==============================================================================
tabla_plot = tabla_final.copy()
tabla_plot['Grupo_Limpio'] = tabla_plot['Grupo_Social'].replace('', np.nan).ffill()
tabla_plot['Peso_Num'] = pd.to_numeric(tabla_plot['Peso_Goldvarb'], errors='coerce')

tabla_plot['Etiqueta'] = tabla_plot.apply(
    lambda r: f"{r['Factor']}  ({r['%_Neutro']}% | N={r['N']})" + (" [Knockout 0%]" if pd.isna(r['Peso_Num']) else ""),
    axis=1
)

nombres_grupos = {
    'Grupo_Edad': f"Grupo de Edad (p={p_valores_grupo['Grupo_Edad']:.3f})",
    'Género': f"Género (p={p_valores_grupo['Género']:.3f})",
    'Zona Geográfica': f"Zona Geográfica (p={p_valores_grupo['Zona Geográfica']:.3f})",
    'Bloque': f"Bloque Reactivos (p={p_valores_grupo['Bloque']:.3f})"
}
tabla_plot['Grupo_Leyenda'] = tabla_plot['Grupo_Limpio'].map(nombres_grupos)

plt.figure(figsize=(11.5, 8))
sns.set_theme(style="whitegrid")
plt.axvline(x=0.50, color='#d62728', linestyle='--', linewidth=1.5, label='Umbral neutro (0.50)', zorder=1)

colores_base = ['#1f77b4', '#2ca02c', '#9467bd', '#ff7f0e']
palette = dict(zip(nombres_grupos.values(), colores_base))

for grupo, sub in tabla_plot.groupby('Grupo_Leyenda', sort=False):
    plt.scatter(sub['Peso_Num'], sub['Etiqueta'], label=grupo, color=palette[grupo], s=115, zorder=3, edgecolors='black', linewidth=0.8)

for idx, row in tabla_plot.dropna(subset=['Peso_Num']).iterrows():
    plt.plot([0.50, row['Peso_Num']], [row['Etiqueta'], row['Etiqueta']], color=palette[row['Grupo_Leyenda']], alpha=0.45, linewidth=2.2, zorder=2)
    offset = 0.022 if row['Peso_Num'] >= 0.50 else -0.022
    align = 'left' if row['Peso_Num'] >= 0.50 else 'right'
    plt.text(row['Peso_Num'] + offset, row['Etiqueta'], f"{row['Peso_Num']:.3f}", va='center', ha=align, fontsize=9.5, fontweight='bold', color='#222222')

plt.xlim(0, 1.10)
plt.gca().invert_yaxis()
plt.title(f"Pesos Factoriales (Goldvarb) de Estrategias Neutras/Epicenas\n(n = {len(df_modelo)} tokens | {df['ID'].nunique()} participantes)", fontsize=13, fontweight='bold', pad=45)
plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=True, fontsize=9)
plt.xlabel('Peso Factorial ( < 0.50 Desfavorece  |  > 0.50 Favorece )', fontsize=11, labelpad=10)
plt.ylabel('')

plt.tight_layout()
plt.savefig('grafico_goldvarb_completo.png', dpi=300, bbox_inches='tight')
plt.show()
