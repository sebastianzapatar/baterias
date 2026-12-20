"""Refuerzo R5: VPN a 20 años de C280 con gas a 12, 14 y 16 USD/MMBtu.

Mismo motor de la corrida cerrada (`termica_vpn.resolver` y `termica_vpn.financiero`): veinte anualidades
explícitas, degradación FV de 0,5 %/año y SOC cíclico. Solo cambia el precio del gas.
Los años 1 a 12 y 16 USD/MMBtu se toman de R2; 14 USD/MMBtu se agregó después de ver que el signo
del VPN incremental cambia entre 12 y 16. Salidas solo en resultados_refuerzos/R5.

Uso:  OperacionBESS/.venv/bin/python paper_JES/scripts/r5_vpn_gas.py --etapa probar|correr|consolidar
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import psutil

import comun as C
from comun import V, F, np, pd

DIR = C.SALIDA / 'R5'
VPN_CERRADO = C.OPBESS / 'resultados_correccion_numerica/20260920/vpn'
GASES = (12, 14, 16)
LIGEROS = ('RED_TERMICA', 'PV_SIN_BESS', 'A_INT', 'B_INT')
MIP = ('OPT_AB',)
SEG, SEG_A1, BRECHA = 120., 600., 1e-3


def carpeta(gas):
    return DIR / f'g{gas}'


def desde_r2(gas, s, c):
    """Copia el año 1 ya resuelto y certificado en R2, con el esquema de `termica_vpn.guardar`."""
    org = C.SALIDA / 'R2' / 'casos' / f'R2_g{gas}_{s}_{c}.json'
    d = C.leer_json(org)
    assert C.sha(org.with_suffix('.npz')) == d['SHA256_npz'] and d['Gas_USD_MMBtu'] == gas
    npz, js = V.rutas(carpeta(gas), s, c, 1)
    shutil.copy2(org.with_suffix('.npz'), npz)
    fila = dict(Senal=s, Caso=c, Anio=1, Escala_PV=0. if c == 'RED_TERMICA' else 1., Origen=str(org.name),
                Segundos=d['Segundos'], Estado='OK', Condicion=d['Condicion'],
                Cota_USD=d['Cota_USD'] if d['Cota_USD'] is not None else float('nan'),
                Brecha_solver=d['Brecha_solver'] if d['Brecha_solver'] is not None else float('nan'),
                SHA256_npz=C.sha(npz),
                **{k: d[k] for k in ('Costo_operativo_USD', 'Gas_USD', 'CVOM_USD', 'Compras_red_USD', 'Arranques_USD',
                                     'Ingreso_exportacion_USD', 'Arranques', 'Descarga_MWh', 'Cierre_SOC_MWh')})
    V.json_guardar(js, fila)
    return fila


def tarea(gas, s, c, anio):
    js = V.rutas(carpeta(gas), s, c, anio)[1]
    if js.exists():
        return V.comprobar_archivo(carpeta(gas), s, c, anio)
    if anio == 1 and (C.SALIDA / 'R2' / 'casos' / f'R2_g{gas}_{s}_{c}.json').exists():
        return desde_r2(gas, s, c)
    datos, m = C.contexto_c280(s, gas=gas)
    datos = list(datos)
    datos[1] = datos[1] * (1 - V.costos.DEGRADACION_PV_ANUAL) ** (anio - 1)
    tic = time.perf_counter()
    if c in V.BENCHMARKS:
        while psutil.virtual_memory().available / 2**30 < 4.:
            time.sleep(5)
        tic = time.perf_counter()
        with F.solver_un_hilo() as hilos:
            r = V.resolver(c, datos, m, SEG_A1 if anio == 1 else SEG, BRECHA)
        assert hilos == [1]
    else:
        r = V.resolver(c, datos, m, SEG, BRECHA)
    seg = time.perf_counter() - tic
    extra = C.pertenencia(r, C.BENCH_DE[c], datos, m, m['parametros_termicos']) if anio == 1 and c in C.BENCH_DE else {}
    fila = V.guardar(r, m, carpeta(gas), s, c, anio, 'R5', seg)
    if extra:
        C.json_guardar(carpeta(gas) / f'pertenencia_{s}_{c}.json', extra)
    return fila


def iniciar():
    V.inicializar_worker(False)


def correr(gases, n_mip, n_lig):
    for g in gases:
        (carpeta(g) / 'anuales').mkdir(parents=True, exist_ok=True)
    t = [(g, s, c, a) for a in range(1, 21) for g in gases for s in ('T0', 'T1') for c in LIGEROS + MIP
         if not (c == 'RED_TERMICA' and a > 1)]
    C.json_guardar(DIR / 'configuracion.json', dict(
        fecha=time.strftime('%Y-%m-%d %H:%M:%S'), gases=gases, casos=LIGEROS + MIP, segundos=SEG,
        segundos_anio1=SEG_A1, brecha=BRECHA, procesos=dict(mip=n_mip, ligeros=n_lig),
        codigo=C.huella_codigo(extra=[Path(__file__), Path(C.__file__)])))
    ctx = mp.get_context('spawn')
    fallos = []
    with ProcessPoolExecutor(n_mip, ctx, iniciar) as pm, ProcessPoolExecutor(n_lig, ctx, iniciar) as pl:
        fut = {(pm if x[2] in MIP else pl).submit(tarea, *x): x for x in t}
        for i, f in enumerate(as_completed(fut), 1):
            try:
                r = f.result()
                print(i, len(t), fut[f], round(r['Costo_operativo_USD']), r['Condicion'], r['Brecha_solver'],
                      f"{r['Segundos']:.0f}s", flush=True)
            except Exception:
                fallos.append(fut[f])
                print('FALLO', fut[f], traceback.format_exc(), flush=True)
    print('TERMINADO; fallos:', fallos, flush=True)
    assert not fallos


def probar():
    """Reproduce casos de la corrida cerrada (gas 20) con degradación FV: año 2 y año 20."""
    iniciar()
    for s in ('T0', 'T1'):
        for c in ('PV_SIN_BESS', 'A_INT', 'B_INT'):
            for a in (2, 20):
                datos, m = C.contexto_c280(s, gas=20)
                datos = list(datos)
                datos[1] = datos[1] * (1 - V.costos.DEGRADACION_PV_ANUAL) ** (a - 1)
                r = V.resolver(c, datos, m, SEG, BRECHA)
                ref = C.leer_json(V.rutas(VPN_CERRADO, s, c, a)[1])['Costo_operativo_USD']
                dif = V.contabilidad(r, m['parametros_termicos'])['Costo_operativo_USD'] - ref
                print(s, c, a, round(ref, 2), f'dif={dif:.2e}', flush=True)
                assert abs(dif) < 1e-2


def consolidar(gases=GASES):
    """VPN, TIR y banda del benchmark con el motor financiero de la tesis; gas 20 de la corrida cerrada."""
    cfg = C.json.loads((VPN_CERRADO / 'configuracion.json').read_text(encoding='utf-8'), object_hook=V.decodificar)
    trm, filas = cfg['TRM'], []
    for g in tuple(gases) + (20,):
        for s, sn in (('T0', 'FLAT'), ('T1', 'WMI')):
            for c, cn in (('PV_SIN_BESS', 'PV-only'), ('A_INT', 'SC'), ('B_INT', 'DM'), ('OPT_AB', 'OPT-B')):
                inc = 'PV_SIN_BESS' if c != 'PV_SIN_BESS' else 'RED_TERMICA'
                if g == 20:
                    t = pd.read_csv(C.RAIZ_JES / 'fuentes/vpn_resumen.csv').set_index(['Senal', 'Caso', 'Referencia'])
                    fi, tot = t.loc[(s, c, inc)], t.loc[(s, c, 'RED_TERMICA')]
                    sup = np.nan
                    if c == 'OPT_AB':
                        vi = pd.read_csv(VPN_CERRADO / 'vpn_intervalos.csv').set_index(['Senal', 'Benchmark', 'Referencia'])
                        sup = vi.loc[(s, c, inc), 'VPN_cota_superior_COP'] / trm / 1e6
                    brecha = np.nan
                else:
                    fi, tab, _ = V.financiero(carpeta(g), s, c, inc, cfg)
                    tot = V.financiero(carpeta(g), s, c, 'RED_TERMICA', cfg)[0]
                    sup = brecha = np.nan
                    if c == 'OPT_AB':
                        an = [V.comprobar_archivo(carpeta(g), s, c, a) for a in range(1, 21)]
                        # Cota: costo anual L en lugar de U y sin renovaciones.
                        sup = (fi['VPN_COP'] / trm + fi['Costo_renovaciones_VP_COP'] / trm + sum(
                            (x['Costo_operativo_USD'] - x['Cota_USD']) / 1.1 ** x['Anio'] for x in an)) / 1e6
                        brecha = max(x['Brecha_solver'] for x in an) * 100
                filas.append(dict(Gas_USD_MMBtu=g, Senal=sn, Caso=cn, VPN_total_MUSD=tot['VPN_COP'] / trm / 1e6,
                                  VPN_inc_MUSD=fi['VPN_COP'] / trm / 1e6 if c != 'PV_SIN_BESS' else np.nan,
                                  VPN_inc_cota_sup_MUSD=sup, TIR_inc_pct=fi['TIR'] * 100,
                                  Payback_inc=fi['Payback_anios'], EFC_total=fi['EFC_total'],
                                  Renovaciones=fi['Renovaciones'], Brecha_solver_max_pct=brecha))
    df = pd.DataFrame(filas)
    df.to_csv(C.SALIDA / 'consolidado' / 'R5_vpn_gas.csv', index=False)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--etapa', choices=('probar', 'correr', 'consolidar'), required=True)
    ap.add_argument('--gases', nargs='+', type=int, default=list(GASES))
    ap.add_argument('--mip', type=int, default=4)
    ap.add_argument('--ligeros', type=int, default=3)
    a = ap.parse_args()
    if a.etapa == 'probar':
        probar()
    elif a.etapa == 'correr':
        correr(a.gases, a.mip, a.ligeros)
    else:
        consolidar(a.gases)
