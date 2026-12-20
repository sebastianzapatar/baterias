"""Figura y tabla del refuerzo R5 (VPN a 20 años frente al precio del gas).

Fuente: resultados_refuerzos/consolidado/R5_vpn_gas.csv (gas 20: corrida cerrada).
Uso:  OperacionBESS/.venv/bin/python paper_JES/scripts/r5_figura_tabla.py
"""
import numpy as np
import pandas as pd

import figuras_jes as FJ

ES = FJ.RAIZ / 'manuscript_energy_systems'
if not ES.is_dir():  # repositorio público: sin el manuscrito
    ES = FJ.RAIZ / 'manuscript'
FJ.SALIDA = ES / 'figures'
GAS = (12, 14, 16, 20)


def cargar():
    return pd.read_csv(FJ.REF / 'R5_vpn_gas.csv').set_index(['Senal', 'Caso', 'Gas_USD_MMBtu']).sort_index()


def umbral(d, s, c, col='VPN_inc_MUSD'):
    """Precio del gas con VPN incremental nulo, por interpolación lineal entre los niveles evaluados."""
    y = d.loc[(s, c), col].reindex(GAS).to_numpy()
    k = [i for i in range(len(GAS) - 1) if y[i] < 0 <= y[i + 1]]
    assert len(k) == 1, (s, c, y)
    i = k[0]
    return GAS[i] - y[i] * (GAS[i + 1] - GAS[i]) / (y[i + 1] - y[i])


def figura(d):
    fig, ejes = FJ.plt.subplots(1, 2, figsize=(FJ.DOBLE, 68 * FJ.MM), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, s, p in zip(ejes, ('FLAT', 'WMI'), 'ab'):
        ax.axhline(0, color=FJ.TXT2, lw=0.8)
        for c, col, ls, mk in (('OPT-B', FJ.TXT, '--', 's'), ('SC', FJ.AZUL, '-', 'o'), ('DM', FJ.NARANJA, '-', '^')):
            y = d.loc[(s, c), 'VPN_inc_MUSD'].reindex(GAS)
            ax.plot(GAS, y, color=col, ls=ls, marker=mk, ms=5, mec='white', mew=0.8, label='OPT-B (optimal dispatch)' if c == 'OPT-B' else c)
        a, b = umbral(d, s, 'OPT-B'), umbral(d, s, 'SC')
        ax.axvspan(a, b, color='#efeeea', lw=0, zorder=0)
        ax.annotate('sign depends\non the dispatch', ((a + b) / 2, 4), ((a + b) / 2, 15), ha='center', fontsize=6.5, color=FJ.TXT2,
                    arrowprops=dict(arrowstyle='-', color=FJ.GRIS, lw=0.6))
        ax.set_xticks(GAS); ax.set_xlabel('Gas price (USD/MMBtu)'); ax.set_title(s); FJ.ejes_limpios(ax)
        FJ.etiqueta_panel(ax, p, x=-0.06)
    ejes[0].set_ylabel('Incremental BESS NPV (M USD, 20 years)')
    ejes[1].legend(loc='lower right')
    FJ.guardar(fig, 'fig10_npv_gas')


def tabla(d):
    f = lambda x: f'{x:.2f}' if x >= 0 else f'$-{abs(x):.2f}$'
    filas = []
    for s in ('FLAT', 'WMI'):
        for g in GAS:
            o, hi = d.loc[(s, 'OPT-B', g)], d.loc[(s, 'OPT-B', g), 'VPN_inc_cota_sup_MUSD']
            celdas = [s, str(g), f(d.loc[(s, 'PV-only', g), 'VPN_total_MUSD'])]
            for c in ('SC', 'DM'):
                x = d.loc[(s, c, g)]
                celdas += [f(x.VPN_total_MUSD), f(x.VPN_inc_MUSD), f'{x.TIR_inc_pct:.1f}']
            celdas.append(f'[{f(np.floor(o.VPN_inc_MUSD*100)/100)}, {f(np.ceil(hi*100)/100)}]')
            filas.append(' & '.join(celdas) + r'\\')
    (ES / 'sup_tablas').mkdir(parents=True, exist_ok=True)
    (ES / 'sup_tablas/S5_r5.tex').write_text('\n'.join(filas) + '\n', encoding='utf-8')
    print('\n'.join(filas))


if __name__ == '__main__':
    d = cargar()
    for s in ('FLAT', 'WMI'):
        print(s, {c: round(umbral(d, s, c), 2) for c in ('OPT-B', 'SC', 'DM')},
              'OPT-B cota sup.', round(umbral(d, s, 'OPT-B', 'VPN_inc_cota_sup_MUSD'), 2))
    figura(d); tabla(d)
